"""LangGraph 多轮会话与工单状态机。

节点链路：意图识别 → 信息补全 → 政策检索 → 工具执行 → 结果确认 → 转人工。
支持人工审批节点、超时重试、幂等键、角色权限与全链路 Trace。

默认使用离线确定性规划器（无需外部 LLM API_KEY）完成意图与参数解析；
可通过 Planner 接口替换为任意 OpenAI-compatible 模型的 Function Calling 输出。
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Protocol, TypedDict, runtime_checkable

from langgraph.graph import END, StateGraph

from .rag import PolicyRAG
from .tools import ToolRegistry


@runtime_checkable
class Planner(Protocol):
    """意图与工具参数规划接口；可替换为 OpenAI-compatible Function Calling 实现。"""

    def plan(self, message: str) -> dict[str, str]: ...


class AgentState(TypedDict, total=False):
    session_id: str
    user_id: str
    role: str
    message: str
    trace_id: str
    intent: str
    order_id: str
    reason: str
    gap_count: int
    policy_hits: list[dict]
    expected_tool: str
    executed_tools: list[str]
    executed_args: dict
    tool_results: list[dict]
    ticket: dict | None
    need_approval: bool
    handoff: bool
    handoff_reason: str
    reply: str
    error: str
    no_grounded: bool
    idempotency_key: str
    simulate_timeout: bool
    retry_count: int


class RulePlanner:
    """离线确定性规划器：输出与 Function Calling 相同结构的工具调用计划。"""

    def plan(self, message: str) -> dict[str, str]:
        m = message.strip()
        order_ids = re.findall(r"ORD-\d{4}", m, re.IGNORECASE)
        order_id = order_ids[0].upper() if order_ids else ""
        reason = ""
        if "质量问题" in m or "坏了" in m or "破损" in m:
            reason = "质量问题"
        elif "换货" in m:
            reason = "换货"
        elif "物流" in m or "滞留" in m or "没收到" in m:
            reason = "物流异常"
        elif "无理由" in m or "不想要" in m or "退货" in m or "退款" in m:
            reason = "七天无理由"

        policy_meta = any(k in m for k in (
            "政策", "规则", "几天", "运费", "审批", "权限", "什么情况下", "怎么判定", "怎么算", "多少钱以上"
        ))
        if policy_meta and not any(k in m for k in ("我要退", "我要换", "申请", "帮我查", "查一下订单")):
            intent = "policy"
        elif "什么情况下" not in m and any(k in m for k in ("转人工", "人工客服", "投诉", "人工接管")):
            intent = "handoff"
        elif any(k in m for k in ("退款进度", "退款到哪", "退到哪", "查退款", "退款状态")):
            intent = "refund_status"
        elif any(k in m for k in ("物流", "快递", "滞留", "没收到", "超时", "发货", "无更新", "72小时")):
            intent = "logistics"
        elif any(k in m for k in ("退货", "换货", "退款", "售后")):
            intent = "aftersale"
        elif any(k in m for k in ("政策", "规则", "几天", "运费", "审批", "多少钱", "怎么算")):
            intent = "policy"
        else:
            intent = "order"
        return {"intent": intent, "order_id": order_id, "reason": reason}


class AgentSession:
    def __init__(
        self,
        registry: ToolRegistry | None = None,
        rag: PolicyRAG | None = None,
        planner: Planner | None = None,
        tracer: Any = None,
    ):
        self.rag = rag or PolicyRAG()
        self.registry = registry or ToolRegistry(rag=self.rag)
        self.registry.rag = self.rag
        self.planner = planner or RulePlanner()
        self.tracer = tracer
        self._graph = self._build_graph()

    def _span(self, name: str, state: AgentState):
        if not self.tracer:
            from contextlib import nullcontext
            return nullcontext()
        return self.tracer.start_as_current_span(name, attributes={
            "session.id": state.get("session_id", ""),
            "trace.business_id": state.get("trace_id", ""),
            "ticket.id": (state.get("ticket") or {}).get("ticket_id", ""),
            "agent.intent": state.get("intent", ""),
        })

    def _build_graph(self):
        g = StateGraph(AgentState)

        def analyze_intent(state: AgentState) -> dict:
            with self._span("node.analyze_intent", state):
                plan = self.planner.plan(state["message"])
                return {**plan, "gap_count": state.get("gap_count", 0)}

        def check_slots(state: AgentState) -> dict:
            with self._span("node.check_slots", state):
                intent, order_id, reason = state["intent"], state.get("order_id", ""), state.get("reason", "")
                missing = []
                if intent in ("aftersale", "logistics", "refund_status", "order") and not order_id:
                    missing.append("订单号")
                if intent == "aftersale" and not reason:
                    missing.append("售后原因（七天无理由 / 质量问题 / 换货 / 物流异常）")
                gap = state.get("gap_count", 0)
                if missing:
                    gap += 1
                    return {
                        "gap_count": gap,
                        "reply": "请补充" + "和".join(missing) + "，以便继续为您处理。" if gap < 2 else "",
                        "handoff": gap >= 2,
                        "handoff_reason": "信息不足" if gap >= 2 else "",
                    }
                return {"gap_count": gap, "handoff": False}

        def retrieve_policy(state: AgentState) -> dict:
            with self._span("node.retrieve_policy", state):
                q = f"{state['message']} {state['intent']} {state.get('reason', '')}"
                return {"policy_hits": self.rag.search(q, top_k=3)}

        def route_after_slots(state: AgentState) -> str:
            if state.get("handoff"):
                return "handoff"
            if state.get("reply"):
                return END
            return "retrieve_policy"

        def execute_tools(state: AgentState) -> dict:
            with self._span("node.execute_tools", state):
                intent = state["intent"]
                order_id = state.get("order_id", "")
                key = state.get("idempotency_key") or "idem-" + hashlib.sha256(
                    f"{state['session_id']}:{state['message']}".encode("utf-8")
                ).hexdigest()[:16]

                tool, args = {
                    "order": ("query_order", {"order_id": order_id}),
                    "logistics": ("query_logistics", {"order_id": order_id}),
                    "refund_status": ("query_refund_status", {"order_id": order_id}),
                    "policy": ("search_policy", {"query": state["message"]}),
                    "aftersale": ("create_aftersale_ticket", {
                        "order_id": order_id, "reason": state["reason"], "idempotency_key": key,
                    }),
                    "handoff": ("handoff_to_human", {
                        "reason": state.get("handoff_reason", "用户要求"), "idempotency_key": key,
                    }),
                }[intent]

                timeout = state.get("simulate_timeout", False)
                res = self.registry.execute(
                    tool, args, role=state["role"], user_id=state.get("user_id"),
                    session_id=state["session_id"], trace_id=state["trace_id"],
                    simulate_timeout=timeout,
                )
                retries = 0
                # 超时重试：写操作失败补偿，重试一次（取消模拟超时）
                if not res.get("ok") and res.get("error_type") == "timeout":
                    retries = 1
                    res = self.registry.execute(
                        tool, args, role=state["role"], user_id=state.get("user_id"),
                        session_id=state["session_id"], trace_id=state["trace_id"],
                        simulate_timeout=False,
                    )
                    res["retry_count"] = 1
                return {
                    "expected_tool": tool,
                    "executed_tools": [tool],
                    "executed_args": args,
                    "handoff": tool == "handoff_to_human",
                    "tool_results": [res],
                    "ticket": res.get("data") if tool == "create_aftersale_ticket" and res.get("ok") else None,
                    "need_approval": bool(isinstance(res.get("data"), dict) and res["data"].get("need_approval")),
                    "retry_count": retries,
                    "idempotency_key": key,
                    "error": "" if res.get("ok") else res.get("error", ""),
                }

        def confirm_result(state: AgentState) -> dict:
            with self._span("node.confirm_result", state):
                res = (state.get("tool_results") or [{}])[0]
                intent = state["intent"]
                cites = ", ".join(sorted(set(res.get("policy_ids") or []))) or "无政策条款命中"
                if intent == "handoff":
                    reason = (res.get("data") or {}).get("reason", "用户要求")
                    return {"reply": f"已转接人工客服（原因：{reason}），会话摘要与工单上下文已保留（依据：POL-08）。", "no_grounded": False}
                if not res.get("ok"):
                    return {"reply": f"操作未执行：{res.get('error')}（依据：{cites}）", "no_grounded": False}
                data = res.get("data") or {}
                if intent == "aftersale":
                    t = data
                    msg = (f"已创建售后单 {t['ticket_id']}，类型{t['type']}，核定金额 {t['amount']} 元；"
                           f"当前状态 {t['status']}（依据：{cites}）。")
                    if state.get("need_approval"):
                        msg += "该工单命中人工审批阈值，已转审批人确认，暂不执行退款。"
                    if res.get("idempotent_hit"):
                        msg += "（幂等命中，返回首次处理结果，未重复建单）"
                    return {"reply": msg, "no_grounded": False}
                if intent == "policy":
                    hits = data or []
                    if not hits:
                        return {"reply": "未检索到相关政策依据，已转人工核实。", "no_grounded": True}
                    return {"reply": "；".join(f"[{h['clause_id']}] {h['title']}：{h['text']}" for h in hits), "no_grounded": False}
                if intent == "logistics":
                    extra = "，判定为物流异常，可按 POL-03 申请核查与补偿" if data.get("exception") else ""
                    return {"reply": f"物流状态：{' / '.join(data['trace'])}{extra}（依据：{cites}）。", "no_grounded": False}
                if intent == "refund_status":
                    return {"reply": f"退款/售后记录：{data}（依据：{cites}）。", "no_grounded": False}
                return {"reply": f"订单信息：{data.get('item')}，实付 {data.get('paid_amount')} 元，状态 {data.get('status')}。", "no_grounded": False}

        def handoff(state: AgentState) -> dict:
            with self._span("node.handoff", state):
                reason = state.get("handoff_reason") or "信息不足"
                key = state.get("idempotency_key") or "idem-" + hashlib.sha256(
                    f"{state['session_id']}:handoff:{state['message']}:{state.get('gap_count', 0)}".encode("utf-8")
                ).hexdigest()[:16]
                args = {"reason": reason, "idempotency_key": key}
                res = self.registry.execute(
                    "handoff_to_human", args, role=state["role"], user_id=state.get("user_id"),
                    session_id=state["session_id"], trace_id=state["trace_id"],
                )
                return {
                    "reply": f"已转接人工客服（原因：{reason}），会话摘要与工单上下文已保留（依据：POL-08）。",
                    "executed_tools": ["handoff_to_human"],
                    "executed_args": args,
                    "tool_results": [res],
                    "handoff": True,
                }

        g.add_node("analyze_intent", analyze_intent)
        g.add_node("check_slots", check_slots)
        g.add_node("retrieve_policy", retrieve_policy)
        g.add_node("execute_tools", execute_tools)
        g.add_node("confirm_result", confirm_result)
        g.add_node("handoff", handoff)
        g.set_entry_point("analyze_intent")
        g.add_edge("analyze_intent", "check_slots")
        g.add_conditional_edges("check_slots", route_after_slots)
        g.add_edge("retrieve_policy", "execute_tools")
        g.add_edge("execute_tools", "confirm_result")
        g.add_edge("confirm_result", END)
        g.add_edge("handoff", END)
        return g.compile()

    def turn(
        self,
        message: str,
        *,
        session_id: str = "S-DEFAULT",
        role: str = "agent",
        user_id: str | None = None,
        trace_id: str | None = None,
        idempotency_key: str | None = None,
        simulate_timeout: bool = False,
        gap_count: int = 0,
    ) -> dict:
        state: AgentState = {
            "session_id": session_id, "user_id": user_id or "", "role": role,
            "message": message, "trace_id": trace_id or f"TR-{uuid.uuid4().hex[:10]}",
            "simulate_timeout": simulate_timeout, "gap_count": gap_count,
            "idempotency_key": idempotency_key or "",
        }
        out = self._graph.invoke(state)
        return {
            "session_id": session_id, "trace_id": out["trace_id"], "intent": out.get("intent"),
            "expected_tool": out.get("expected_tool"), "executed_tools": out.get("executed_tools", []),
            "executed_args": out.get("executed_args", {}),
            "reply": out.get("reply", ""), "ticket": out.get("ticket"),
            "need_approval": out.get("need_approval", False), "handoff": out.get("handoff", False),
            "no_grounded": out.get("no_grounded", False), "error": out.get("error", ""),
            "retry_count": out.get("retry_count", 0), "gap_count": out.get("gap_count", 0),
            "tool_results": out.get("tool_results", []),
        }
