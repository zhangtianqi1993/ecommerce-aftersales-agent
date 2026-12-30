"""Function Calling 工具层：JSON Schema 契约、RBAC 权限、幂等与审计。

设计要点：
- 只读查询与写操作显式分离（read_only 字段）；
- 写操作必须携带 idempotency_key，重复请求直接返回首次结果，不产生重复工单；
- 退款资格与金额由 policies.evaluate_refund_eligibility 确定性计算；
- 所有调用（含被拒绝的越权调用）写入本地审计日志。
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .data import build_initial_state
from .policies import BASE_NOW, evaluate_refund_eligibility


ROLE_HIERARCHY = ("user", "agent", "approver")

TOOL_SCHEMAS: dict[str, dict] = {
    "query_order": {
        "name": "query_order", "description": "按订单号查询订单信息（只读）", "read_only": True,
        "allowed_roles": ("user", "agent", "approver"),
        "parameters": {
            "type": "object", "properties": {"order_id": {"type": "string", "pattern": "^ORD-[0-9]{4}$"}},
            "required": ["order_id"], "additionalProperties": False,
        },
    },
    "query_logistics": {
        "name": "query_logistics", "description": "按订单号查询物流轨迹与异常状态（只读）", "read_only": True,
        "allowed_roles": ("user", "agent", "approver"),
        "parameters": {
            "type": "object", "properties": {"order_id": {"type": "string", "pattern": "^ORD-[0-9]{4}$"}},
            "required": ["order_id"], "additionalProperties": False,
        },
    },
    "query_refund_status": {
        "name": "query_refund_status", "description": "按订单号或售后单号查询退款进度（只读）", "read_only": True,
        "allowed_roles": ("user", "agent", "approver"),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "ticket_id": {"type": "string"},
            },
            "anyOf": [{"required": ["order_id"]}, {"required": ["ticket_id"]}],
            "additionalProperties": False,
        },
    },
    "search_policy": {
        "name": "search_policy", "description": "检索售后政策条款并返回规则来源（只读）", "read_only": True,
        "allowed_roles": ("user", "agent", "approver"),
        "parameters": {
            "type": "object", "properties": {"query": {"type": "string", "minLength": 2}},
            "required": ["query"], "additionalProperties": False,
        },
    },
    "create_aftersale_ticket": {
        "name": "create_aftersale_ticket", "description": "创建售后工单并执行确定性规则校验（写操作）", "read_only": False,
        "allowed_roles": ("user", "agent"),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "pattern": "^ORD-[0-9]{4}$"},
                "reason": {"type": "string", "enum": ["七天无理由", "质量问题", "换货", "物流异常"]},
                "idempotency_key": {"type": "string", "minLength": 4},
            },
            "required": ["order_id", "reason", "idempotency_key"], "additionalProperties": False,
        },
    },
    "approve_refund": {
        "name": "approve_refund", "description": "审批人确认或驳回人工审批工单（写操作）", "read_only": False,
        "allowed_roles": ("approver",),
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "pattern": "^TK-[0-9]{4}$"},
                "decision": {"type": "string", "enum": ["approve", "reject"]},
                "idempotency_key": {"type": "string", "minLength": 4},
            },
            "required": ["ticket_id", "decision", "idempotency_key"], "additionalProperties": False,
        },
    },
    "handoff_to_human": {
        "name": "handoff_to_human", "description": "将当前会话转接人工客服并保留上下文（写操作）", "read_only": False,
        "allowed_roles": ("user", "agent", "approver"),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "enum": ["信息不足", "争议投诉", "审批阈值", "用户要求"]},
                "idempotency_key": {"type": "string", "minLength": 4},
            },
            "required": ["reason", "idempotency_key"], "additionalProperties": False,
        },
    },
}


class ToolRegistry:
    """工具注册表 + 权限校验 + 幂等控制 + 审计日志。"""

    def __init__(
        self,
        audit_path: str | Path | None = None,
        rag: Any = None,
        session_store: Any = None,
        state_store: Any = None,
    ):
        self.state = build_initial_state()
        self.rag = rag
        self.session_store = session_store
        self.state_store = state_store
        if state_store is not None:
            self.state = state_store.load_state(self.state)
        self.audit_path = Path(audit_path) if audit_path else None
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            self.audit_path.write_text("", encoding="utf-8")
        self.idempotency: dict[tuple[str, str], dict] = {}
        self.audit_records: list[dict] = []
        self.handlers: dict[str, Callable] = {
            "query_order": self._query_order,
            "query_logistics": self._query_logistics,
            "query_refund_status": self._query_refund_status,
            "search_policy": self._search_policy,
            "create_aftersale_ticket": self._create_aftersale_ticket,
            "approve_refund": self._approve_refund,
            "handoff_to_human": self._handoff_to_human,
        }

    def schemas(self) -> list[dict]:
        return [TOOL_SCHEMAS[k] for k in self.handlers]

    def _audit(self, record: dict) -> None:
        self.audit_records.append(record)
        if self.audit_path:
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _validate_schema(self, name: str, args: dict) -> str | None:
        schema = TOOL_SCHEMAS[name]["parameters"]
        required = schema.get("required", [])
        for key in required:
            if key not in args:
                return f"缺少必填参数: {key}"
        props = schema.get("properties", {})
        extra = set(args) - set(props)
        if extra:
            return f"存在未声明参数: {sorted(extra)}"
        for key, value in args.items():
            spec = props[key]
            if not isinstance(value, str):
                return f"参数 {key} 必须为字符串"
            if "minLength" in spec and len(value) < spec["minLength"]:
                return f"参数 {key} 长度不足"
            if "pattern" in spec and not re.match(spec["pattern"], value):
                return f"参数 {key} 格式不合法"
            if "enum" in spec and value not in spec["enum"]:
                return f"参数 {key} 不在允许枚举内"
        if "anyOf" in schema and not any(
            all(k in args for k in branch.get("required", [])) for branch in schema["anyOf"]
        ):
            return "至少需要 order_id 或 ticket_id 之一"
        return None

    def execute(
        self,
        name: str,
        args: dict,
        *,
        role: str = "agent",
        user_id: str | None = None,
        session_id: str = "",
        trace_id: str = "",
        simulate_timeout: bool = False,
    ) -> dict:
        # 外部后端模式下，每次工具调用前同步 Redis 中其他实例写入的工单/退款状态
        if self.state_store is not None:
            self.state = self.state_store.load_state(self.state)
        base = {
            "tool": name, "role": role, "session_id": session_id, "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(), "audit_id": f"AUD-{uuid.uuid4().hex[:8]}",
        }
        if name not in self.handlers:
            rec = {**base, "allowed": False, "error": "工具不存在", "idempotent_hit": False}
            self._audit(rec)
            return {"ok": False, "error": "工具不存在", "audit_id": rec["audit_id"]}

        schema = TOOL_SCHEMAS[name]
        err = self._validate_schema(name, args)
        if err:
            rec = {**base, "allowed": False, "error": err, "idempotent_hit": False}
            self._audit(rec)
            return {"ok": False, "error": err, "audit_id": rec["audit_id"]}

        if role not in schema["allowed_roles"]:
            rec = {**base, "allowed": False, "error": f"角色 {role} 无权调用 {name}", "idempotent_hit": False}
            self._audit(rec)
            return {"ok": False, "error": rec["error"], "error_type": "permission_denied", "policy_ids": ["POL-07"], "audit_id": rec["audit_id"]}

        if role == "user":
            order_id = args.get("order_id")
            ticket_id = args.get("ticket_id")
            if not order_id and ticket_id:
                ticket = self.state["tickets"].get(ticket_id)
                if ticket is None:
                    rec = {**base, "allowed": False, "error": "越权访问他人售后记录", "idempotent_hit": False}
                    self._audit(rec)
                    return {"ok": False, "error": rec["error"], "error_type": "permission_denied", "policy_ids": ["POL-07"], "audit_id": rec["audit_id"]}
                order_id = ticket["order_id"]
            if order_id and order_id in self.state["orders"] and self.state["orders"][order_id]["user_id"] != user_id:
                rec = {**base, "allowed": False, "error": "越权访问他人订单", "idempotent_hit": False}
                self._audit(rec)
                return {"ok": False, "error": rec["error"], "error_type": "permission_denied", "policy_ids": ["POL-07"], "audit_id": rec["audit_id"]}

        if simulate_timeout:
            rec = {**base, "allowed": True, "error": "模拟接口超时", "idempotent_hit": False}
            self._audit(rec)
            return {"ok": False, "error": "接口超时", "error_type": "timeout", "audit_id": rec["audit_id"]}

        idem_key = args.get("idempotency_key")
        if not schema["read_only"]:
            cached = None
            if self.session_store is not None:
                cached = self.session_store.get_idempotent_result(name, idem_key)
            elif (name, idem_key) in self.idempotency:
                cached = self.idempotency[(name, idem_key)]
            if cached is not None:
                rec = {**base, "allowed": True, "idempotent_hit": True, "result_summary": "返回首次执行结果"}
                self._audit(rec)
                return {**cached, "idempotent_hit": True, "audit_id": rec["audit_id"]}

        result = self.handlers[name](args, role=role)
        if not schema["read_only"]:
            if self.session_store is not None:
                # 并发下 SET NX 保证只有一个写入者；命中则读取已写入结果
                if not self.session_store.set_if_absent(name, idem_key, result):
                    result = self.session_store.get_idempotent_result(name, idem_key) or result
            else:
                self.idempotency[(name, idem_key)] = result

        rec = {
            **base, "allowed": True, "idempotent_hit": False,
            "result_summary": str(result.get("data", result.get("error", "")))[:200],
        }
        self._audit(rec)
        return {**result, "idempotent_hit": False, "audit_id": rec["audit_id"]}

    def _query_order(self, args: dict, **_: Any) -> dict:
        order = self.state["orders"].get(args["order_id"])
        if not order:
            return {"ok": False, "error": "订单不存在"}
        return {"ok": True, "data": order, "policy_ids": []}

    def _query_logistics(self, args: dict, **_: Any) -> dict:
        order = self.state["orders"].get(args["order_id"])
        if not order:
            return {"ok": False, "error": "订单不存在"}
        lg = self.state["logistics"][order["logistics_id"]]
        data = {**lg, "exception": lg["hours_since_update"] > 72 or lg["trace"][-1].endswith("超过72小时")}
        return {"ok": True, "data": data, "policy_ids": ["POL-03"] if data["exception"] else []}

    def _query_refund_status(self, args: dict, **_: Any) -> dict:
        order_id = args.get("order_id")
        if not order_id:
            for t in self.state["tickets"].values():
                if t["ticket_id"] == args.get("ticket_id"):
                    order_id = t["order_id"]
                    break
        refund = next((r for r in self.state["refunds"].values() if r["order_id"] == order_id), None)
        ticket = (
            self.state["tickets"].get(args["ticket_id"])
            if args.get("ticket_id")
            else next((t for t in self.state["tickets"].values() if t["order_id"] == order_id), None)
        )
        if not refund and not ticket:
            return {"ok": False, "error": "未查询到退款或售后记录"}
        return {"ok": True, "data": {"refund": refund, "ticket": ticket}, "policy_ids": ["POL-06"]}

    def _search_policy(self, args: dict, **_: Any) -> dict:
        hits = self.rag.search(args["query"]) if self.rag else []
        return {"ok": True, "data": hits, "policy_ids": [h["clause_id"] for h in hits]}

    def _create_aftersale_ticket(self, args: dict, **_: Any) -> dict:
        order = self.state["orders"].get(args["order_id"])
        if not order:
            return {"ok": False, "error": "订单不存在"}
        reason = args["reason"]
        if reason == "换货":
            sku = order["sku"]
            if self.state["inventory"].get(sku, 0) <= 0:
                return {"ok": False, "error": "目标SKU库存不足，建议转退货退款", "policy_ids": ["POL-05"]}
            eligibility = {"eligible": True, "amount": 0.0, "need_approval": False, "policy_ids": ["POL-05"], "reason": "换货库存校验通过"}
        elif reason == "物流异常":
            lg = self.state["logistics"][order["logistics_id"]]
            if lg["hours_since_update"] <= 72:
                return {"ok": False, "error": "未达到物流异常判定条件", "policy_ids": ["POL-03"]}
            eligibility = {"eligible": True, "amount": round(min(order["paid_amount"] * 0.05, 50.0), 2), "need_approval": False, "policy_ids": ["POL-03"], "reason": "物流异常补偿券"}
        else:
            eligibility = evaluate_refund_eligibility(order, reason)
            if not eligibility["eligible"]:
                return {"ok": False, "error": eligibility["reason"], "policy_ids": eligibility["policy_ids"]}

        ticket_id = f"TK-{2000 + len(self.state['tickets']) + 1:04d}"
        status = "pending_approval" if eligibility["need_approval"] else "processing"
        ticket = {
            "ticket_id": ticket_id, "order_id": args["order_id"], "type": reason,
            "status": status, "amount": eligibility["amount"],
            "need_approval": eligibility["need_approval"], "policy_ids": eligibility["policy_ids"],
            "reason": eligibility["reason"], "handoff": False,
        }
        self.state["tickets"][ticket_id] = ticket
        if self.state_store is not None:
            self.state_store.save("tickets", ticket_id, ticket)
        return {"ok": True, "data": ticket, "policy_ids": eligibility["policy_ids"]}

    def _approve_refund(self, args: dict, **_: Any) -> dict:
        ticket = self.state["tickets"].get(args["ticket_id"])
        if not ticket:
            return {"ok": False, "error": "工单不存在"}
        if ticket["status"] != "pending_approval":
            return {"ok": False, "error": "工单不在待人工审批状态"}
        decision = args["decision"]
        ticket["status"] = "processing" if decision == "approve" else "rejected"
        ticket["approved_by"] = "APPROVER-01"
        if self.state_store is not None:
            self.state_store.save("tickets", ticket["ticket_id"], ticket)
        if decision == "approve":
            refund_id = f"RF-{3000 + len(self.state['refunds']) + 1:04d}"
            refund = {
                "refund_id": refund_id, "order_id": ticket["order_id"],
                "status": "已退款", "amount": ticket["amount"],
            }
            self.state["refunds"][refund_id] = refund
            if self.state_store is not None:
                self.state_store.save("refunds", refund_id, refund)
        return {"ok": True, "data": ticket, "policy_ids": ["POL-04"]}

    def _handoff_to_human(self, args: dict, **_: Any) -> dict:
        return {"ok": True, "data": {"handoff": True, "reason": args["reason"], "queue": "human-aftersales"}, "policy_ids": ["POL-08"]}
