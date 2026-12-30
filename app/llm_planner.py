"""OpenAI-compatible Function Calling 规划器（可选启用）。

通过 LLM_API_KEY 启用；未配置时 AgentSession 默认使用 RulePlanner（离线确定性规划器）。
安全边界：LLM 只负责选择工具与抽取参数，不参与退款资格、金额计算与审批决策；
这些仍由 policies.evaluate_refund_eligibility 与 ToolRegistry 确定性执行。
approve_refund 不暴露给 LLM，退款审批只能通过 /api/tickets/{id}/takeover 由 approver 完成。
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from .tools import TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "你是电商售后工单系统的意图与参数规划器。只输出一个 Function Calling 工具调用，"
    "不要自行回答政策、计算退款金额或承诺退款结果。退款资格与金额由确定性规则计算，"
    "超过 500 元的工单会进入人工审批。若用户诉求不明确、存在争议或超出工具能力，"
    "调用 handoff_to_human 转人工。禁止调用 approve_refund。"
)

# 只暴露给 LLM 的只读/建单/转人工工具；审批工具由独立鉴权端点控制
LLM_TOOL_NAMES = (
    "query_order",
    "query_logistics",
    "query_refund_status",
    "search_policy",
    "create_aftersale_ticket",
    "handoff_to_human",
)

LLM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_SCHEMAS[name]["name"],
            "description": TOOL_SCHEMAS[name]["description"],
            "parameters": TOOL_SCHEMAS[name]["parameters"],
        },
    }
    for name in LLM_TOOL_NAMES
]


class OpenAIFunctionCallingPlanner:
    """实现 Planner Protocol：调用 OpenAI-compatible /chat/completions 并解析 tool_calls。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        transport: Any = None,
        timeout: int = 20,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.transport = transport  # 可注入，便于单元测试无需真实 API Key

    def build_payload(self, message: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": message},
            ],
            "tools": LLM_TOOLS,
            "tool_choice": "auto",
            "temperature": 0,
        }

    def plan(self, message: str) -> dict[str, str]:
        payload = json.dumps(self.build_payload(message), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        if self.transport is None:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        else:
            raw = self.transport(req)
        return self.parse_response(json.loads(raw))

    @staticmethod
    def parse_response(data: dict) -> dict[str, str]:
        try:
            msg = data["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            if not calls:
                return {"intent": "handoff", "order_id": "", "reason": "信息不足"}
            fn = calls[0]["function"]
            name = fn["name"]
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                return {"intent": "handoff", "order_id": "", "reason": "信息不足"}
            return OpenAIFunctionCallingPlanner._to_plan(name, args)
        except (KeyError, IndexError, TypeError, ValueError):
            return {"intent": "handoff", "order_id": "", "reason": "信息不足"}

    @staticmethod
    def _to_plan(name: str, args: dict) -> dict[str, str]:
        # 审批工具不在 LLM_TOOLS 中；即便模型幻觉输出该名字也直接拦截
        if name == "approve_refund":
            return {"intent": "handoff", "order_id": "", "reason": "争议投诉"}
        order_id = str(args.get("order_id", "")).upper()
        if order_id and not re.match(r"^ORD-[0-9]{4}$", order_id):
            return {"intent": "handoff", "order_id": "", "reason": "信息不足"}
        reason = str(args.get("reason", ""))
        mapping = {
            "query_order": "order",
            "query_logistics": "logistics",
            "query_refund_status": "refund_status",
            "search_policy": "policy",
            "create_aftersale_ticket": "aftersale",
            "handoff_to_human": "handoff",
        }
        if name not in mapping:
            return {"intent": "handoff", "order_id": "", "reason": "信息不足"}
        if name == "create_aftersale_ticket" and reason not in ("七天无理由", "质量问题", "换货", "物流异常"):
            return {"intent": "handoff", "order_id": "", "reason": "信息不足"}
        return {"intent": mapping[name], "order_id": order_id, "reason": reason}
