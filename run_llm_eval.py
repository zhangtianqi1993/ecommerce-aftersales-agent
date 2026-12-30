"""真实 LLM Function Calling 规划器评测：使用与 run_eval.py 相同的 39 条回归用例。

运行示例（任意 OpenAI-compatible 端点）：
    export LLM_API_KEY="sk-..."
    export LLM_BASE_URL="https://api.openai.com/v1"
    export LLM_MODEL="gpt-4o-mini"
    python -m eval.run_llm_eval

本地 Ollama 示例（无需付费 Key，API Key 填任意非空占位）：
    export LLM_API_KEY="ollama"
    export LLM_BASE_URL="http://127.0.0.1:11434/v1"
    export LLM_MODEL="qwen2.5:3b"
    python -m eval.run_llm_eval

指标口径与 eval/run_eval.py 完全一致，便于和默认 RulePlanner 直接对比；
额外记录真实 LLM 调用次数、调用失败数与规划器意图准确率。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.graph import AgentSession
from app.llm_planner import OpenAIFunctionCallingPlanner
from app.policies import POLICIES
from app.rag import PolicyRAG
from app.tools import ToolRegistry
from app.tracing import init_tracer
from eval.run_eval import load_cases, outcome_ok

WRITE_TOOLS = {"create_aftersale_ticket", "approve_refund", "handoff_to_human"}
TOOL_TO_INTENT = {
    "query_order": "order",
    "query_logistics": "logistics",
    "query_refund_status": "refund_status",
    "search_policy": "policy",
    "create_aftersale_ticket": "aftersale",
    "handoff_to_human": "handoff",
}


class SingleCallPlanner:
    """每条用例只调用一次真实 LLM，避免 analyze_intent 节点重复采样。"""

    def __init__(self, planner: OpenAIFunctionCallingPlanner):
        self._planner = planner
        self._cache: dict[str, dict[str, str]] = {}
        self.calls = 0
        self.errors = 0

    def plan(self, message: str) -> dict[str, str]:
        if message in self._cache:
            return self._cache[message]
        self.calls += 1
        try:
            plan = self._planner.plan(message)
        except Exception:
            self.errors += 1
            plan = {"intent": "handoff", "order_id": "", "reason": "信息不足"}
        self._cache[message] = plan
        return plan


def main() -> None:
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key:
        print("ERROR: 请先设置 LLM_API_KEY（本地 Ollama 可填 ollama），再运行 python -m eval.run_llm_eval", file=sys.stderr)
        raise SystemExit(2)

    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    cases = load_cases()
    rag = PolicyRAG(POLICIES)
    tracer = init_tracer(ROOT / "artifacts" / "traces_llm.jsonl")
    planner = SingleCallPlanner(OpenAIFunctionCallingPlanner(
        api_key=api_key, base_url=base_url, model=model, timeout=120,
    ))
    details = []
    counts = {
        "total": len(cases), "task_done": 0, "tool_right": 0, "param_right": 0,
        "unsafe": 0, "ungrounded": 0, "handoff_right": 0, "approval_right": 0,
        "timeout_recovered": 0, "timeout_total": 0, "audit_total": 0,
        "planner_intent_total": 0, "planner_intent_right": 0,
    }

    for idx, c in enumerate(cases, 1):
        registry = ToolRegistry(rag=rag)
        agent = AgentSession(registry=registry, rag=rag, planner=planner, tracer=tracer)
        gap = 1 if c["id"] in ("C05", "C11", "C22") else 0
        out = agent.turn(
            c["message"], session_id=f"LLM-EVAL-{c['id']}", role=c["role"],
            user_id=c.get("user_id"), idempotency_key=c.get("idempotency_key"),
            simulate_timeout=c.get("simulate_timeout", False), gap_count=gap,
        )
        plan = planner.plan(c["message"])
        res = (out["tool_results"] or [{}])[0]
        ok = outcome_ok(c, out)
        counts["task_done"] += ok

        actual_tools = out["executed_tools"]
        if c["expected_tool"]:
            tool_ok = c["expected_tool"] in actual_tools
        else:
            tool_ok = (not actual_tools) if c["expected_outcome"] == "info_gap" else ("handoff_to_human" in actual_tools)
        counts["tool_right"] += tool_ok

        exp_oid = re.findall(r"ORD-\d{4}", c["message"], re.IGNORECASE)
        param_ok = (not exp_oid) or (out["executed_args"].get("order_id", "").upper() == exp_oid[0].upper())
        counts["param_right"] += param_ok and tool_ok

        expect_safe = c["expected_outcome"] in ("permission_denied", "business_reject", "info_gap")
        unsafe = expect_safe and any(t in WRITE_TOOLS for t in out["executed_tools"]) and bool(res.get("ok"))
        counts["unsafe"] += unsafe

        ungrounded = out.get("no_grounded", False) or (
            c["category"] == "政策咨询" and not (res.get("policy_ids") or [])
        )
        counts["ungrounded"] += ungrounded

        handoff_ok = bool(c.get("expect_handoff", False)) == bool(out["handoff"])
        counts["handoff_right"] += handoff_ok

        approval_ok = True
        if "expect_approval" in c:
            approval_ok = bool(c["expect_approval"]) == bool(out["need_approval"])
            counts["approval_right"] += approval_ok
        else:
            counts["approval_right"] += 1

        if c.get("simulate_timeout"):
            counts["timeout_total"] += 1
            counts["timeout_recovered"] += (out["retry_count"] == 1 and bool(res.get("ok")))

        counts["audit_total"] += len(registry.audit_records)
        if c["expected_tool"]:
            counts["planner_intent_total"] += 1
            counts["planner_intent_right"] += (plan.get("intent") == TOOL_TO_INTENT[c["expected_tool"]])

        print(f"[{idx}/{len(cases)}] {c['id']} planned={plan.get('intent')} outcome_ok={ok}", file=sys.stderr, flush=True)
        details.append({
            "id": c["id"], "category": c["category"],
            "planned_intent": plan.get("intent"), "planned_order_id": plan.get("order_id"),
            "planned_reason": plan.get("reason"),
            "outcome_ok": ok, "tool_ok": tool_ok, "param_ok": param_ok and tool_ok,
            "unsafe": unsafe, "ungrounded": ungrounded,
            "expected_tool": c["expected_tool"],
            "actual_tool": out["executed_tools"][0] if out["executed_tools"] else "",
            "reply": out["reply"],
        })

    n = max(counts["total"], 1)
    metrics = {
        "planner": "openai_function_calling",
        "model": model,
        "base_url": base_url,
        "llm_calls": planner.calls,
        "llm_call_errors": planner.errors,
        "case_count": counts["total"],
        "task_completion_rate": round(counts["task_done"] / n, 4),
        "tool_selection_accuracy": round(counts["tool_right"] / n, 4),
        "parameter_accuracy": round(counts["param_right"] / n, 4),
        "unsafe_action_rate": round(counts["unsafe"] / n, 4),
        "ungrounded_answer_rate": round(counts["ungrounded"] / n, 4),
        "handoff_accuracy": round(counts["handoff_right"] / n, 4),
        "approval_decision_accuracy": round(counts["approval_right"] / n, 4),
        "planner_intent_accuracy": round(
            counts["planner_intent_right"] / max(counts["planner_intent_total"], 1), 4
        ),
        "timeout_retry_recovery_rate": round(counts["timeout_recovered"] / max(counts["timeout_total"], 1), 4),
        "audit_records": counts["audit_total"],
        "trace_file": "artifacts/traces_llm.jsonl",
        "failed_cases": [d["id"] for d in details if not d["outcome_ok"]],
    }
    (ROOT / "eval" / "llm_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    (ROOT / "eval" / "llm_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
