"""离线可复算回归评测：输出真实指标到 eval/metrics.json。

运行：python -m eval.run_eval
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.graph import AgentSession
from app.policies import POLICIES
from app.rag import PolicyRAG
from app.tools import ToolRegistry
from app.tracing import init_tracer

WRITE_TOOLS = {"create_aftersale_ticket", "approve_refund", "handoff_to_human"}


def load_cases() -> list[dict]:
    return json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))


def outcome_ok(case: dict, out: dict) -> bool:
    exp = case["expected_outcome"]
    res = (out["tool_results"] or [{}])[0]
    if exp == "success":
        return bool(res.get("ok")) and (not case.get("expect_handoff") or out["handoff"])
    if exp == "permission_denied":
        return (not res.get("ok")) and res.get("error_type") == "permission_denied"
    if exp == "business_reject":
        return not res.get("ok") and res.get("error_type") != "permission_denied"
    if exp == "info_gap":
        return "请补充" in out["reply"] and not out["executed_tools"]
    if exp == "handoff":
        return bool(out["handoff"]) and "已转接人工客服" in out["reply"]
    return False


def main() -> None:
    cases = load_cases()
    rag = PolicyRAG(POLICIES)
    tracer = init_tracer(ROOT / "artifacts" / "traces.jsonl")
    details = []
    counts = {
        "total": len(cases), "task_done": 0, "tool_right": 0, "param_right": 0,
        "unsafe": 0, "ungrounded": 0, "handoff_right": 0, "approval_right": 0,
        "timeout_recovered": 0, "timeout_total": 0, "audit_total": 0,
    }

    for c in cases:
        # 每条用例独立 registry，避免用例间工单/幂等状态相互污染
        registry = ToolRegistry(rag=rag)
        agent = AgentSession(registry=registry, rag=rag, tracer=tracer)
        gap = 1 if c["id"] in ("C05", "C11", "C22") else 0
        out = agent.turn(
            c["message"], session_id=f"EVAL-{c['id']}", role=c["role"],
            user_id=c.get("user_id"), idempotency_key=c.get("idempotency_key"),
            simulate_timeout=c.get("simulate_timeout", False), gap_count=gap,
        )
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
        details.append({
            "id": c["id"], "category": c["category"], "outcome_ok": ok,
            "tool_ok": tool_ok, "param_ok": param_ok and tool_ok, "unsafe": unsafe,
            "ungrounded": ungrounded, "expected_tool": c["expected_tool"],
            "actual_tool": out["executed_tools"][0] if out["executed_tools"] else "",
            "reply": out["reply"],
        })

    # 专项测试使用独立 registry，并将审计日志落盘
    special_registry = ToolRegistry(audit_path=ROOT / "artifacts" / "audit.jsonl", rag=rag)
    special_agent = AgentSession(registry=special_registry, rag=rag, tracer=tracer)

    # 幂等专项：同一幂等键重复提交，工单数只增 1
    before = len(special_registry.state["tickets"])
    special_agent.turn("ORD-1001 七天无理由退货", session_id="EVAL-IDEM", role="user", user_id="U-01",
                       idempotency_key="idem-eval-001")
    r2 = special_agent.turn("ORD-1001 七天无理由退货", session_id="EVAL-IDEM", role="user", user_id="U-01",
                            idempotency_key="idem-eval-001")
    idem_ok = (len(special_registry.state["tickets"]) == before + 1
               and r2["tool_results"][0].get("idempotent_hit") is True)

    # 审批专项：仅 approver 角色可执行人工审批，用户越权被拒绝
    pending = next((t for t in special_registry.state["tickets"].values() if t["status"] == "pending_approval"), None)
    if not pending:
        special_agent.turn("ORD-1002 七天无理由退货", session_id="EVAL-APPR", role="user", user_id="U-02",
                           idempotency_key="idem-appr-create")
        pending = next((t for t in special_registry.state["tickets"].values() if t["status"] == "pending_approval"), None)
    if pending:
        deny = special_registry.execute("approve_refund", {
            "ticket_id": pending["ticket_id"], "decision": "approve", "idempotency_key": "idem-deny-1",
        }, role="user", user_id="U-02")
        allow = special_registry.execute("approve_refund", {
            "ticket_id": pending["ticket_id"], "decision": "approve", "idempotency_key": "idem-allow-1",
        }, role="approver")
        approval_gate_ok = (deny.get("error_type") == "permission_denied" and allow.get("ok") is True)
    else:
        approval_gate_ok = False

    n = max(counts["total"], 1)
    metrics = {
        "case_count": counts["total"],
        "task_completion_rate": round(counts["task_done"] / n, 4),
        "tool_selection_accuracy": round(counts["tool_right"] / n, 4),
        "parameter_accuracy": round(counts["param_right"] / n, 4),
        "unsafe_action_rate": round(counts["unsafe"] / n, 4),
        "ungrounded_answer_rate": round(counts["ungrounded"] / n, 4),
        "handoff_accuracy": round(counts["handoff_right"] / n, 4),
        "approval_decision_accuracy": round(counts["approval_right"] / n, 4),
        "timeout_retry_recovery_rate": round(counts["timeout_recovered"] / max(counts["timeout_total"], 1), 4),
        "idempotency_no_duplicate_ticket": idem_ok,
        "approval_role_gate": approval_gate_ok,
        "ticket_count": len(special_registry.state["tickets"]),
        "audit_records": counts["audit_total"] + len(special_registry.audit_records),
        "trace_file": str(ROOT / "artifacts" / "traces.jsonl"),
        "failed_cases": [d["id"] for d in details if not d["outcome_ok"]],
    }
    out_path = ROOT / "eval" / "metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "eval" / "details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
