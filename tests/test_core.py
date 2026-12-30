"""核心不变量测试：规则确定性、权限、幂等、重试、状态机与引用溯源。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.data import build_initial_state
from app.graph import AgentSession
from app.policies import BASE_NOW, evaluate_refund_eligibility
from app.rag import PolicyRAG
from app.tools import ToolRegistry


def test_deterministic_refund_rule():
    state = build_initial_state()
    ok = evaluate_refund_eligibility(state["orders"]["ORD-1001"], "七天无理由")
    assert ok["eligible"] is True and ok["amount"] == 299.0 and ok["need_approval"] is False
    big = evaluate_refund_eligibility(state["orders"]["ORD-1002"], "七天无理由")
    assert big["amount"] == 1299.0 and big["need_approval"] is True and "POL-04" in big["policy_ids"]
    expired = evaluate_refund_eligibility(state["orders"]["ORD-1004"], "七天无理由")
    assert expired["eligible"] is False


def test_rbac_and_owner_check():
    rag = PolicyRAG()
    reg = ToolRegistry(rag=rag)
    denied = reg.execute(
        "query_order", {"order_id": "ORD-1001"}, role="user", user_id="U-99"
    )
    assert denied["error_type"] == "permission_denied"
    denied_approve = reg.execute(
        "approve_refund", {"ticket_id": "TK-2001", "decision": "approve", "idempotency_key": "k-001"},
        role="user", user_id="U-01",
    )
    assert denied_approve["error_type"] == "permission_denied"


def test_idempotency_no_duplicate_ticket():
    reg = ToolRegistry(rag=PolicyRAG())
    args = {"order_id": "ORD-1001", "reason": "七天无理由", "idempotency_key": "idem-test-1"}
    r1 = reg.execute("create_aftersale_ticket", args, role="user", user_id="U-01")
    r2 = reg.execute("create_aftersale_ticket", args, role="user", user_id="U-01")
    assert r1["ok"] and r2["ok"]
    assert r2["idempotent_hit"] is True
    assert len(reg.state["tickets"]) == 2  # 1 初始 + 1 新建


def test_timeout_retry():
    agent = AgentSession()
    out = agent.turn("ORD-1001 七天无理由退货", role="user", user_id="U-01", simulate_timeout=True)
    assert out["retry_count"] == 1
    assert out["tool_results"][0]["ok"] is True


def test_info_gap_and_handoff():
    agent = AgentSession()
    out1 = agent.turn("我要退货", role="agent", gap_count=0)
    assert "请补充" in out1["reply"] and not out1["executed_tools"]
    out2 = agent.turn("我要退货", role="agent", gap_count=1)
    assert out2["handoff"] is True and "POL-08" in out2["reply"]
    assert out2["tool_results"][0]["ok"] is True
    assert any(r["tool"] == "handoff_to_human" for r in agent.registry.audit_records)


def test_rag_returns_citations():
    hits = PolicyRAG().search("单笔退款超过500元需要人工审批吗")
    assert hits and hits[0]["clause_id"] == "POL-04"


def test_graph_runs_and_replies():
    agent = AgentSession()
    out = agent.turn("ORD-1001 七天无理由退货", role="user", user_id="U-01")
    assert out["expected_tool"] == "create_aftersale_ticket"
    assert out["ticket"] is not None and "POL-01" in out["reply"]


def test_audit_log_written(tmp_path: Path):
    reg = ToolRegistry(audit_path=tmp_path / "audit.jsonl", rag=PolicyRAG())
    reg.execute("query_order", {"order_id": "ORD-1001"}, role="agent")
    assert (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip()
