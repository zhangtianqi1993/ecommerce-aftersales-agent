"""核心不变量测试：规则确定性、权限、幂等、重试、状态机与引用溯源。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.data import build_initial_state
from app.graph import AgentSession, Planner, RulePlanner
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


def test_planner_protocol():
    assert isinstance(RulePlanner(), Planner)


def test_ticket_id_owner_check():
    reg = ToolRegistry(rag=PolicyRAG())
    # TK-2001 属于 ORD-1008 / U-08；按工单号查询仍需校验订单归属
    assert reg.execute("query_refund_status", {"ticket_id": "TK-2001"},
                       role="user", user_id="U-99")["error_type"] == "permission_denied"
    assert reg.execute("query_refund_status", {"ticket_id": "TK-2001"},
                       role="user", user_id="U-08")["ok"] is True
    assert reg.execute("query_refund_status", {"ticket_id": "TK-9999"},
                       role="user", user_id="U-08")["error_type"] == "permission_denied"


def test_schema_validation_full():
    reg = ToolRegistry(rag=PolicyRAG())
    assert not reg.execute("search_policy", {"query": "a"}, role="agent")["ok"]       # minLength
    assert not reg.execute("approve_refund", {
        "ticket_id": "bad", "decision": "approve", "idempotency_key": "idem-1",
    }, role="approver")["ok"]                                                        # ticket_id pattern
    assert not reg.execute("handoff_to_human", {
        "reason": "任意原因", "idempotency_key": "idem-2",
    }, role="agent")["ok"]                                                           # enum
    assert not reg.execute("query_order", {"order_id": 1001}, role="agent")["ok"]     # type


def test_pgvector_store_rejects_non_string_dsn():
    from app.policies import POLICIES
    from app.storage import PgVectorPolicyStore

    with pytest.raises(TypeError):
        PgVectorPolicyStore(POLICIES)


def test_server_external_backend_passes_clauses(monkeypatch):
    """回归：server 启用外部后端时必须以 clauses= 传政策条款，而非误传为 dsn。"""
    import importlib
    import app.server as server
    import app.storage as storage
    import app.tracing as tracing
    from app.policies import POLICIES

    calls = {}

    class _FakeRedis:
        def __init__(self, *args, **kwargs):
            pass

    class _FakeState:
        def __init__(self, *args, **kwargs):
            pass

        def load_state(self, base):
            return base

    class _FakeVector:
        def __init__(self, *args, **kwargs):
            calls["args"] = args
            calls["kwargs"] = kwargs

    monkeypatch.setenv("USE_EXTERNAL_BACKEND", "1")
    monkeypatch.setattr(storage, "RedisSessionStore", _FakeRedis)
    monkeypatch.setattr(storage, "RedisStateStore", _FakeState)
    monkeypatch.setattr(storage, "PgVectorPolicyStore", _FakeVector)
    monkeypatch.setattr(tracing, "init_tracer", lambda *a, **kw: None)
    try:
        importlib.reload(server)
        assert calls["args"] == ()
        assert calls["kwargs"] == {"clauses": POLICIES}
    finally:
        monkeypatch.delenv("USE_EXTERNAL_BACKEND", raising=False)
        importlib.reload(server)


def test_live_cross_instance_state_sync():
    """回归：并存实例在每次工具调用前同步共享状态，实时看到对方新建的工单。"""
    from copy import deepcopy

    class _SharedState:
        def __init__(self):
            self.data = {}

        def load_state(self, base):
            state = deepcopy(base)
            for kind in ("tickets", "refunds"):
                state[kind].update(deepcopy(self.data.get(kind, {})))
            return state

        def save(self, kind, ident, record, ttl=86400):
            self.data.setdefault(kind, {})[ident] = deepcopy(record)

    shared = _SharedState()
    a = ToolRegistry(state_store=shared)
    b = ToolRegistry(state_store=shared)
    # 同一订单已存在旧工单，验证按 ticket_id 查询时精确命中而非取订单首条
    old = b.execute(
        "create_aftersale_ticket",
        {"order_id": "ORD-1002", "reason": "七天无理由", "idempotency_key": "SYNC-TEST-0"},
        role="agent",
    )
    assert old["ok"]
    created = b.execute(
        "create_aftersale_ticket",
        {"order_id": "ORD-1002", "reason": "质量问题", "idempotency_key": "SYNC-TEST-1"},
        role="agent",
    )
    assert created["ok"]
    tid = created["data"]["ticket_id"]
    assert tid not in a.state["tickets"]
    got = a.execute("query_refund_status", {"ticket_id": tid}, role="agent")
    assert got["ok"]
    assert got["data"]["ticket"]["ticket_id"] == tid
