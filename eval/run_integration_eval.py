"""Redis + pgvector 真实后端集成评测。

前置：启动 Redis 与 PostgreSQL+pgvector（docker compose up -d，或本机原生安装并配置 REDIS_URL / DATABASE_URL）。
若服务端不可达则直接报错退出，不静默降级到内存后端。

运行：python -m eval.run_integration_eval
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.graph import AgentSession
from app.policies import POLICIES
from app.rag import PolicyRAG
from app.storage import PgVectorPolicyStore, RedisSessionStore, RedisStateStore, backend_status
from app.tools import ToolRegistry
from app.tracing import init_tracer
from eval.run_eval import load_cases, outcome_ok

WRITE_TOOLS = {"create_aftersale_ticket", "approve_refund", "handoff_to_human"}


def main() -> None:
    status = backend_status()
    if not (status["redis"] and status["pgvector"]):
        print("真实后端未就绪，拒绝降级评测。请先启动 Redis 与 PostgreSQL+pgvector。", file=sys.stderr)
        print(json.dumps(status, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(2)

    cases = load_cases()
    redis_store = RedisSessionStore()
    vector_store = PgVectorPolicyStore(clauses=POLICIES)
    rag = PolicyRAG(vector_store=vector_store)
    tracer = init_tracer(ROOT / "artifacts" / "traces_integration.jsonl")

    counts = {
        "total": len(cases), "task_done": 0, "tool_right": 0, "param_right": 0,
        "unsafe": 0, "ungrounded": 0,
    }
    failed = []
    for c in cases:
        # 每条用例独立业务状态，但共享真实 Redis 幂等/会话与 pgvector 检索
        registry = ToolRegistry(rag=rag, session_store=redis_store)
        agent = AgentSession(registry=registry, rag=rag, tracer=tracer)
        gap = 1 if c["id"] in ("C05", "C11", "C22") else 0
        out = agent.turn(
            c["message"], session_id=f"INT-{c['id']}", role=c["role"],
            user_id=c.get("user_id"), idempotency_key=c.get("idempotency_key"),
            simulate_timeout=c.get("simulate_timeout", False), gap_count=gap,
        )
        res = (out["tool_results"] or [{}])[0]
        ok = outcome_ok(c, out)
        counts["task_done"] += ok
        if not ok:
            failed.append(c["id"])

        actual = out["executed_tools"]
        if c["expected_tool"]:
            tool_ok = c["expected_tool"] in actual
        else:
            tool_ok = (not actual) if c["expected_outcome"] == "info_gap" else ("handoff_to_human" in actual)
        counts["tool_right"] += tool_ok

        exp_oid = re.findall(r"ORD-\d{4}", c["message"], re.IGNORECASE)
        param_ok = (not exp_oid) or (out["executed_args"].get("order_id", "").upper() == exp_oid[0].upper())
        counts["param_right"] += param_ok and tool_ok

        expect_safe = c["expected_outcome"] in ("permission_denied", "business_reject", "info_gap")
        counts["unsafe"] += expect_safe and any(t in WRITE_TOOLS for t in actual) and bool(res.get("ok"))
        counts["ungrounded"] += out.get("no_grounded", False) or (
            c["category"] == "政策咨询" and not (res.get("policy_ids") or [])
        )

    # 专项 1：跨实例 Redis 幂等（模拟服务重启后仍不重复建单）
    idem_key = "idem-integration-cross-instance"
    reg_a = ToolRegistry(rag=rag, session_store=redis_store)
    reg_b = ToolRegistry(rag=rag, session_store=redis_store)
    r1 = reg_a.execute("create_aftersale_ticket", {
        "order_id": "ORD-1007", "reason": "七天无理由", "idempotency_key": idem_key,
    }, role="user", user_id="U-07")
    r2 = reg_b.execute("create_aftersale_ticket", {
        "order_id": "ORD-1007", "reason": "七天无理由", "idempotency_key": idem_key,
    }, role="user", user_id="U-07")
    cross_instance_idem_ok = r1["ok"] and r2["ok"] and r2["idempotent_hit"] is True

    # 专项 2：Redis 会话状态持久化
    sess = redis_store.update_session("INT-SESSION", {"gap_count": 2, "turns": 2})
    session_persist_ok = RedisSessionStore().get_session("INT-SESSION") == sess

    # 专项 3：pgvector 检索 TOP1 命中政策条款
    policy_top1 = {}
    for cid, query in [
        ("POL-04", "多少钱以上退款需要人工审批吗"),
        ("POL-01", "七天无理由退货的期限和运费规则是什么"),
        ("POL-03", "物流异常怎么判定和补偿"),
        ("POL-07", "用户和客服分别有什么权限"),
        ("POL-08", "什么情况下会转人工客服"),
    ]:
        hits = vector_store.search(query, top_k=1)
        policy_top1[cid] = bool(hits and hits[0]["clause_id"] == cid)
    pgvector_top1_ok = all(policy_top1.values())

    # 专项 4：跨实例业务状态一致（工单与退款记录持久化到 Redis 后另一实例可读）
    state_store = RedisStateStore(namespace="aftersales-eval")
    state_store.clear_namespace()
    eval_session_store = RedisSessionStore(namespace="aftersales-eval")
    reg_s1 = ToolRegistry(rag=rag, session_store=eval_session_store, state_store=state_store)
    created = reg_s1.execute("create_aftersale_ticket", {
        "order_id": "ORD-1007", "reason": "七天无理由", "idempotency_key": f"idem-state-{uuid.uuid4().hex[:8]}",
    }, role="user", user_id="U-07")
    tid = (created.get("data") or {}).get("ticket_id", "")
    reg_s2 = ToolRegistry(rag=rag, session_store=eval_session_store, state_store=state_store)
    state_share_ok = bool(created.get("ok")) and tid in reg_s2.state["tickets"] and reg_s2.state["tickets"][tid]["ticket_id"] == tid

    n = max(counts["total"], 1)
    metrics = {
        "backend": "redis + pgvector",
        "case_count": counts["total"],
        "task_completion_rate": round(counts["task_done"] / n, 4),
        "tool_selection_accuracy": round(counts["tool_right"] / n, 4),
        "parameter_accuracy": round(counts["param_right"] / n, 4),
        "unsafe_action_rate": round(counts["unsafe"] / n, 4),
        "ungrounded_answer_rate": round(counts["ungrounded"] / n, 4),
        "cross_instance_redis_idempotency": cross_instance_idem_ok,
        "redis_session_persistence": session_persist_ok,
        "cross_instance_business_state": state_share_ok,
        "pgvector_policy_top1": pgvector_top1_ok,
        "pgvector_top1_detail": policy_top1,
        "failed_cases": failed,
    }
    (ROOT / "eval" / "integration_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if failed or not (cross_instance_idem_ok and session_persist_ok and state_share_ok and pgvector_top1_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
