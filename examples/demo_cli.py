"""命令行演示：多轮对话 + 人工审批 + 幂等重复提交 + 越权拦截。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.graph import AgentSession
from app.rag import PolicyRAG
from app.tools import ToolRegistry
from app.tracing import init_tracer


def main() -> None:
    rag = PolicyRAG()
    reg = ToolRegistry(audit_path=ROOT / "artifacts" / "audit.jsonl", rag=rag)
    agent = AgentSession(registry=reg, rag=rag, tracer=init_tracer(ROOT / "artifacts" / "traces.jsonl"))

    turns = [
        ("ORD-1002 七天无理由退货", "user", "U-02", "idem-demo-001"),
        ("ORD-1002 七天无理由退货", "user", "U-02", "idem-demo-001"),  # 重复提交
        ("查一下订单 ORD-1001", "user", "U-09", None),                  # 越权
        ("物流异常怎么判定和补偿", "agent", None, None),                  # 政策检索
        ("我要投诉，转人工", "user", "U-01", None),                      # 转人工
    ]
    for msg, role, uid, key in turns:
        out = agent.turn(msg, role=role, user_id=uid, idempotency_key=key, session_id="S-DEMO")
        print(f"\n> [{role}] {msg}")
        print(f"  intent={out['intent']} tool={out['executed_tools']} trace={out['trace_id']}")
        print(f"  {out['reply']}")

    pending = next((t for t in reg.state["tickets"].values() if t["status"] == "pending_approval"), None)
    if pending:
        res = reg.execute("approve_refund", {
            "ticket_id": pending["ticket_id"], "decision": "approve", "idempotency_key": "idem-approve-001",
        }, role="approver")
        print(f"\n> [approver] 审批 {pending['ticket_id']}: {res['data']['status']} / 金额 {res['data']['amount']} 元")


if __name__ == "__main__":
    main()
