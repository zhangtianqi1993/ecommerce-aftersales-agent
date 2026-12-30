"""API 层测试：工具契约、多轮对话、SSE 流式与人工审批端点。"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.server import app

client = TestClient(app)


def test_tool_contracts():
    r = client.get("/api/tools")
    assert r.status_code == 200
    tools = {t["name"]: t for t in r.json()["tools"]}
    assert len(tools) == 7
    assert tools["query_order"]["read_only"] is True
    assert tools["create_aftersale_ticket"]["read_only"] is False
    assert "idempotency_key" in tools["create_aftersale_ticket"]["parameters"]["required"]


def test_chat_and_idempotency():
    payload = {
        "message": "ORD-1007 七天无理由退货", "session_id": "S-API-1",
        "role": "user", "user_id": "U-07", "idempotency_key": "idem-api-001",
    }
    r1 = client.post("/api/chat", json=payload)
    r2 = client.post("/api/chat", json=payload)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["ticket"]["ticket_id"] == r2.json()["ticket"]["ticket_id"]
    assert r2.json()["tool_results"][0]["idempotent_hit"] is True


def test_sse_stream():
    r = client.post("/api/chat/stream", json={
        "message": "ORD-1003 物流异常", "session_id": "S-API-SSE", "role": "agent",
    })
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "event: done" in r.text


def test_approval_endpoint():
    r = client.post("/api/chat", json={
        "message": "ORD-1002 七天无理由退货", "session_id": "S-API-2",
        "role": "user", "user_id": "U-02", "idempotency_key": "idem-api-002",
    })
    ticket_id = r.json()["ticket"]["ticket_id"]
    assert r.json()["need_approval"] is True
    ap = client.post(f"/api/tickets/{ticket_id}/takeover", json={
        "decision": "approve", "idempotency_key": "idem-approve-api-002",
    })
    assert ap.status_code == 200
    assert ap.json()["data"]["status"] == "processing"
