"""OpenAI-compatible Function Calling 规划器测试（mock transport，无需真实 API Key）。"""

from __future__ import annotations

import json

from app.graph import AgentSession, Planner
from app.llm_planner import LLM_TOOLS, OpenAIFunctionCallingPlanner
from app.rag import PolicyRAG
from app.tools import ToolRegistry


def _response(tool_name: str, arguments: dict) -> str:
    return json.dumps({
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                }],
            }
        }]
    })


def test_llm_tools_schema_excludes_approval():
    names = [t["function"]["name"] for t in LLM_TOOLS]
    assert "approve_refund" not in names
    assert len(names) == 6
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in LLM_TOOLS)


def test_parse_response_maps_tool_calls():
    planner = OpenAIFunctionCallingPlanner()
    assert planner.parse_response(json.loads(_response(
        "create_aftersale_ticket",
        {"order_id": "ord-1001", "reason": "七天无理由", "idempotency_key": "idem-1"},
    ))) == {"intent": "aftersale", "order_id": "ORD-1001", "reason": "七天无理由"}
    assert planner.parse_response(json.loads(_response("query_logistics", {"order_id": "ORD-1003"})))[
        "intent"] == "logistics"


def test_parse_response_blocks_approval_and_invalid_args():
    planner = OpenAIFunctionCallingPlanner()
    assert planner.parse_response(json.loads(_response(
        "approve_refund", {"ticket_id": "TK-2002", "decision": "approve", "idempotency_key": "idem-1"}
    )))["intent"] == "handoff"
    assert planner.parse_response(json.loads(_response(
        "create_aftersale_ticket", {"order_id": "ORD-1001", "reason": "随意原因", "idempotency_key": "idem-1"}
    )))["intent"] == "handoff"
    assert planner.parse_response({"choices": [{"message": {"content": "抱歉"}}]})["intent"] == "handoff"
    assert planner.parse_response({})["intent"] == "handoff"


def test_planner_via_transport_and_agent_session():
    captured = {}

    def transport(req):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _response("query_order", {"order_id": "ORD-1001"})

    planner = OpenAIFunctionCallingPlanner(api_key="test-key", base_url="https://example.test/v1", transport=transport)
    assert isinstance(planner, Planner)
    assert planner.plan("查一下 ORD-1001")["intent"] == "order"
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert len(captured["payload"]["tools"]) == 6

    rag = PolicyRAG()
    agent = AgentSession(registry=ToolRegistry(rag=rag), rag=rag, planner=planner)
    out = agent.turn("查一下 ORD-1001", role="user", user_id="U-01")
    assert out["expected_tool"] == "query_order"
    assert out["tool_results"][0]["ok"] is True
    assert out["tool_results"][0]["data"]["item"] == "无线蓝牙耳机"
