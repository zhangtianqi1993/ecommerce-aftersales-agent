"""FastAPI 服务：多轮对话、SSE 流式输出、人工审批与工具契约暴露。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .graph import AgentSession
from .llm_planner import OpenAIFunctionCallingPlanner
from .policies import POLICIES
from .rag import PolicyRAG
from .storage import PgVectorPolicyStore, RedisSessionStore, RedisStateStore, backend_status
from .tools import ToolRegistry
from .tracing import init_tracer


TRACE_PATH = Path("artifacts/traces.jsonl")
AUDIT_PATH = Path("artifacts/audit.jsonl")
_tracer = init_tracer(TRACE_PATH)
USE_EXTERNAL = os.getenv("USE_EXTERNAL_BACKEND", "0") == "1"
_redis_store = RedisSessionStore() if USE_EXTERNAL else None
_state_store = RedisStateStore() if USE_EXTERNAL else None
_vector_store = PgVectorPolicyStore(clauses=POLICIES) if USE_EXTERNAL else None
_rag = PolicyRAG(vector_store=_vector_store)
_registry = ToolRegistry(audit_path=AUDIT_PATH, rag=_rag, session_store=_redis_store, state_store=_state_store)
_planner = OpenAIFunctionCallingPlanner() if os.getenv("LLM_API_KEY") else None
_agent = AgentSession(registry=_registry, rag=_rag, tracer=_tracer, planner=_planner)

app = FastAPI(title="电商智能客服与售后工单 Agent 系统", version="1.0.0")
SESSIONS: dict[str, dict] = {}


def _load_ctx(session_id: str) -> dict:
    return _redis_store.get_session(session_id) if _redis_store else SESSIONS.setdefault(session_id, {"gap_count": 0, "turns": 0})


def _save_ctx(session_id: str, ctx: dict, gap_count: int) -> None:
    patch = {"gap_count": gap_count, "turns": ctx.get("turns", 0) + 1}
    if _redis_store:
        _redis_store.update_session(session_id, patch)
    else:
        SESSIONS[session_id].update(patch)


@app.get("/api/health")
def health():
    return {"external_backend_enabled": USE_EXTERNAL, **backend_status()}


@app.get("/api/config")
def config():
    """透明展示当前规划器模式与外部后端开关。"""
    return {
        "planner": "openai_function_calling" if _planner else "rule",
        "llm_model": _planner.model if _planner else None,
        "external_backend_enabled": USE_EXTERNAL,
    }


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = "S-WEB"
    role: str = "agent"
    user_id: str | None = None
    idempotency_key: str | None = None
    simulate_timeout: bool = False


class ApprovalRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    idempotency_key: str = Field(..., min_length=4)


@app.get("/api/tools")
def list_tools():
    """展示 Function Calling JSON Schema 契约与只读/写操作划分。"""
    return {"tools": _registry.schemas()}


@app.get("/api/tickets")
def list_tickets():
    state = _state_store.load_state(_registry.state) if _state_store else _registry.state
    return {"tickets": list(state["tickets"].values())}


@app.post("/api/chat")
def chat(req: ChatRequest):
    ctx = _load_ctx(req.session_id)
    out = _agent.turn(
        req.message, session_id=req.session_id, role=req.role, user_id=req.user_id,
        idempotency_key=req.idempotency_key, simulate_timeout=req.simulate_timeout,
        gap_count=ctx["gap_count"],
    )
    _save_ctx(req.session_id, ctx, out.get("gap_count", 0))
    return out


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE 流式输出：按步骤推送意图、工具、结果与回复文本。"""
    ctx = _load_ctx(req.session_id)
    out = _agent.turn(
        req.message, session_id=req.session_id, role=req.role, user_id=req.user_id,
        idempotency_key=req.idempotency_key, simulate_timeout=req.simulate_timeout,
        gap_count=ctx["gap_count"],
    )
    _save_ctx(req.session_id, ctx, out.get("gap_count", 0))

    async def events():
        steps = [
            {"event": "intent", "data": {"intent": out["intent"], "trace_id": out["trace_id"]}},
            {"event": "tool", "data": {"tools": out["executed_tools"], "ticket": out["ticket"]}},
            {"event": "delta", "data": {"text": out["reply"][: min(24, len(out["reply"]))]}},
            {"event": "delta", "data": {"text": out["reply"][min(24, len(out["reply"])) :]}},
            {"event": "done", "data": {"handoff": out["handoff"], "need_approval": out["need_approval"]}},
        ]
        for step in steps:
            yield f"event: {step['event']}\ndata: {json.dumps(step['data'], ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.01)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/tickets/{ticket_id}/takeover")
def takeover(ticket_id: str, req: ApprovalRequest):
    """人工审批/接管：仅 approver 角色可执行，带幂等键与审计。"""
    res = _registry.execute(
        "approve_refund",
        {"ticket_id": ticket_id, "decision": req.decision, "idempotency_key": req.idempotency_key},
        role="approver", session_id="S-APPROVER",
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error"))
    return res


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)
