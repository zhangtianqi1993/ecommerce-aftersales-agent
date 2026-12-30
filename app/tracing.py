"""OpenTelemetry 本地 Trace 导出：串联会话、工单与工具调用。"""

from __future__ import annotations

import json
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


class JsonlSpanExporter(SpanExporter):
    """将 span 落盘为 JSONL，便于离线回放与评测，无需外部观测后端。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def export(self, spans) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as f:
            for span in spans:
                ctx = span.get_span_context()
                f.write(json.dumps({
                    "name": span.name,
                    "trace_id": format(ctx.trace_id, "032x"),
                    "span_id": format(ctx.span_id, "016x"),
                    "attributes": dict(span.attributes or {}),
                    "status": str(span.status.status_code),
                    "duration_ms": round((span.end_time - span.start_time) / 1e6, 3),
                }, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def init_tracer(trace_path: str | Path | None = None):
    provider = TracerProvider()
    if trace_path:
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(trace_path)))
    trace.set_tracer_provider(provider)
    return trace.get_tracer("ecommerce-aftersales-agent")
