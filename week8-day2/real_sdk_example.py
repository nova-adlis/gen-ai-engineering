#!/usr/bin/env python3
"""
The same instrumentation as observability_lab.py, written with the REAL SDKs.
STATUS: syntax-checked only (ast.parse).  NOT RUN: neither `opentelemetry` nor
`mlflow` is installed in my sandbox and it has no network.  Treat it as a
starting point and check each call against the current documentation.

What was verified against primary pages (2026-12-17):
  * GenAI attribute names, span names/kinds, requirement levels, the content
    capture variable OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT
      -> github.com/open-telemetry/semantic-conventions-genai (docs/gen-ai/...)
  * MLflow names (@mlflow.trace, mlflow.start_span, SpanType, span.set_attributes,
    mlflow.update_current_trace, mlflow.tracing.configure(span_processors=...),
    MLFLOW_TRACE_SAMPLING_RATIO, OTLP endpoint /v1/traces + header
    x-mlflow-experiment-id, mlflow.log_feedback)
      -> mlflow.org/docs/latest/genai/tracing/...
NOT verified (written from memory): the OpenTelemetry Python API/SDK class and
module names (TracerProvider, BatchSpanProcessor, OTLPSpanExporter,
TraceIdRatioBased) and the `mlflow server` command-line flags.

Install (in a virtual environment; run these yourself):
    pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
    pip install mlflow            # server + client;  production apps: pip install mlflow-tracing
"""

# ---------------------------------------------------------------------------
# A. OpenTelemetry (vendor-neutral): spans with GenAI attributes, OTLP export
# ---------------------------------------------------------------------------


def otel_demo():
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    from opentelemetry.trace import SpanKind, Status, StatusCode

    # Head sampling: keep 10 % of traces, decided from the trace id (consistent
    # across services).  Tail sampling (keep errors and slow traces) is done in
    # the OpenTelemetry Collector (tail_sampling processor), not in the SDK.
    provider = TracerProvider(
        resource=Resource.create({"service.name": "support-agent"}),
        sampler=ParentBased(TraceIdRatioBased(0.10)),
    )
    # To send to an OTLP/HTTP endpoint (for example MLflow >= 3.6 at /v1/traces):
    #   export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:5000/v1/traces
    #   export OTEL_EXPORTER_OTLP_TRACES_HEADERS=x-mlflow-experiment-id=<id>
    #   from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    #   provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer("support-agent")

    # Span names follow the GenAI conventions: "invoke_agent {agent}",
    # "chat {model}" (kind CLIENT), "execute_tool {tool}" (kind INTERNAL).
    with tracer.start_as_current_span("invoke_agent support_agent", kind=SpanKind.INTERNAL) as agent:
        agent.set_attribute("gen_ai.operation.name", "invoke_agent")
        agent.set_attribute("gen_ai.agent.name", "support_agent")

        with tracer.start_as_current_span("chat qwen2.5:7b", kind=SpanKind.CLIENT) as chat:
            chat.set_attribute("gen_ai.operation.name", "chat")          # Required
            chat.set_attribute("gen_ai.provider.name", "ollama")         # Required
            chat.set_attribute("gen_ai.request.model", "qwen2.5:7b")
            chat.set_attribute("gen_ai.usage.input_tokens", 350)
            chat.set_attribute("gen_ai.usage.output_tokens", 30)
            chat.set_attribute("gen_ai.response.finish_reasons", ["tool_calls"])
            # gen_ai.input.messages / gen_ai.output.messages are Opt-In: record them only
            # when OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT allows it (default NO_CONTENT).

        with tracer.start_as_current_span("execute_tool lookup_order", kind=SpanKind.INTERNAL) as tool:
            tool.set_attribute("gen_ai.operation.name", "execute_tool")  # Required
            tool.set_attribute("gen_ai.tool.name", "lookup_order")       # Required
            tool.set_attribute("gen_ai.tool.type", "function")
            try:
                raise TimeoutError("order service did not answer")
            except TimeoutError as e:
                tool.set_attribute("error.type", "timeout")              # Conditionally Required on failure
                tool.set_status(Status(StatusCode.ERROR, str(e)))
                tool.record_exception(e)
    provider.shutdown()


# ---------------------------------------------------------------------------
# B. MLflow tracing: decorator, manual spans, masking, feedback
# ---------------------------------------------------------------------------


def mlflow_demo():
    import mlflow
    from mlflow.entities import SpanType

    mlflow.set_tracking_uri("http://localhost:5000")       # a running `mlflow server`
    mlflow.set_experiment("support-agent")

    # PII masking BEFORE export: client-side span processors mutate spans in place.
    def mask(span):
        # mutate span inputs/outputs/attributes here (see the masking page of the MLflow docs)
        pass

    mlflow.tracing.configure(span_processors=[mask])

    # Automatic tracing for a supported library (one line):
    #   mlflow.openai.autolog()      mlflow.anthropic.autolog()      mlflow.langchain.autolog()

    @mlflow.trace(span_type=SpanType.TOOL, name="lookup_order")
    def lookup_order(order_id: int) -> dict:
        return {"order_id": order_id, "status": "shipped"}

    @mlflow.trace(span_type=SpanType.AGENT, name="support_agent")
    def support_agent(question: str, user_id: str) -> str:
        mlflow.update_current_trace(tags={"env": "prod"}, metadata={"mlflow.trace.user": user_id})
        with mlflow.start_span(name="chat", span_type=SpanType.LLM) as span:
            span.set_inputs({"question": question})
            order = lookup_order(1042)
            span.set_attributes({"gen_ai.request.model": "qwen2.5:7b"})
            answer = f"Order {order['order_id']} is {order['status']}."
            span.set_outputs({"answer": answer})
        return answer

    support_agent("Where is order 1042?", user_id="u-17")

    # Production: sample traces with MLFLOW_TRACE_SAMPLING_RATIO (env var, default 1.0) or per
    # root function: @mlflow.trace(sampling_ratio_override=0.1).  The slim production package
    # is `mlflow-tracing`.

    # Attach a human or judge verdict to a trace after the fact (needs MLflow >= 3.2):
    traces = mlflow.search_traces(filter_string="trace.status = 'OK'", max_results=1, return_type="list")
    if traces:
        from mlflow.entities import AssessmentSource, AssessmentSourceType
        mlflow.log_feedback(
            trace_id=traces[0].info.trace_id, name="thumbs_up", value=True,
            source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="reviewer-1"),
            rationale="Correct and polite.")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "otel"
    {"otel": otel_demo, "mlflow": mlflow_demo}[which]()
