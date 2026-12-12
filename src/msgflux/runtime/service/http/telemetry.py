"""HTTP instrumentation using the host's existing OpenTelemetry providers."""

from opentelemetry import metrics, trace
from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware

_IDENTITY_FIELDS = ("agent_id", "thread_id", "run_id", "request_id")


def _span_details(scope):
    # Routing has not run yet. Never use concrete thread IDs in span names.
    return scope.get("method", "HTTP"), {}


def telemetry_middleware(app, instance_id: str):
    def request_hook(span, _scope):
        if span.is_recording():
            span.set_attribute("msgflux.service.instance_id", instance_id)

    return OpenTelemetryMiddleware(
        app,
        tracer_provider=trace.get_tracer_provider(),
        meter_provider=metrics.get_meter_provider(),
        default_span_details=_span_details,
        server_request_hook=request_hook,
        exclude_spans=["receive", "send"],
        http_capture_headers_server_request=[],
        http_capture_headers_server_response=[],
        http_capture_headers_sanitize_fields=[
            "authorization",
            "proxy-authorization",
            "cookie",
            "set-cookie",
            ".*api.*key.*",
            ".*token.*",
        ],
    )


def annotate_http_route(method, template, params) -> None:
    """Use the resolved route and IDs after routing, including on auth errors."""
    span = trace.get_current_span()
    if span.is_recording():
        span.update_name(f"{method} {template}")
        span.set_attribute("http.route", template)
        _annotate_identities(span, params)


def annotate_http_result(value) -> None:
    """Attach receipt identities without recording response content."""
    span = trace.get_current_span()
    if span.is_recording():
        _annotate_identities(
            span, {name: getattr(value, name, None) for name in _IDENTITY_FIELDS}
        )


def _annotate_identities(span, identities):
    for name in _IDENTITY_FIELDS:
        identity = identities.get(name)
        if isinstance(identity, str) and identity:
            span.set_attribute(f"msgflux.{name}", identity)
