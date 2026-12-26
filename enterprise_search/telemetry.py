from __future__ import annotations

import logging

from enterprise_search.config import Settings

logger = logging.getLogger(__name__)


def configure_telemetry(settings: Settings) -> bool:
    """Send OpenTelemetry traces to Arize when all credentials are configured."""
    if not (
        settings.arize_otlp_endpoint
        and settings.arize_api_key
        and settings.arize_space_id
    ):
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(
            resource=Resource.create({"service.name": "enterprise-search"})
        )
        exporter = OTLPSpanExporter(
            endpoint=settings.arize_otlp_endpoint,
            headers={
                "api_key": settings.arize_api_key.get_secret_value(),
                "space_id": settings.arize_space_id,
            },
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        return True
    except Exception:
        logger.exception("Could not configure Arize OTLP tracing")
        return False
