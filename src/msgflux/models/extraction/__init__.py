"""Extraction models (System One extraction class).

Extraction models read typed values (spans, numbers, dates, lists, estimates,
and forecasts) out of a shared state. Cloudflare Clairic introduced this
System One branch and OpenRouter exposes it through the Extractions API.
"""

from msgflux.models.extraction.api import (
    ExtractionAPIAdapter,
    PreparedExtractionRequest,
    decode_answer_map,
    normalize_fields,
)
from msgflux.models.extraction.base import ExtractionHTTPModel
from msgflux.models.extraction.primitives import (
    Boolean,
    Compute,
    Date,
    DateTime,
    Duration,
    Enum,
    Estimate,
    ExtractionAnswer,
    ExtractionField,
    Forecast,
    List,
    Number,
    Object,
    Text,
    Time,
    answer_from_payload,
    field_from_annotation,
    normalize_field_payload,
)

__all__ = [
    "Boolean",
    "Compute",
    "Date",
    "DateTime",
    "Duration",
    "Enum",
    "Estimate",
    "ExtractionAPIAdapter",
    "ExtractionAnswer",
    "ExtractionField",
    "ExtractionHTTPModel",
    "Forecast",
    "List",
    "Number",
    "Object",
    "PreparedExtractionRequest",
    "Text",
    "Time",
    "answer_from_payload",
    "decode_answer_map",
    "field_from_annotation",
    "normalize_field_payload",
    "normalize_fields",
]
