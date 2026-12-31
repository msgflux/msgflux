"""Restore provider continuation codecs without restoring execution authority."""

from collections.abc import Mapping

from msgflux.models.tool_adapters.base import ToolTransportAdapter
from msgflux.models.tool_adapters.openai_patch import OpenAIApplyPatchAdapter
from msgflux.models.tool_adapters.openai_shell import OpenAIShellAdapter

try:
    from msgspec_ext.json_guard import pending_records as _pending_records
except ImportError:
    _pending_records = None

_ADAPTERS: tuple[ToolTransportAdapter, ...] = (
    OpenAIShellAdapter(),
    OpenAIApplyPatchAdapter(),
)
_HISTORY_ADAPTERS = {
    kind: adapter
    for adapter in _ADAPTERS
    for kind in (adapter.item_type, adapter.output_type)
}


def native_item_types(*, output=False):
    return {
        adapter.output_type if output else adapter.item_type for adapter in _ADAPTERS
    }


_CALL_TYPES = {"function_call", *native_item_types()}
_OUTPUT_TYPES = {"function_call_output", *native_item_types(output=True)}
_TOOL_ACTIONS = {
    **dict.fromkeys(_CALL_TYPES, True),
    **dict.fromkeys(_OUTPUT_TYPES, False),
}


def pending_tool_calls(items, *, _prefix=None) -> dict[str, Mapping]:
    """Return call IDs awaiting an output mapped to their latest call item."""
    if _pending_records is not None and type(items) is list:
        private = _prefix is not None and _prefix.exclusive
        start = _prefix.tools_closed_through if private else 0
        edits = _prefix.edits if private else None
        result = _pending_records(items, start, "type", "call_id", "id", _TOOL_ACTIONS)
        if result is not None:
            through, pending = result
            if private and _prefix.exclusive and _prefix.edits == edits:
                _prefix.tools_closed_through = through
            return pending

    pending: dict[str, Mapping] = {}
    for item in items:
        if type(item) is not dict and not isinstance(item, Mapping):
            continue
        call_id = item.get("call_id") or item.get("id")
        if not isinstance(call_id, str) or not call_id:
            continue
        if item.get("type") in _CALL_TYPES:
            pending[call_id] = item
        elif item.get("type") in _OUTPUT_TYPES:
            pending.pop(call_id, None)
    return pending


def history_adapter(item) -> ToolTransportAdapter | None:
    adapter = _HISTORY_ADAPTERS.get(item.get("type"))
    if adapter is None:
        return None
    metadata = item.get("metadata", {}).get("tool_transport")
    if metadata is not None and transport_adapter(metadata).codec != adapter.codec:
        raise ValueError("History item does not match tool transport")
    return adapter


def transport_adapter(metadata) -> ToolTransportAdapter:
    # Deliberately closed registry: checkpoints cannot name importable code.
    if not isinstance(metadata, Mapping):
        raise ValueError("Tool transport metadata must be a mapping")
    adapter = next(
        (adapter for adapter in _ADAPTERS if metadata.get("codec") == adapter.codec),
        None,
    )
    if (
        adapter is None
        or type(metadata.get("version")) is not int
        or metadata["version"] != adapter.version
    ):
        raise ValueError("Unknown tool transport codec or version")
    if not isinstance(metadata.get("name"), str) or not metadata["name"]:
        raise ValueError("Tool transport requires a logical name")
    adapter.validate_metadata(metadata)
    return adapter


def validate_native_calls(native_calls, intents):
    if not isinstance(native_calls, Mapping):
        raise ValueError("Native calls must be a mapping")
    by_id = {intent["id"]: intent for intent in intents}
    for call_id, metadata in native_calls.items():
        transport_adapter(metadata)
        if call_id not in by_id or by_id[call_id]["name"] != metadata["name"]:
            raise ValueError("Tool transport does not match the pending intent")


def render_native_output(call_id, result, metadata, *, error=None):
    return transport_adapter(metadata).render(call_id, result, metadata, error=error)
