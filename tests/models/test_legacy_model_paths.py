"""Legacy model module paths stay importable after layout changes."""

import importlib

import pytest

LEGACY_PATHS = [
    ("msgflux.models.http_transport", "msgflux.models.transport.http_transport"),
    ("msgflux.models.httpx", "msgflux.models.transport.httpx"),
    ("msgflux.models.multipart", "msgflux.models.transport.multipart"),
    ("msgflux.models.sse", "msgflux.models.transport.sse"),
    ("msgflux.models.chat_api", "msgflux.models.chat.api"),
    ("msgflux.models.chat_context", "msgflux.models.chat.context"),
    ("msgflux.models.chat_extensions", "msgflux.models.chat.extensions"),
    ("msgflux.models.chat_capabilities", "msgflux.models.chat.capabilities"),
    ("msgflux.models.chat_transport", "msgflux.models.chat.transport"),
    ("msgflux.models.compaction", "msgflux.models.chat.compaction"),
    ("msgflux.models.openai_compatible", "msgflux.models.chat.openai_compatible"),
    ("msgflux.models.reasoning", "msgflux.models.codecs.reasoning"),
    ("msgflux.models.usage", "msgflux.models.codecs.usage"),
    ("msgflux.models.tool_call_agg", "msgflux.models.codecs.tool_call_agg"),
    ("msgflux.models.tool_transport", "msgflux.models.codecs.tool_transport"),
]


@pytest.mark.parametrize(("legacy", "target"), LEGACY_PATHS)
def test_legacy_model_path_reexports_target(legacy, target):
    legacy_module = importlib.import_module(legacy)
    target_module = importlib.import_module(target)
    names = getattr(target_module, "__all__", None)
    if names is None:
        names = [name for name in dir(target_module) if not name.startswith("_")]
    for name in names:
        assert getattr(legacy_module, name) is getattr(target_module, name)
