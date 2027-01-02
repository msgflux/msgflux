"""Shared mapping copies preserve deepcopy semantics and provider isolation."""

from collections import OrderedDict, UserDict
from copy import deepcopy
from types import MappingProxyType

import pytest

from msgflux._private import history_copy
from msgflux.models.chat.openai_compatible import OpenAICompatibleChatCompletion
from msgflux.models.providers.anthropic import AnthropicChatCompletion
from msgflux.tools import ToolCatalogEntry, ToolRef
from msgflux.tools.runtime import ToolIntent, _copy_mapping


def test_copy_mapping_preserves_plain_structures_bytes_tuples_and_aliases():
    shared = ["a", {"b": 1}]
    source = {
        "plain": {"items": [1, 2.5, True, None]},
        "bytes": b"\x00\xff",
        "tuple": (1, [2]),
        "alias_a": shared,
        "alias_b": shared,
        "non_string": {1: "one", (2, 3): "pair"},
        "huge": 10**1000,
    }
    copied = _copy_mapping(source, "schema")
    assert copied == source
    assert copied is not source
    assert copied["plain"] is not source["plain"]
    assert copied["bytes"] is source["bytes"]
    assert isinstance(copied["tuple"], tuple)
    assert copied["alias_a"] is copied["alias_b"]
    assert copied["alias_a"] is not shared
    assert copied["non_string"] == source["non_string"]


def test_copy_mapping_preserves_opaque_copy_hooks_nan_and_cycles():
    class Marker:
        def __init__(self, value):
            self.value = value
            self.copied = 0

        def __deepcopy__(self, memo):
            result = Marker(self.value)
            result.copied = self.copied + 1
            return result

    marker = Marker(7)
    source = {
        "marker": marker,
        "nan": float("nan"),
        "inf": float("inf"),
        "neg_zero": -0.0,
        "mapping": UserDict({"nested": [1]}),
        "ordered": OrderedDict([("type", "object")]),
    }
    source["cycle"] = source
    copied = _copy_mapping(source, "schema")
    assert copied is not source
    assert copied["marker"] is not marker
    assert copied["marker"].value == marker.value
    assert copied["marker"].copied == 1
    assert copied["nan"] != copied["nan"]
    assert copied["inf"] == float("inf")
    assert copied["neg_zero"] == 0.0
    assert str(copied["neg_zero"]) == "-0.0"
    assert copied["mapping"] == {"nested": [1]}
    assert type(copied["mapping"]) is UserDict
    assert type(copied["ordered"]) is OrderedDict
    assert copied["cycle"] is not copied
    assert copied["cycle"] is not source
    assert copied["cycle"]["cycle"] is copied["cycle"]


def test_copy_mapping_keeps_semantics_without_optional_native_helpers(monkeypatch):
    monkeypatch.setattr(history_copy, "_copy_flat", None)
    monkeypatch.setattr(history_copy, "_plain_tree", None)
    plain = {"a": {"b": [1, 2]}, "scalar": 3, "bytes": b"x"}
    copied_plain = _copy_mapping(plain, "schema")
    assert copied_plain == plain
    assert copied_plain is not plain
    assert copied_plain["a"] is not plain["a"]
    assert copied_plain["a"]["b"] is not plain["a"]["b"]

    source = {"a": {"b": [1, 2]}, "shared": ["x"]}
    source["alias"] = source["shared"]
    copied = _copy_mapping(source, "schema")
    assert copied == source
    assert copied is not source
    assert copied["a"] is not source["a"]
    assert copied["alias"] is copied["shared"]
    assert copied["alias"] is not source["shared"]


@pytest.mark.parametrize("wrap", [MappingProxyType, UserDict])
def test_mapping_inputs_are_detached_plain_dicts(wrap):
    from msgflux.tools.definitions import ToolSpec

    original = {"type": "object", "properties": {"x": {"type": "string"}}}
    source = wrap(original)
    intent = ToolIntent(id="1", name="lookup", arguments=source)
    spec = ToolSpec.from_function_schema(
        {"type": "function", "function": {"name": "lookup", "parameters": source}}
    )
    for value in (intent.arguments, spec.parameters):
        assert type(value) is dict
        assert value == original
        value["properties"]["x"]["type"] = "integer"
        assert original["properties"]["x"]["type"] == "string"


def test_mapping_inputs_normalize_root_but_projection_preserves_copy_hooks():
    from msgflux.tools.definitions import ToolSpec

    class Schema(dict):
        def __deepcopy__(self, memo):
            copied = Schema(self)
            copied["copied"] = True
            return copied

    schema = Schema(type="object", properties={})
    copied = _copy_mapping(schema, "schema")
    assert type(copied) is dict
    assert copied == schema
    assert copied["properties"] is not schema["properties"]
    assert copied is not schema

    spec = ToolSpec(name="lookup", parameters=schema)
    converted = spec.to_chat_completion_tool()["function"]["parameters"]
    assert isinstance(converted, Schema)
    assert converted == {"type": "object", "properties": {}, "copied": True}


@pytest.mark.parametrize("invalid", [None, [], "text", 1])
def test_copy_mapping_rejects_non_mappings(invalid):
    with pytest.raises(TypeError, match="must be a mapping"):
        _copy_mapping(invalid, "schema")


def test_responses_tool_projection_does_not_alias_catalog_schema():
    entry = ToolCatalogEntry(
        ref=ToolRef(library_id="lib", tool_id="lookup"),
        description="Lookup",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        annotations={},
    )
    tool = OpenAICompatibleChatCompletion._entry_to_responses_tool(entry)
    assert tool["type"] == "function"
    tool["parameters"]["properties"]["query"]["type"] = "integer"
    tool["parameters"]["required"].append("mutated")
    expected = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    assert entry.input_schema == expected
    assert entry.to_function_schema()["function"]["parameters"] == expected


def test_anthropic_tool_conversion_preserves_custom_mapping_and_defaults():
    ordered = OrderedDict([("type", "object"), ("properties", {})])
    converted = AnthropicChatCompletion._convert_tool_schema(
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": ordered},
        }
    )
    assert converted["input_schema"] == ordered
    assert isinstance(converted["input_schema"], OrderedDict)
    assert converted["input_schema"] is not ordered

    defaulted = AnthropicChatCompletion._convert_tool_schema(
        {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    )
    assert defaulted["input_schema"] == {"type": "object"}
    # The replacement matches deepcopy semantics for non-dict parameters.
    assert AnthropicChatCompletion._convert_tool_schema(
        {"type": "function", "function": {"name": "x", "parameters": [1, 2]}}
    )["input_schema"] == deepcopy([1, 2])

    user_dict = UserDict({"type": "object"})
    converted_user = AnthropicChatCompletion._convert_tool_schema(
        {"type": "function", "function": {"name": "x", "parameters": user_dict}}
    )
    assert converted_user["input_schema"] == user_dict
    assert isinstance(converted_user["input_schema"], UserDict)
    assert converted_user["input_schema"] is not user_dict
