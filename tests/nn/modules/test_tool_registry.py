import asyncio
from copy import deepcopy

import msgspec
import pytest

from msgflux.nn.modules.module import Module
from msgflux.nn.modules.tool_runtime import (
    LoadingSpec,
    ToolDefinition,
    ToolRef,
    ToolRegistry,
)
from msgflux.tools.definitions import ToolCatalog


class RecordingExecutor(Module):
    def __init__(self, *, result=None, error=None):
        super().__init__()
        self.result = result
        self.error = error
        self.calls = []
        self.started = asyncio.Event()
        self.release = None

    def forward(self, **arguments):
        self.calls.append(arguments)
        if self.error is not None:
            raise self.error
        return self.result

    async def aforward(self, **arguments):
        self.calls.append(arguments)
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.result


def make_definition(name="lookup", **overrides):
    values = {
        "name": name,
        "executor": RecordingExecutor(result={"found": True}),
        "description": "Look up an inventory item.",
        "input_schema": {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
        },
    }
    values.update(overrides)
    return ToolDefinition(**values)


def test_registry_owns_stable_definitions_without_executor_modules():
    definition = make_definition()
    registry = ToolRegistry("warehouse_tools", [definition])

    ref = registry.ref("lookup")

    assert ref == ToolRef(library_id="warehouse_tools", tool_id="lookup")
    assert registry.get(ref) is definition
    assert not hasattr(registry, "executors")
    with pytest.raises(ValueError, match="already registered"):
        registry.add(definition)

    removed = registry.remove(ref)

    assert removed is definition
    assert not registry.has("lookup")


def test_registry_rejects_foreign_refs():
    registry = ToolRegistry("warehouse_tools", [make_definition()])
    foreign = ToolRef(library_id="other_tools", tool_id="lookup")

    with pytest.raises(ValueError, match="belongs to `other_tools`"):
        registry.get(foreign)


def test_registry_replace_preserves_executor_ownership():
    definition = make_definition()
    registry = ToolRegistry("warehouse_tools", [definition])
    updated = msgspec.structs.replace(definition, description="Updated lookup.")

    previous = registry.replace(updated)

    assert previous is definition
    assert registry.get("lookup") is updated
    with pytest.raises(ValueError, match="cannot change its executor"):
        registry.replace(
            msgspec.structs.replace(updated, executor=RecordingExecutor(result="new"))
        )


def test_catalog_views_detach_mutable_entries_until_the_definition_changes():
    definition = make_definition()
    registry = ToolRegistry("warehouse_tools", [definition])
    first = registry.catalog_view("thread_a")
    second = registry.catalog_view("thread_b")
    assert first.entries[0] is not second.entries[0]
    first.entries[0].input_schema["properties"]["sku"]["type"] = "integer"
    first.entries[0].annotations["changed"] = True
    assert second.entries[0].input_schema == definition.input_schema
    assert definition.input_schema["properties"]["sku"]["type"] == "string"
    assert registry.catalog_view("thread_a").entries[0].input_schema == (
        definition.input_schema
    )

    updated = msgspec.structs.replace(
        definition,
        description="Updated lookup.",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
        },
    )
    registry.replace(updated)
    changed = registry.catalog_view("thread_a")
    assert changed.entries[0].description == "Updated lookup."
    assert changed.entries[0].input_schema == updated.input_schema

    registry.remove("lookup")
    registry.add(definition)
    restored = registry.catalog_view("thread_a")
    assert restored.entries[0].description == definition.description
    assert restored.entries[0].input_schema == definition.input_schema


def test_catalog_schema_projection_keeps_nested_isolation_and_opaque_values():
    shared = ["a"]
    marker = object()

    class Marker:
        pass

    opaque = Marker()
    definition = make_definition(
        "opaque",
        input_schema={
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "alias_a": shared,
                "alias_b": shared,
            },
            "x-tuple": (1, 2),
            "x-marker": marker,
            "x-opaque": opaque,
        },
    )
    view = ToolRegistry("warehouse_tools", [definition]).catalog_view("thread_a")
    schema = view.entries[0].input_schema
    assert schema["x-tuple"] == (1, 2)
    assert schema["x-marker"] is not marker and type(schema["x-marker"]) is object
    assert type(schema["x-opaque"]) is Marker
    assert schema["x-opaque"] is not opaque
    assert schema["properties"]["alias_a"] is schema["properties"]["alias_b"]
    assert schema["properties"]["alias_a"] is not shared
    projected = view.portable_schemas()
    projected[0]["function"]["parameters"]["properties"]["value"]["type"] = "integer"
    projected[0]["function"]["parameters"]["properties"]["alias_a"].append("changed")
    again = view.portable_schemas()[0]["function"]
    assert again["name"] == "opaque"
    assert again["description"] == "Look up an inventory item."
    assert again["parameters"]["properties"]["value"]["type"] == "string"
    assert again["parameters"]["properties"]["alias_a"] == ["a"]
    assert again["parameters"]["properties"]["alias_b"] == ["a"]
    assert again["parameters"]["x-tuple"] == (1, 2)
    assert type(again["parameters"]["x-opaque"]) is Marker


def test_registry_deepcopy_copies_definition_executor_reference():
    registry = ToolRegistry("warehouse_tools", [make_definition()])

    copied = deepcopy(registry)
    definition = copied.get("lookup")

    assert definition.executor is not registry.get("lookup").executor


def test_catalog_views_isolate_deferred_loading_by_thread():
    registry = ToolRegistry(
        "warehouse_tools",
        [
            make_definition(),
            make_definition(
                "reconcile_inventory",
                loading=LoadingSpec(deferred=True),
            ),
        ],
    )

    first = registry.catalog_view(
        "thread_a",
        loaded_tools=("reconcile_inventory",),
    )
    second = registry.catalog_view("thread_b")

    assert [entry.name for entry in first.visible_entries()] == [
        "lookup",
        "reconcile_inventory",
    ]
    assert [entry.name for entry in second.visible_entries()] == ["lookup"]
    assert first.entries[1].loaded
    assert not second.entries[1].loaded
    assert registry.get("reconcile_inventory").loading.deferred


def test_catalog_selection_can_expose_one_unloaded_deferred_tool():
    registry = ToolRegistry(
        "warehouse_tools",
        [make_definition("reconcile", loading=LoadingSpec(deferred=True))],
    )

    view = registry.catalog_view("thread_a", choice="reconcile")

    assert [entry.name for entry in view.visible_entries()] == ["reconcile"]
    assert view.choice.mode == "tool"


@pytest.mark.parametrize(
    ("choice", "expected_name"),
    [
        ({"type": "function", "function": {"name": "reconcile"}}, "reconcile"),
        ({"type": "function", "name": "reconcile"}, "reconcile"),
    ],
)
def test_catalog_choice_normalizes_provider_function_shapes(choice, expected_name):
    registry = ToolRegistry("warehouse_tools", [make_definition("reconcile")])

    view = registry.catalog_view("thread_a", choice=choice)

    assert view.choice.mode == "tool"
    assert view.choice.name == expected_name


def test_catalog_choice_rejects_provider_specific_non_function_shape():
    registry = ToolRegistry("warehouse_tools", [make_definition("reconcile")])

    with pytest.raises(ValueError, match="must select a function tool"):
        registry.catalog_view(
            "thread_a",
            choice={"type": "computer", "name": "reconcile"},
        )


def test_catalog_view_identifies_search_by_role_and_preserves_entry_metadata():
    search = make_definition(
        "discover",
        metadata={"catalog_role": "search"},
    )
    deferred = make_definition(
        "remote_lookup",
        loading=LoadingSpec(deferred=True),
        metadata={
            "strict": True,
            "execution_namespace": "remote",
        },
    )
    registry = ToolRegistry("warehouse_tools", [search, deferred])

    unloaded = registry.catalog_view("thread_a")
    loaded = registry.catalog_view(
        "thread_a",
        loaded_tools=("remote_lookup",),
    )
    selected = registry.catalog_view("thread_b", choice="remote_lookup")

    assert unloaded.search_entry.name == "discover"
    assert [entry.name for entry in unloaded.visible_entries()] == ["discover"]
    assert [entry.name for entry in loaded.visible_entries()] == ["remote_lookup"]
    assert [entry.name for entry in selected.visible_entries()] == ["remote_lookup"]
    assert unloaded.tool_entries()[0].strict is True
    assert unloaded.tool_entries()[0].namespace == "remote"


def test_legacy_catalog_adapter_preserves_canonical_view_semantics():
    registry = ToolRegistry(
        "warehouse_tools",
        [
            make_definition("discover", metadata={"catalog_role": "search"}),
            make_definition(
                "remote_lookup",
                loading=LoadingSpec(deferred=True),
                metadata={"strict": True, "execution_namespace": "remote"},
            ),
        ],
    )
    view = registry.catalog_view("thread_a", choice="remote_lookup")

    catalog = ToolCatalog.from_view(view)

    assert catalog.catalog_id == "warehouse_tools"
    assert catalog.choice == "remote_lookup"
    assert catalog.search_tool.name == "discover"
    assert catalog.tools[0].strict is True
    assert catalog.tools[0].namespace == "remote"
    assert catalog.tools[0].ref == registry.ref("remote_lookup")
    assert [tool.name for tool in catalog.portable_tools()] == ["remote_lookup"]


def test_catalog_view_can_project_public_subset_without_losing_registry_entries():
    registry = ToolRegistry(
        "warehouse_tools",
        [make_definition("bucket"), make_definition("captured")],
    )

    view = registry.catalog_view("thread_a", include_tools=("bucket",))

    assert [entry.name for entry in view.entries] == ["bucket"]
    assert registry.has("captured")


def test_catalog_view_filters_regular_tools_without_losing_search_role():
    registry = ToolRegistry(
        "warehouse_tools",
        [
            make_definition("discover", metadata={"catalog_role": "search"}),
            make_definition("lookup"),
            make_definition("reconcile", loading=LoadingSpec(deferred=True)),
        ],
    )

    view = registry.catalog_view("thread_a", choice="reconcile")
    filtered = view.with_tools(("lookup",))

    assert [entry.name for entry in filtered.entries] == ["discover", "lookup"]
    assert [entry.name for entry in filtered.visible_entries()] == ["lookup"]
    assert filtered.choice.mode == "auto"
    assert len(view.entries) == 3


def test_catalog_view_applies_choice_after_filtering():
    registry = ToolRegistry("warehouse_tools", [make_definition("lookup")])
    view = registry.catalog_view("thread_a")

    selected = view.with_choice({"type": "function", "function": {"name": "lookup"}})
    empty = view.with_tools(()).with_choice("lookup")

    assert selected.choice.mode == "tool"
    assert selected.choice.name == "lookup"
    assert empty.choice.mode == "none"


def test_catalog_view_projects_portable_schemas_and_annotations():
    definition = make_definition(
        "lookup",
        annotations={"sku": str},
        metadata={"strict": True},
    )
    view = ToolRegistry("warehouse_tools", [definition]).catalog_view("thread_a")

    assert view.portable_schemas() == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an inventory item.",
                "parameters": definition.input_schema,
                "strict": True,
            },
        }
    ]
    assert view.annotations == {"lookup": {"sku": str}}


def test_catalog_annotations_detach_each_projection_and_keep_type_identity():
    definition = make_definition(annotations={"sku": str, "return": "Item"})
    registry = ToolRegistry("warehouse_tools", [definition])
    view = registry.catalog_view("thread_a")
    projected = view.annotations["lookup"]
    assert projected["sku"] is str
    assert projected["return"] == "Item"
    projected.clear()
    assert view.entries[0].annotations == {"sku": str, "return": "Item"}
    view.entries[0].annotations.clear()
    assert definition.annotations == {"sku": str, "return": "Item"}


def test_catalog_annotations_keep_nested_aliases_and_custom_copy_hooks():
    class Annotation:
        def __deepcopy__(self, memo):
            return Annotation()

    shared = [Annotation()]
    definition = make_definition(annotations={"sku": shared, "return": shared})
    view = ToolRegistry("warehouse_tools", [definition]).catalog_view("thread_a")
    entry = view.entries[0].annotations
    projected = view.annotations["lookup"]
    for source, copied in [(definition.annotations, entry), (entry, projected)]:
        assert copied["sku"] is copied["return"]
        assert copied["sku"] is not source["sku"]
        assert copied["sku"][0] is not source["sku"][0]


def test_tool_spec_preserves_legacy_annotation_pair_conversion():
    from msgflux.tools import ToolSpec

    spec = ToolSpec.from_function_schema(
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        },
        annotations=[("sku", str)],
    )
    assert spec.annotations == {"sku": str}


def test_warm_catalog_refreshes_mutable_fields_and_validates_metadata():
    definition = make_definition(annotations={"sku": str}, metadata={"strict": True})
    registry = ToolRegistry("warehouse", [definition])
    first = registry.catalog_view("a").entries[0]
    definition.input_schema["required"].append("store")
    definition.annotations["store"] = int
    definition.metadata.update(strict=False, execution_namespace="inventory")
    second = registry.catalog_view("b").entries[0]
    assert second.namespace == "inventory"
    assert second.strict is False
    assert first.strict is True
    assert first.input_schema["required"] == ["sku"]
    assert first.annotations == {"sku": str}
    second.annotations.clear()
    second.input_schema.clear()
    third = registry.catalog_view("a").entries[0]
    assert third.input_schema["required"] == ["sku", "store"]
    assert third.annotations == {"sku": str, "store": int}
    definition.metadata["strict"] = 0
    with pytest.raises(TypeError, match="strict"):
        registry.catalog_view("b")


def test_catalog_templates_exclude_request_payloads_and_reset_on_clear_and_copy():
    registry = ToolRegistry("warehouse", [make_definition(annotations={"sku": str})])
    registry.catalog_view("a")
    template = registry._templates["lookup"]
    assert template.input_schema == template.annotations == {}
    assert "_templates" not in registry.__getstate__()
    restored = deepcopy(registry)
    assert restored._templates == {}
    assert restored.catalog_view("b").entries[0].annotations == {"sku": str}
    registry.clear()
    registry.add(make_definition(description="Replacement"))
    assert registry.catalog_view("b").entries[0].description == "Replacement"


def test_catalog_schema_copy_preserves_cycles_and_detaches_provider_parameters():
    definition = make_definition()
    nested = definition.input_schema["properties"]
    nested["recursive"] = nested
    registry = ToolRegistry("warehouse", [definition])
    for thread_id in ("cold", "warm"):
        view = registry.catalog_view(thread_id)
        properties = view.entries[0].input_schema["properties"]
        assert properties is not nested
        assert properties["recursive"] is properties
        params = view.portable_schemas()[0]["function"]["parameters"]
        projected = params["properties"]
        assert projected is not properties
        assert projected["recursive"] is projected
        projected["sku"]["type"] = "integer"
        assert properties["sku"]["type"] == nested["sku"]["type"] == "string"


@pytest.mark.parametrize("content", ["hello", ("structured",), object()])
@pytest.mark.parametrize("suffix", ["", "a", "ab"])
def test_tool_sizing_matches_detached_json_and_repr_fallback(
    monkeypatch, content, suffix
):
    import msgflux.models.types as model_types

    catalog = ToolRegistry(
        "warehouse",
        [
            make_definition(
                description='Café "東京"\n' + suffix, metadata={"strict": False}
            ),
            make_definition("hidden", loading=LoadingSpec(deferred=True)),
        ],
    ).catalog_view("thread")
    model = model_types.ChatCompletionModel()
    messages = [{"role": "user", "content": content}]
    expected = catalog.portable_schemas()
    with monkeypatch.context() as patch:
        patch.setattr(model_types, "_json_tree_size", None)
        fallback = model.count_context_tokens(messages, tool_catalog=catalog)
    assert model.count_context_tokens(messages, tool_catalog=catalog) == fallback
    assert catalog.portable_schemas() == expected


def test_native_tool_sizing_handles_message_fallback_without_schema_copies(monkeypatch):
    import msgflux.models.types as model_types

    if model_types._json_tree_size is None:
        pytest.skip("native JSON sizing is unavailable")
    catalog = ToolRegistry("warehouse", [make_definition()]).catalog_view("thread")
    messages = [{"role": "user", "content": ("structured",)}]
    encoded = msgspec.json.encode(
        {
            "system_prompt": None,
            "messages": messages,
            "tools": catalog.portable_schemas(),
        }
    )

    def unexpected_copy(self):
        pytest.fail("native sizing should not detach plain schemas")

    monkeypatch.setattr(type(catalog), "portable_schemas", unexpected_copy)
    estimate = model_types.ChatCompletionModel().count_context_tokens(
        messages, tool_catalog=catalog
    )
    assert estimate.input_tokens == (len(encoded) + 2) // 3
