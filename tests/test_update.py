import msgspec
import pytest

import msgflux as mf
from msgflux.core.update import Update, validate_path


class TestUpdateConstruction:
    def test_empty_update(self):
        update = Update()
        assert not update
        assert len(update) == 0
        assert update.apply({"a": 1}) == {"a": 1}

    def test_set_returns_new_update(self):
        base = Update()
        updated = base.set("result", "ok")
        assert base == Update()
        assert not base
        assert updated.sets == {"result": "ok"}
        assert not updated.deletes

    def test_set_replaces_existing_path(self):
        update = Update().set("result", "first").set("result", "second")
        assert update.sets == {"result": "second"}
        assert update.apply({}) == {"result": "second"}

    def test_delete_removes_pending_set_and_deduplicates(self):
        update = Update().set("a", 1).delete("a").delete("a")
        assert update.sets == {}
        assert update.deletes == ("a",)

    def test_set_removes_pending_delete(self):
        update = Update().delete("a").set("a", 2)
        assert update.sets == {"a": 2}
        assert update.deletes == ()

    def test_validate_path(self):
        assert validate_path("a.b.0") == ("a", "b", "0")
        for value in ["", ".a", "a.", "a..b"]:
            with pytest.raises(ValueError):
                validate_path(value)
        with pytest.raises(TypeError):
            validate_path(1)

    def test_invalid_path_rejected_by_methods(self):
        with pytest.raises(ValueError):
            Update().set("a..b", 1)
        with pytest.raises(ValueError):
            Update().delete("")
        with pytest.raises(ValueError):
            Update(sets={"": 1})


class TestUpdateApply:
    def test_apply_top_level_replace(self):
        state = {"old": 1, "result": "old"}
        result = Update().set("result", "new").apply(state)
        assert result == {"old": 1, "result": "new"}
        assert state == {"old": 1, "result": "old"}

    def test_apply_nested_path_preserves_siblings(self):
        state = {"outputs": {"other": 1, "result": "old"}}
        result = Update().set("outputs.result", "new").apply(state)
        assert result == {"outputs": {"other": 1, "result": "new"}}
        assert state == {"outputs": {"other": 1, "result": "old"}}

    def test_apply_creates_missing_parents(self):
        result = Update().set("a.b.c", 3).apply({})
        assert result == {"a": {"b": {"c": 3}}}

    def test_apply_replaces_non_mapping_parent_with_mapping(self):
        result = Update().set("a.b", 2).apply({"a": 1})
        assert result == {"a": {"b": 2}}

    def test_apply_replaces_nested_value_without_merge(self):
        state = {"data": {"old": 1}}
        result = Update().set("data", {"new": 2}).apply(state)
        assert result == {"data": {"new": 2}}

    def test_apply_list_index_path(self):
        state = {"items": [{"name": "a"}, {"name": "b"}]}
        result = Update().set("items.1.name", "c").apply(state)
        assert result == {"items": [{"name": "a"}, {"name": "c"}]}
        assert state["items"][1]["name"] == "b"

    def test_apply_list_index_out_of_range(self):
        with pytest.raises(IndexError):
            Update().set("items.2.name", "x").apply({"items": []})

    def test_apply_delete_top_level(self):
        state = {"a": 1, "b": 2}
        result = Update().delete("a").apply(state)
        assert result == {"b": 2}
        assert state == {"a": 1, "b": 2}

    def test_apply_delete_nested_preserves_siblings(self):
        state = {"outputs": {"a": 1, "b": 2}}
        result = Update().delete("outputs.a").apply(state)
        assert result == {"outputs": {"b": 2}}
        assert state == {"outputs": {"a": 1, "b": 2}}

    def test_apply_delete_missing_path_is_noop(self):
        state = {"outputs": {"a": 1}}
        result = Update().delete("outputs.missing").delete("missing").apply(state)
        assert result == state

    def test_apply_delete_list_item(self):
        state = {"items": ["a", "b"]}
        result = Update().delete("items.0").apply(state)
        assert result == {"items": ["b"]}
        assert state == {"items": ["a", "b"]}

    def test_apply_rejects_non_mapping_state(self):
        with pytest.raises(TypeError):
            Update().set("a", 1).apply([("a", 1)])

    def test_apply_accepts_mapping_subclass(self):
        msg = mf.Message(content="hi")
        result = Update().set("outputs.answer", "ok").apply(msg)
        assert result["content"] == "hi"
        assert result["outputs"]["answer"] == "ok"
        assert msg.get("outputs.answer") is None


class TestUpdateSerialization:
    def test_msgpack_roundtrip(self):
        update = Update().set("outputs.result", {"score": 0.9})
        encoded = msgspec.msgpack.encode(update)
        decoded = msgspec.msgpack.decode(encoded, type=Update)
        assert decoded == update
        assert decoded.apply({}) == {"outputs": {"result": {"score": 0.9}}}

    def test_json_roundtrip(self):
        update = Update().set("answer", "ok").delete("old")
        encoded = msgspec.json.encode(update)
        decoded = msgspec.json.decode(encoded, type=Update)
        assert decoded == update

    def test_public_export(self):
        assert mf.Update is Update
        assert "Update" in mf.__all__
