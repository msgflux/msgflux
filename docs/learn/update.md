# Update

## ✦₊⁺ Overview

`Update` is a serializable delta describing changes to workflow state. Built-in
modules can return an `Update` when `response_mode` ends with a colon (`:`), so
a result can be applied to a state dictionary without requiring a `Message`.

Updates use **replace semantics**: setting a path replaces the value at that
path instead of deep-merging mappings. Sibling keys on the path are preserved.

???+ example

    ```python
    import msgflux as mf

    update = mf.Update().set("outputs.answer", "Paris")

    state = update.apply({"outputs": {"confidence": 0.9}})
    print(state)
    # {"outputs": {"confidence": 0.9, "answer": "Paris"}}
    ```

---

## 1. **Creating an Update**

### Set a value

`set(path, value)` returns a new `Update`; it does not mutate the original
update. Dot-separated paths target nested keys.

```python
import msgflux as mf

update = (
    mf.Update()
    .set("answer", "Paris")
    .set("outputs.confidence", 0.9)
)
```

If intermediate mappings are missing, `set()` creates them. If a value exists
at the path, it is replaced as a whole. Dictionaries are not merged.

### Delete a value

`delete(path)` returns a new `Update` that removes the value at `path`. Missing
paths are ignored.

```python
import msgflux as mf

state = {"outputs": {"temporary": True, "answer": "Paris"}}
result = mf.Update().delete("outputs.temporary").apply(state)
print(result)
# {"outputs": {"answer": "Paris"}}
```

### Inspecting an Update

- `bool(update)` is `False` when it has no operations.
- `len(update)` returns the number of set and delete operations.
- `update.sets` maps set paths to values.
- `update.deletes` is a tuple of delete paths.
- `update.apply(state)` returns a new dictionary with the update applied and
  leaves `state` unchanged.

---

## 2. **Serialization**

`Update` is a frozen `msgspec.Struct` and can be serialized with
`msgspec.msgpack` or `msgspec.json` as long as its values are supported by
msgspec.

```python
import msgspec
import msgflux as mf

update = mf.Update().set("outputs.answer", {"text": "Paris"})
data = msgspec.msgpack.encode(update)
restored = msgspec.msgpack.decode(data, type=mf.Update)

print(restored.apply({}))
# {"outputs": {"answer": {"text": "Paris"}}}
```

---

## 3. **Built-in modules**

When a built-in module is configured with `response_mode="<path>:"`, it returns
an `Update` instead of a raw response or mutating a `Message`:

```python
import msgflux as mf
import msgflux.nn as nn

class Answerer(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    response_mode = "outputs.answer:"

answerer = Answerer()
update = answerer("What is the capital of France?")

print(update.apply({}))
# {"outputs": {"answer": "Paris"}}
```

This mode works without a `Message` and preserves sibling keys already present
under the target path when the update is applied to state.

---

## 4. **Relationship with `Message`**

`Message` and `dotdict` remain available for in-place message-oriented
workflows. `Update` is the delta-oriented alternative for workflows that pass
plain state dictionaries between steps.
