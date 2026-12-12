"""Durable conversation context scope transitions."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import msgspec

from msgflux.data.stores._json import encode_canonical_json, is_plain_json

if TYPE_CHECKING:
    from msgflux.chat_messages import ChatMessages
from msgflux.runtime.agent_run import AgentRun, get_agent_run

_SCOPE_KEY = "context_scopes"
_RUNTIME_KEY = "runtime"
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ContextScopeCommand:
    """Typed command emitted by a scope tool and applied at a settled boundary."""

    action: str
    name: str | None = None
    summary: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": "context_scope_transition",
            "action": self.action,
            "name": self.name,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class ScopeTransition:
    action: str
    scope: str
    branch_id: str
    changed: bool
    revision: int
    summary: str | None = None


# Page boundaries participate in the v1 digest. Changing this constant
# requires a new format while keeping existing return points readable.
_ANCHOR_PAGE_ITEMS = 64


def _anchor_pages(items, count):
    for index in range(0, count, _ANCHOR_PAGE_ITEMS):
        page = items[index : min(index + _ANCHOR_PAGE_ITEMS, count)]
        if not is_plain_json(page):
            raise ValueError("Context contains non-JSON items")
        yield encode_canonical_json(page).decode()


def _anchor_digest(pages):
    digest = hashlib.sha256()
    for page in pages:
        data = page.encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _suspended_parents(metadata):
    if type(metadata) is not dict:
        return
    runtime = metadata.get(_RUNTIME_KEY)
    if type(runtime) is not dict:
        return
    scopes = runtime.get(_SCOPE_KEY)
    if type(scopes) is not dict or scopes.get("active") in (None, "root"):
        return
    branches = scopes.get("branches")
    if type(branches) is dict:
        for name, branch in branches.items():
            if (
                name != scopes["active"]
                and type(branch) is dict
                and not branch.get("closed")
            ):
                yield branch


def _pack_parent(items, branch):
    """Only reference a prefix proven equal to the frozen parent timeline."""
    if "items_pages" not in branch:
        return
    pages = branch["items_pages"]
    count = branch["items_count"]
    if type(count) is not int or count < 0:
        raise ValueError("Context parent length is corrupted")
    if type(items) is not list or len(items) < count:
        return
    try:
        if not all(
            a == b for a, b in zip(pages, _anchor_pages(items, count), strict=True)
        ):
            return
    except (ValueError, OverflowError, msgspec.EncodeError):
        return
    branch["prefix_sha256_v1"] = _anchor_digest(pages)
    del branch["items_pages"]


def _unpack_parent(items, branch):
    """Restore a private return point before an Agent or hook can edit items."""
    if "prefix_sha256_v1" not in branch:
        return
    count = branch.get("items_count")
    if (
        type(items) is not list
        or type(count) is not int
        or count < 0
        or count > len(items)
    ):
        raise ValueError("Context parent prefix is truncated")
    pages = list(_anchor_pages(items, count))
    if _anchor_digest(pages) != branch["prefix_sha256_v1"]:
        raise ValueError("Context parent prefix is corrupted")
    branch["items_pages"] = pages
    del branch["prefix_sha256_v1"]


def pack_context_anchors(items, metadata):
    for branch in _suspended_parents(metadata):
        _pack_parent(items, branch)


def unpack_context_anchors(items, metadata):
    for branch in _suspended_parents(metadata):
        _unpack_parent(items, branch)


class ContextScopeConflictError(RuntimeError):
    """Raised when a scope transition uses stale durable context metadata."""


class ContextScopeController:
    """Manage nested branch views inside one Agent run.

    A transition is deliberately local to a ``ChatMessages`` object. It does
    not allocate a new execution scope, thread, run, or budget. The caller is
    responsible for invoking it only after all tool calls and outputs in a
    batch have settled.
    """

    def __init__(self, *, run: AgentRun | None = None) -> None:
        self.run = run or get_agent_run()

    @staticmethod
    def _metadata(messages: ChatMessages) -> dict[str, Any]:
        from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

        if not isinstance(messages, ChatMessages):
            raise TypeError("Context scopes require a ChatMessages history")
        runtime = messages.metadata.setdefault(_RUNTIME_KEY, {})
        if not isinstance(runtime, dict):
            raise ValueError("ChatMessages runtime metadata is corrupted")
        scopes = runtime.setdefault(_SCOPE_KEY, {})
        if not isinstance(scopes, dict):
            raise ValueError("ChatMessages context scope metadata is corrupted")
        scopes.setdefault("revision", 0)
        scopes.setdefault("active", "root")
        scopes.setdefault("stack", [])
        scopes.setdefault("branches", {"root": {"parent": None, "name": "root"}})
        return scopes

    @classmethod
    def restore(
        cls, messages: ChatMessages, *, run: AgentRun | None = None
    ) -> ContextScopeController:
        controller = cls(run=run)
        scopes = cls._metadata(messages)
        active = scopes["active"]
        branch = scopes["branches"].get(active)
        if not isinstance(branch, Mapping) or branch.get("closed"):
            raise ValueError(f"Context branch `{active}` is corrupted")
        for frame in scopes["stack"]:
            parent = scopes["branches"].get(frame["parent"])
            if not isinstance(parent, dict) or not cls._has_anchor(parent):
                raise ValueError("Context parent history is missing")
        if controller.run is not None:
            controller.run.branch_id = active
        return controller

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError("Scope names must match [A-Za-z][A-Za-z0-9_-]{0,63}")
        return name

    @classmethod
    def _check_revision(
        cls, scopes: Mapping[str, Any], expected_revision: int | None
    ) -> None:
        if (
            expected_revision is not None
            and scopes.get("revision", 0) != expected_revision
        ):
            raise ContextScopeConflictError(
                f"Context scope revision conflict: expected {expected_revision}, "
                f"found {scopes.get('revision', 0)}."
            )

    @staticmethod
    def _has_anchor(branch):
        return isinstance(branch.get("items"), list) or isinstance(
            branch.get("items_pages"), list
        )

    @staticmethod
    def _capture_anchor(branch, items):
        try:
            pages = list(_anchor_pages(items, len(items)))
        except (ValueError, OverflowError, msgspec.EncodeError):
            branch.pop("items_pages", None)
            branch.pop("items_count", None)
            branch["items"] = deepcopy(items)
        else:
            branch.pop("items", None)
            branch.update(items_pages=pages, items_count=len(items))

    @staticmethod
    def _anchor_items(branch):
        if "items_pages" not in branch:
            return deepcopy(branch["items"])
        items = []
        for page in branch["items_pages"]:
            decoded = msgspec.json.decode(page)
            if type(decoded) is not list:
                raise ValueError("The context anchor is corrupted")
            items.extend(decoded)
        if len(items) != branch.get("items_count"):
            raise ValueError("The context anchor is truncated")
        return items

    def open(
        self,
        messages: ChatMessages,
        name: str,
        *,
        summary: str | None = None,
        expected_revision: int | None = None,
    ) -> ScopeTransition:
        name = self._validate_name(name)
        scopes = self._metadata(messages)
        self._check_revision(scopes, expected_revision)
        active = scopes["active"]
        if active != "root" and scopes["stack"] and scopes["stack"][-1]["name"] == name:
            return ScopeTransition(
                "open", name, active, False, scopes["revision"], summary
            )
        branch_id = f"{active}/{name}" if active != "root" else name
        if branch_id in scopes["branches"]:
            raise ContextScopeConflictError(
                f"Context branch `{branch_id}` already exists"
            )
        if summary:
            messages.add_assistant_response(content=summary)
        self._capture_anchor(scopes["branches"][active], messages._items)
        scopes["stack"].append({"name": name, "branch_id": branch_id, "parent": active})
        scopes["branches"][branch_id] = {
            "parent": active,
            "name": name,
            "origin_item_id": messages[-1].get("item_id") if messages else None,
        }
        scopes["active"] = branch_id
        scopes["revision"] += 1
        if self.run is not None:
            self.run.branch_id = branch_id
        return ScopeTransition(
            "open", name, branch_id, True, scopes["revision"], summary
        )

    @staticmethod
    def _return_events(messages, restored):
        if not all(isinstance(item, dict) for item in restored):
            raise ValueError("Context parent history is corrupted")
        # A resumed or forked run may have started while the parent was
        # suspended. Keep its lifecycle and input, even across nested returns.
        parent_ids = {item.get("item_id") for item in restored}
        events = []
        new_input = False
        for item in messages:
            if item.get("item_id") in parent_ids:
                continue
            if item.get("type") == "turn":
                events.append(item)
                new_input = item.get("event") in {"start", "resume"}
            elif new_input and item.get("role") == "user":
                events.append(item)
            else:
                new_input = False
        return events

    @classmethod
    def _return_items(cls, messages, parent_branch, exchange, close_summary):
        from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

        restored = cls._anchor_items(parent_branch)
        events = cls._return_events(messages, restored)
        target = ChatMessages(
            thread_id=messages.thread_id, namespace=messages.namespace
        )
        target._items = restored
        target.extend([*events, *exchange])
        if not exchange or exchange[-1].get("type") != "function_call_output":
            target.add_assistant_response(content=close_summary)
        return target._items

    def close(
        self,
        messages: ChatMessages,
        name: str | None = None,
        *,
        summary: str | None = None,
        expected_revision: int | None = None,
    ) -> ScopeTransition:
        return self._close(messages, name, summary, expected_revision, ())

    def _close(self, messages, name, summary, expected_revision, exchange):
        """Restore the parent and carry only the settled closing exchange."""
        scopes = self._metadata(messages)
        self._check_revision(scopes, expected_revision)
        active = scopes["active"]
        if name is not None and any(
            branch.get("name") == name
            and branch.get("parent") == active
            and branch.get("closed") is True
            for branch in scopes["branches"].values()
        ):
            return ScopeTransition(
                "close", name, active, False, scopes["revision"], summary
            )
        if active == "root":
            if name in (None, "root"):
                return ScopeTransition(
                    "close", name or "root", "root", False, scopes["revision"], summary
                )
            raise ContextScopeConflictError(f"Context scope `{name}` is not active")
        frame = scopes["stack"][-1]
        if name is not None and name != frame["name"]:
            raise ContextScopeConflictError(
                f"Cannot close scope `{name}` while `{frame['name']}` is active"
            )
        parent = frame["parent"]
        branches = scopes["branches"]
        parent_branch = branches.get(parent)
        if not isinstance(parent_branch, dict) or not self._has_anchor(parent_branch):
            raise ValueError(f"Parent context branch `{parent}` is missing")
        close_summary = summary or f"Context scope `{frame['name']}` completed."
        items = self._return_items(messages, parent_branch, exchange, close_summary)

        # Publish only after the complete return path is ready. A marker is
        # enough for retries. Descendants belong exclusively to the child.
        scopes["stack"].pop()
        scopes["active"] = parent
        parent_branch.pop("items", None)
        parent_branch.pop("items_pages", None)
        parent_branch.pop("items_count", None)
        branches[active] = {"parent": parent, "name": frame["name"], "closed": True}
        for key in list(branches):
            if key.startswith(active + "/"):
                del branches[key]
        scopes["revision"] += 1
        messages._items = items
        if self.run is not None:
            self.run.branch_id = parent
        return ScopeTransition(
            "close", frame["name"], parent, True, scopes["revision"], close_summary
        )

    def apply_command(
        self,
        messages: ChatMessages,
        command: ContextScopeCommand | Mapping[str, Any],
        *,
        expected_revision: int | None = None,
    ) -> ScopeTransition:
        if isinstance(command, Mapping):
            if command.get("type") != "context_scope_transition":
                raise ValueError("Unknown context scope command type")
            command = ContextScopeCommand(
                action=command.get("action"),
                name=command.get("name"),
                summary=command.get("summary"),
            )
        if not isinstance(command, ContextScopeCommand):
            raise TypeError("Expected ContextScopeCommand")
        if command.action == "open":
            if command.name is None:
                raise ValueError("Opening a context scope requires a name")
            return self.open(
                messages,
                command.name,
                summary=command.summary,
                expected_revision=expected_revision,
            )
        if command.action == "close":
            return self.close(
                messages,
                command.name,
                summary=command.summary,
                expected_revision=expected_revision,
            )
        raise ValueError(f"Unknown context scope action `{command.action}`")

    @classmethod
    def active_scope(cls, messages: ChatMessages) -> str:
        return cls._metadata(messages)["active"]

    @classmethod
    def durable_state(cls, messages: ChatMessages) -> Mapping[str, Any]:
        state = deepcopy(cls._metadata(messages))
        for branch in state["branches"].values():
            if "items_pages" in branch:
                branch["items"] = cls._anchor_items(branch)
                del branch["items_pages"], branch["items_count"]
        state["branches"][state["active"]]["items"] = deepcopy(messages._items)
        return state


__all__ = [
    "ContextScopeCommand",
    "ContextScopeConflictError",
    "ContextScopeController",
    "ScopeTransition",
]
