"""Typed payloads for stable lifecycle hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping

import msgspec

from msgflux.runtime.context import ExecutionScope

if TYPE_CHECKING:
    from msgflux.runtime.agent_inbox import AgentNotification
    from msgflux.tools.catalog import ToolCatalogView
    from msgflux.tools.runtime import ToolIntent, ToolOutcome

__all__ = [
    "AgentContext",
    "ConversationContext",
    "NotificationContext",
    "BeforeRun",
    "BeforeTool",
    "BeforeToolDispatch",
    "AfterTool",
    "BeforeResume",
    "BeforeCompaction",
    "OutputContext",
    "ModelContext",
    "ModelRequestContext",
    "ModelResponseContext",
    "RunEndContext",
    "ToolCatalogContext",
    "ToolFeedbackContext",
    "ContinuationContext",
]


class BeforeRun(msgspec.Struct, frozen=True):
    """Input accepted by a fresh Agent run."""

    message: Any
    kwargs: Mapping[str, Any] = msgspec.field(default_factory=dict)


class BeforeResume(msgspec.Struct, frozen=True):
    """Durable state that may be transformed before execution resumes.

    Hooks may replace messages, model preference, or non-identity scope fields.
    The restored thread, namespace, and run identity cannot be changed.
    """

    scope: ExecutionScope
    messages: Any
    model_preference: str | None = None


class AgentContext(msgspec.Struct, frozen=True, kw_only=True):
    """Runtime context shared by Agent lifecycle payloads."""

    scope: ExecutionScope
    vars: Mapping[str, Any] = msgspec.field(default_factory=dict)


class BeforeCompaction(AgentContext, frozen=True, kw_only=True):
    """Automatic compaction decision before a Model creates a context view."""

    messages: Any
    estimated_input_tokens: int
    estimate_source: Literal["provider", "heuristic"]
    context_capacity: int | None
    compacted_through_item_id: str
    reason: Literal["threshold", "manual", "overflow"] = "threshold"
    action: Literal["compact", "skip"] = "skip"
    trigger_tokens: int | None = None


class ConversationContext(AgentContext, frozen=True, kw_only=True):
    """Conversation prepared for one model request."""

    messages: Any
    model_preference: str | None = None


class NotificationContext(AgentContext, frozen=True, kw_only=True):
    """Pending non-control notifications before they enter model context."""

    notifications: tuple[AgentNotification, ...] = ()
    messages: Any = None


class ToolCatalogContext(AgentContext, frozen=True, kw_only=True):
    """Logical tool catalog prepared for one model request."""

    catalog: ToolCatalogView
    messages: Any = None
    model_preference: str | None = None


class ModelContext(AgentContext, frozen=True, kw_only=True):
    """Model-facing prompt and read-only catalog exposed to prompt extensions.

    ``transform_system_prompt`` consumes only ``system_prompt``. The catalog provides
    request context to prompt extensions and is not a catalog transformation
    boundary.
    """

    system_prompt: str
    tool_catalog: ToolCatalogView | None = None

    @property
    def tool_names(self) -> frozenset[str]:
        if self.tool_catalog is None:
            return frozenset()
        return frozenset(entry.name for entry in self.tool_catalog.visible_entries())


class ModelRequestContext(AgentContext, frozen=True, kw_only=True):
    """Provider-neutral parameters immediately before an LM call."""

    messages: Any
    system_prompt: str | None = None
    tool_catalog: ToolCatalogView | None = None
    prefilling: str | None = None
    stream: bool = False
    generation_schema: Any = None
    model_preference: str | None = None
    extra: Mapping[str, Any] = msgspec.field(default_factory=dict)

    @classmethod
    def from_parameters(
        cls,
        parameters: Mapping[str, Any],
        *,
        scope: ExecutionScope,
        runtime_vars: Mapping[str, Any],
    ) -> ModelRequestContext:
        """Build the stable hook payload from Agent model parameters."""
        known = {
            "messages",
            "system_prompt",
            "tool_catalog",
            "prefilling",
            "stream",
            "generation_schema",
            "model_preference",
        }
        return cls(
            scope=scope,
            vars=runtime_vars,
            messages=parameters.get("messages"),
            system_prompt=parameters.get("system_prompt"),
            tool_catalog=parameters.get("tool_catalog"),
            prefilling=parameters.get("prefilling"),
            stream=bool(parameters.get("stream", False)),
            generation_schema=parameters.get("generation_schema"),
            model_preference=parameters.get("model_preference"),
            extra={key: value for key, value in parameters.items() if key not in known},
        )

    def to_parameters(self) -> dict[str, Any]:
        """Return the model call parameters represented by this context."""
        parameters = {
            **self.extra,
            "messages": self.messages,
            "system_prompt": self.system_prompt,
            "prefilling": self.prefilling,
            "stream": self.stream,
            "tool_catalog": self.tool_catalog,
            "generation_schema": self.generation_schema,
        }
        if self.model_preference is not None:
            parameters["model_preference"] = self.model_preference
        return parameters


class ModelResponseContext(AgentContext, frozen=True, kw_only=True):
    """Settled non-streaming LM response before canonical history is updated."""

    response: Any
    request: ModelRequestContext


class OutputContext(AgentContext, frozen=True, kw_only=True):
    """Settled Agent output before presentation to the caller."""

    output: Any


class ToolFeedbackContext(AgentContext, frozen=True, kw_only=True):
    """Tool outcomes awaiting an Agent-level continuation decision."""

    intents: tuple[ToolIntent, ...]
    outcomes: tuple[ToolOutcome, ...]
    messages: Any
    reasoning: str | None = None
    action: Literal["continue", "return"] = "continue"
    output: Any = None


class ContinuationContext(AgentContext, frozen=True, kw_only=True):
    """A safe boundary where execution policies may stop the Agent loop."""

    phase: Literal["before_request", "after_tools"]
    messages: Any
    intents: tuple[ToolIntent, ...] = ()
    outcomes: tuple[ToolOutcome, ...] = ()
    action: Literal["continue", "return"] = "continue"
    output: Any = None
    stop_reason: str | None = None


class RunEndContext(AgentContext, frozen=True, kw_only=True):
    """Terminal Agent outcome around the durable run boundary."""

    outcome: Literal["completed", "failed", "interrupted", "paused"]
    messages: Any
    output: Any = None
    error: BaseException | None = None


class BeforeTool(msgspec.Struct, frozen=True):
    """A resolved and validated tool call awaiting execution."""

    tool_call_id: str
    tool_name: str
    arguments: Mapping[str, Any] = msgspec.field(default_factory=dict)
    block: str | None = None


class BeforeToolDispatch(msgspec.Struct, frozen=True):
    """A validated tool call immediately before dispatch."""

    tool_call_id: str
    tool_name: str
    arguments: Mapping[str, Any] = msgspec.field(default_factory=dict)
    config: Mapping[str, Any] = msgspec.field(default_factory=dict)
    dispatch_mode: Literal["foreground", "background", "detached"] = "foreground"
    block: str | None = None


class AfterTool(msgspec.Struct, frozen=True):
    """A tool outcome before it becomes an Agent tool result."""

    tool_call_id: str
    tool_name: str
    arguments: Mapping[str, Any] = msgspec.field(default_factory=dict)
    result: Any = None
    error: BaseException | str | None = None
