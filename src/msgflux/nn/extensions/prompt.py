"""Built-in extensions for optional system-prompt capabilities."""

from __future__ import annotations

from inspect import cleandoc
from typing import Any, Callable, List, Mapping, Union

from msgspec.structs import replace

from msgflux.core.examples import Example, ExampleCollection
from msgflux.nn.extensions.base import AgentExtension
from msgflux.nn.hooks import Hook, ModelContext
from msgflux.utils.msgspec import msgspec_dumps
from msgflux.utils.time import utc_current_date

__all__ = [
    "CurrentDateExtension",
    "FewShotExamplesExtension",
    "ToolUsageGuidanceExtension",
]


def _append_section(ctx: ModelContext, section: str) -> ModelContext:
    prompt = f"{ctx.system_prompt}\n\n{section}" if ctx.system_prompt else section
    return replace(ctx, system_prompt=prompt)


class FewShotExamplesExtension(AgentExtension):
    """Add stable few-shot examples to the model-facing system prompt."""

    def __init__(
        self,
        examples: Union[str, List[Union[Example, Mapping[str, Any]]]],
    ) -> None:
        super().__init__("few_shot_examples")
        if isinstance(examples, str):
            rendered = cleandoc(examples)
        elif isinstance(examples, list):
            rendered = ExampleCollection(examples).get_formatted(
                msgspec_dumps,
                msgspec_dumps,
            )
        else:
            raise TypeError(
                "`examples` must be a string or list of Example mappings, "
                f"given `{type(examples)}`"
            )
        if not rendered:
            raise ValueError("`examples` must not be empty")
        self.rendered_examples = rendered

    def hooks(self):
        return (Hook(event="transform_system_prompt", handler=self._add_examples),)

    def _add_examples(self, ctx: ModelContext) -> ModelContext:
        section = f"<examples>\n{self.rendered_examples}\n</examples>"
        return _append_section(ctx, section)


class CurrentDateExtension(AgentExtension):
    """Add the current UTC date to the rendered system prompt."""

    def __init__(self, date_factory: Callable[[], str] = utc_current_date) -> None:
        super().__init__("current_date")
        self.date_factory = date_factory

    def hooks(self):
        return (Hook(event="transform_system_prompt", handler=self._add_date),)

    def _add_date(self, ctx: ModelContext) -> ModelContext:
        return _append_section(ctx, f"The current date is: {self.date_factory()}")


class ToolUsageGuidanceExtension(AgentExtension):
    """Render guidance owned by tools in the active request catalog."""

    def __init__(self) -> None:
        super().__init__("tool_usage_guidance")

    def hooks(self):
        return (Hook(event="transform_system_prompt", handler=self._add_guidance),)

    def _add_guidance(self, ctx: ModelContext) -> ModelContext:
        capabilities = getattr(self.agent.model, "api_mode_capabilities", None)
        stable = (
            getattr(capabilities, "requires_stable_system_prompt", False) is True
            and ctx.tool_catalog is not None
        )
        hosted = False
        if stable:
            supports_hosted = getattr(
                self.agent.model, "supports_native_tool_search", None
            )
            hosted = callable(supports_hosted) and supports_hosted() is True
        if stable and hosted:
            search = ctx.tool_catalog.search_entry
            guidance = [
                {"name": entry.name, "guidance": entry.usage_guidance}
                for entry in ctx.tool_catalog.entries
                if entry.usage_guidance and entry is not search
            ]
        else:
            guidance = self.agent.tool_library.get_tool_usage_guidance(ctx.tool_names)
        if not guidance:
            return ctx
        lines = ["<tool_usage_guidance>"]
        for tool in guidance:
            lines.extend(
                [
                    f'<tool name="{tool["name"]}">',
                    tool["guidance"],
                    "</tool>",
                ]
            )
        lines.append("</tool_usage_guidance>")
        return _append_section(ctx, "\n".join(lines))
