"""Compile the Inline DSL AST into sync and async Python callables."""

from __future__ import annotations

import hashlib
from typing import Any, Callable

import msgspec

from msgflux.dsl.inline.parser import (
    ConditionalStep,
    GotoStep,
    ModuleStep,
    NodeGraph,
    ParallelStep,
    Step,
    WhileStep,
    compare_state_value,
    get_state_value,
)

__all__ = ["CompiledProgram", "compile_pipeline"]


class CompiledProgram(msgspec.Struct, frozen=True):
    sync_fn: Callable[[dict[str, Any], Callable[..., Any]], dict[str, Any]]
    async_fn: Callable[[dict[str, Any], Callable[..., Any]], Any]
    sites: tuple[tuple[str, ...], ...]
    source: str
    definition_hash: str


class _InlineGoto(BaseException):
    __slots__ = ("state", "target")

    def __init__(self, state: dict[str, Any], target: str):
        self.state = state
        self.target = target


class _Compiler:
    def __init__(self, max_iterations: int):
        self.max_iterations = max_iterations
        self.sites: list[tuple[str, ...]] = []
        self._loop_index = 0

    def emit_steps(
        self,
        steps: tuple[Step, ...],
        *,
        depth: int,
        sync_lines: list[str],
        async_lines: list[str],
    ) -> None:
        pad = "    " * depth
        for step in steps:
            self._emit_step(
                step,
                pad=pad,
                depth=depth,
                sync_lines=sync_lines,
                async_lines=async_lines,
            )

    def _emit_step(
        self,
        step: Step,
        *,
        pad: str,
        depth: int,
        sync_lines: list[str],
        async_lines: list[str],
    ) -> None:
        if isinstance(step, ModuleStep):
            site_id = self._add_site((step.name,))
            sync_lines.append(
                f"{pad}state = dispatch({site_id}, {(step.name,)!r}, state)"
            )
            async_lines.append(
                f"{pad}state = await dispatch({site_id}, {(step.name,)!r}, state)"
            )
            return

        if isinstance(step, ParallelStep):
            site_id = self._add_site(step.modules)
            sync_lines.append(
                f"{pad}state = dispatch({site_id}, {step.modules!r}, state)"
            )
            async_lines.append(
                f"{pad}state = await dispatch({site_id}, {step.modules!r}, state)"
            )
            return

        if isinstance(step, GotoStep):
            line = f"{pad}raise _InlineGoto(state, {step.target!r})"
            sync_lines.append(line)
            async_lines.append(line)
            return

        if isinstance(step, ConditionalStep):
            first = True
            for condition, branch in step.branches:
                keyword = "if" if first else "elif"
                first = False
                line = f"{pad}{keyword} {condition.compile()}:"
                sync_lines.append(line)
                async_lines.append(line)
                self._emit_branch(
                    branch,
                    depth=depth + 1,
                    sync_lines=sync_lines,
                    async_lines=async_lines,
                )
            if step.default:
                if first:
                    self._emit_branch(
                        step.default,
                        depth=depth,
                        sync_lines=sync_lines,
                        async_lines=async_lines,
                    )
                else:
                    sync_lines.append(f"{pad}else:")
                    async_lines.append(f"{pad}else:")
                    self._emit_branch(
                        step.default,
                        depth=depth + 1,
                        sync_lines=sync_lines,
                        async_lines=async_lines,
                    )
            return

        if isinstance(step, WhileStep):
            loop = self._loop_index
            self._loop_index += 1
            message = (
                f"While loop exceeded maximum iterations ({self.max_iterations}). "
                f"Possible infinite loop detected. Condition: {step.condition.source}"
            )
            header = (
                f"{pad}_inline_loop_{loop} = 0\n"
                f"{pad}while {step.condition.compile()}:\n"
                f"{pad}    if _inline_loop_{loop} >= {self.max_iterations}:\n"
                f"{pad}        raise RuntimeError({message!r})"
            )
            sync_lines.extend(header.splitlines())
            async_lines.extend(header.splitlines())
            self._emit_branch(
                step.body,
                depth=depth + 1,
                sync_lines=sync_lines,
                async_lines=async_lines,
            )
            sync_lines.append(f"{pad}    _inline_loop_{loop} += 1")
            async_lines.append(f"{pad}    _inline_loop_{loop} += 1")
            return

        raise ValueError(f"Unknown step type: {type(step).__name__}")

    def _emit_branch(
        self,
        steps: tuple[Step, ...],
        *,
        depth: int,
        sync_lines: list[str],
        async_lines: list[str],
    ) -> None:
        if not steps:
            pad = "    " * depth
            sync_lines.append(f"{pad}pass")
            async_lines.append(f"{pad}pass")
            return
        self.emit_steps(
            steps,
            depth=depth,
            sync_lines=sync_lines,
            async_lines=async_lines,
        )

    def _add_site(self, names: tuple[str, ...]) -> int:
        site_id = len(self.sites)
        self.sites.append(names)
        return site_id


def _compile_single(steps: tuple[Step, ...], compiler: _Compiler) -> tuple[str, str]:
    sync_lines = ["def _inline_run(state, dispatch):"]
    async_lines = ["async def _inline_run(state, dispatch):"]
    compiler.emit_steps(
        steps,
        depth=1,
        sync_lines=sync_lines,
        async_lines=async_lines,
    )
    sync_lines.append("    return state")
    async_lines.append("    return state")
    return "\n".join(sync_lines) + "\n", "\n".join(async_lines) + "\n"


def _compile_graph(
    graph: NodeGraph,
    compiler: _Compiler,
    *,
    max_transitions: int,
) -> tuple[str, str]:
    sync_functions: list[str] = []
    async_functions: list[str] = []
    for index, (_label, steps) in enumerate(graph.nodes):
        sync_lines = [f"def _inline_node_{index}(state, dispatch):"]
        async_lines = [f"async def _inline_node_{index}(state, dispatch):"]
        compiler.emit_steps(
            steps,
            depth=1,
            sync_lines=sync_lines,
            async_lines=async_lines,
        )
        sync_lines.append("    return state")
        async_lines.append("    return state")
        sync_functions.extend(sync_lines)
        async_functions.extend(async_lines)

    first_label = graph.nodes[0][0]
    message = (
        f"Inline transition limit exceeded ({max_transitions}). "
        "Possible node cycle detected."
    )

    def driver_lines(*, async_mode: bool) -> list[str]:
        lines = [
            f"{'async ' if async_mode else ''}def _inline_run(state, dispatch):",
            f"    _inline_node = {first_label!r}",
            "    _inline_transitions = 0",
            "    while _inline_node is not None:",
            "        _inline_transitions += 1",
            f"        if _inline_transitions > {max_transitions}:",
            f"            raise RuntimeError({message!r})",
            "        try:",
        ]
        for index, (label, _steps) in enumerate(graph.nodes):
            keyword = "if" if index == 0 else "elif"
            lines.append(f"            {keyword} _inline_node == {label!r}:")
            call = "_inline_node_" + str(index) + "(state, dispatch)"
            prefix = "state = await " if async_mode else "state = "
            lines.append(f"                {prefix}{call}")
            lines.append("                _inline_node = None")
        lines.extend(
            [
                "            else:",
                "                raise RuntimeError("
                "f'Unknown Inline node: {_inline_node!r}')",
                "        except _InlineGoto as _inline_goto:",
                "            state = _inline_goto.state",
                "            _inline_node = _inline_goto.target",
                "    return state",
            ]
        )
        return lines

    return (
        "\n".join(sync_functions + driver_lines(async_mode=False)) + "\n",
        "\n".join(async_functions + driver_lines(async_mode=True)) + "\n",
    )


def compile_pipeline(
    steps: tuple[Step, ...] | NodeGraph,
    *,
    max_iterations: int,
    max_transitions: int = 1000,
) -> CompiledProgram:
    """Compile parsed steps into sync and async Python callables."""
    compiler = _Compiler(max_iterations)
    if isinstance(steps, NodeGraph):
        sync_source, async_source = _compile_graph(
            steps,
            compiler,
            max_transitions=max_transitions,
        )
    else:
        sync_source, async_source = _compile_single(steps, compiler)
    helpers = {
        "_inline_get": get_state_value,
        "_inline_compare": compare_state_value,
        "_InlineGoto": _InlineGoto,
    }
    sync_namespace: dict[str, Any] = dict(helpers)
    async_namespace: dict[str, Any] = dict(helpers)
    # The source is generated only from validated DSL AST nodes and literals.
    exec(  # noqa: S102
        compile(sync_source, "<inline>", "exec"), sync_namespace
    )
    exec(  # noqa: S102
        compile(async_source, "<inline>", "exec"), async_namespace
    )
    sync_fn = sync_namespace["_inline_run"]
    async_fn = async_namespace["_inline_run"]
    definition_hash = hashlib.sha256(sync_source.encode("utf-8")).hexdigest()
    return CompiledProgram(
        sync_fn=sync_fn,
        async_fn=async_fn,
        sites=tuple(compiler.sites),
        source=sync_source,
        definition_hash=definition_hash,
    )
