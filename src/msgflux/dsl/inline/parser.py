"""Parser and condition evaluator compiler for the Inline DSL."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.core.update import validate_path

__all__ = [
    "Comparison",
    "Condition",
    "ConditionalStep",
    "GotoStep",
    "Logical",
    "ModuleStep",
    "NodeGraph",
    "ParallelStep",
    "WhileStep",
    "compare_state_value",
    "get_state_value",
    "parse_condition",
    "parse_pipeline",
]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COMPARISON_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*)\s*"
    r"(==|!=|<=|>=|<|>|is not|is)\s*(.*?)\s*$"
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_GOTO_RE = re.compile(r"@goto\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
_NODE_LABEL_RE = re.compile(r"@([A-Za-z_][A-Za-z0-9_]*)\s*:")


class ModuleStep(msgspec.Struct, frozen=True):
    name: str


class ParallelStep(msgspec.Struct, frozen=True):
    modules: tuple[str, ...]


class ConditionalStep(msgspec.Struct, frozen=True):
    branches: tuple[tuple[Condition, tuple[Step, ...]], ...]
    default: tuple[Step, ...]


class WhileStep(msgspec.Struct, frozen=True):
    condition: Condition
    body: tuple[Step, ...]


class GotoStep(msgspec.Struct, frozen=True):
    target: str


Step = ModuleStep | ParallelStep | ConditionalStep | WhileStep | GotoStep


class NodeGraph(msgspec.Struct, frozen=True):
    nodes: tuple[tuple[str, tuple[Step, ...]], ...]


class Comparison(msgspec.Struct, frozen=True):
    path: tuple[str, ...]
    operator: str
    expected: Any


class Logical(msgspec.Struct, frozen=True):
    operator: str
    left: Any
    right: Any = None


class Condition(msgspec.Struct, frozen=True):
    source: str
    tree: Any

    def compile(self) -> str:
        return _compile_condition(self.tree)


def _compile_condition(node: Any) -> str:
    if isinstance(node, Comparison):
        path = repr(node.path)
        if node.operator == "is":
            return f"(_inline_get(state, {path}) is None)"
        if node.operator == "is not":
            return f"(_inline_get(state, {path}) is not None)"
        return (
            f"_inline_compare(_inline_get(state, {path}), "
            f"{node.operator!r}, {node.expected!r})"
        )
    if isinstance(node, Logical):
        if node.operator == "NOT":
            return f"(not {_compile_condition(node.left)})"
        python_operator = "and" if node.operator == "AND" else "or"
        return (
            f"({_compile_condition(node.left)} {python_operator} "
            f"{_compile_condition(node.right)})"
        )
    raise ValueError(f"Unknown condition node: {node!r}")


def get_state_value(state: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    """Read a nested path from workflow state, returning None if absent."""
    current: Any = state
    for part in path:
        if isinstance(current, Mapping):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, (list, tuple)):
            try:
                index = int(part)
            except (TypeError, ValueError):
                return None
            if index < 0 or index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def compare_state_value(actual: Any, operator: str, expected: Any) -> bool:
    """Compare a state value with the DSL value using legacy coercion rules."""
    if actual is None:
        if operator == "==":
            return expected is None
        if operator == "!=":
            return expected is not None
        return False

    if isinstance(expected, bool):
        if isinstance(actual, str):
            actual = actual.strip().lower() == "true"
        elif not isinstance(actual, bool):
            actual = bool(actual)
    elif isinstance(expected, (int, float)):
        try:
            actual = type(expected)(actual)
        except (ValueError, TypeError):
            actual = str(actual)
            expected = str(expected)

    try:
        return _apply_operator(actual, operator, expected)
    except TypeError:
        return _apply_operator(str(actual), operator, str(expected))


def _apply_operator(actual: Any, operator: str, expected: Any) -> bool:
    if operator == "==":
        return actual == expected
    if operator == "!=":
        return actual != expected
    if operator == "<":
        return actual < expected
    if operator == ">":
        return actual > expected
    if operator == "<=":
        return actual <= expected
    if operator == ">=":
        return actual >= expected
    raise ValueError(f"Unknown comparison operator: {operator}")


def _parse_expected(  # noqa: C901
    operator: str, text: str
) -> Any:
    value = text.strip()
    if operator in {"is", "is not"}:
        if value.lower() in {"none", "null"}:
            return None
        raise ValueError(
            "`is` and `is not` operators only support `None` or `null` comparisons"
        )
    if not value:
        raise ValueError("Invalid condition format: missing comparison value")
    if len(value) >= 2 and value[0] in "'\"" and value[-1] == value[0]:
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            raise ValueError(f"Invalid string literal in condition: {value}") from None
        if not isinstance(parsed, str):
            raise ValueError(f"Invalid string literal in condition: {value}")
        return parsed
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    if _INT_RE.fullmatch(value):
        return int(value)
    if _FLOAT_RE.fullmatch(value):
        return float(value)
    return value


def _tokenize_condition(condition: str) -> list[str]:  # noqa: C901
    tokens: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(condition):
        char = condition[index]
        if quote is not None:
            buffer.append(char)
            if char == "\\" and index + 1 < len(condition):
                buffer.append(condition[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            buffer.append(char)
            index += 1
            continue
        if condition.startswith("||", index):
            if buffer:
                token = "".join(buffer).strip()
                if token:
                    tokens.append(token)
                buffer.clear()
            tokens.append("||")
            index += 2
            continue
        if char == "&":
            if buffer:
                token = "".join(buffer).strip()
                if token:
                    tokens.append(token)
                buffer.clear()
            tokens.append("&")
            index += 1
            continue
        if char == "!" and not condition.startswith("!=", index):
            if buffer:
                token = "".join(buffer).strip()
                if token:
                    tokens.append(token)
                buffer.clear()
            tokens.append("!")
            index += 1
            continue
        if char in "()":
            if buffer:
                token = "".join(buffer).strip()
                if token:
                    tokens.append(token)
                buffer.clear()
            tokens.append(char)
            index += 1
            continue
        buffer.append(char)
        index += 1
    if quote is not None:
        raise ValueError("Unterminated string literal in condition")
    if buffer:
        token = "".join(buffer).strip()
        if token:
            tokens.append(token)
    return tokens


class _ConditionParser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.index = 0

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self._peek() == "||":
            self.index += 1
            left = Logical("OR", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while self._peek() == "&":
            self.index += 1
            left = Logical("AND", left, self.parse_not())
        return left

    def parse_not(self) -> Any:
        if self._peek() == "!":
            self.index += 1
            return Logical("NOT", self.parse_not())
        return self.parse_primary()

    def parse_primary(self) -> Any:
        current = self._peek()
        if current is None:
            raise ValueError("Expected comparison expression")
        if current == "(":
            self.index += 1
            expression = self.parse_or()
            if self._peek() != ")":
                raise ValueError("Missing closing parenthesis")
            self.index += 1
            return expression
        if current == ")":
            raise ValueError("Unexpected closing parenthesis")
        self.index += 1
        return self._parse_comparison(current)

    def _parse_comparison(self, token: str) -> Comparison:
        match = _COMPARISON_RE.fullmatch(token)
        if match is None:
            raise ValueError(
                f"Invalid condition format: {token}. Expected key_path operator value."
            )
        path_text, operator, expected_text = match.groups()
        try:
            path = validate_path(path_text)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid condition format: {token}") from error
        expected = _parse_expected(operator, expected_text)
        return Comparison(path, operator, expected)

    def _peek(self) -> str | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]


def parse_condition(text: str) -> Condition:
    source = text.strip()
    if not source:
        raise ValueError("Empty condition")
    tokens = _tokenize_condition(source)
    if not tokens:
        raise ValueError("Empty condition")
    parser = _ConditionParser(tokens)
    tree = parser.parse_or()
    if parser.index != len(tokens):
        raise ValueError(f"Unexpected tokens after parsing: {tokens[parser.index :]}")
    return Condition(source=source, tree=tree)


def _scan_top(  # noqa: C901
    text: str, predicate
) -> list[tuple[int, str]]:
    """Yield top-level separator positions while validating nesting/quotes."""
    separators: list[tuple[int, str]] = []
    stack: list[tuple[str, int]] = []
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == "\\" and index + 1 < len(text):
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        if char in _CLOSING:
            stack.append((char, index))
            index += 1
            continue
        if char in ")]}":
            if not stack or _CLOSING[stack[-1][0]] != char:
                raise ValueError(f"Unbalanced DSL delimiter: unexpected `{char}`")
            stack.pop()
            index += 1
            continue
        if not stack:
            matched = predicate(text, index)
            if matched is not None:
                separator, width = matched
                separators.append((index, separator))
                index += width
                continue
        index += 1
    if quote is not None:
        raise ValueError("Unterminated string literal in DSL")
    if stack:
        opener, _position = stack[-1]
        if opener == "(":
            raise ValueError("Missing closing parenthesis")
        raise ValueError(f"Unbalanced DSL delimiter: missing `{_CLOSING[opener]}`")
    return separators


def _split_top(text: str, separator: str) -> list[str]:
    matches = _scan_top(
        text,
        lambda source, index: (
            (separator, len(separator)) if source.startswith(separator, index) else None
        ),
    )
    parts: list[str] = []
    start = 0
    for position, _matched in matches:
        parts.append(text[start:position].strip())
        start = position + len(separator)
    parts.append(text[start:].strip())
    return parts


def _find_top_char(text: str, target: str) -> int:
    matches = _scan_top(
        text,
        lambda source, index: (
            (target, len(target)) if source.startswith(target, index) else None
        ),
    )
    return matches[0][0] if matches else -1


def _read_balanced(text: str, start: int) -> tuple[str, int]:
    opener = text[start]
    closer = _CLOSING[opener]
    depth = 1
    quote: str | None = None
    index = start + 1
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == "\\" and index + 1 < len(text):
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
        index += 1
    raise ValueError(f"Unbalanced DSL delimiter: missing `{closer}`")


class _Parser:
    def __init__(self, text: str, modules: set[str]):
        self.text = text
        self.length = len(text)
        self.pos = 0
        self.modules = modules

    def parse(self) -> tuple[Step, ...]:
        self._skip_whitespace()
        if self.pos >= self.length:
            raise ValueError("Empty pipeline expression")
        steps = self._parse_sequence(stop=None)
        self._skip_whitespace()
        if self.pos != self.length:
            raise ValueError(f"Invalid DSL syntax: {self.text[self.pos :]!r}")
        if not steps:
            raise ValueError("Empty pipeline expression")
        return steps

    def _parse_sequence(self, stop: str | None) -> tuple[Step, ...]:
        steps: list[Step] = []
        self._skip_whitespace()
        while self.pos < self.length and (stop is None or self.text[self.pos] != stop):
            steps.append(self._parse_step())
            self._skip_whitespace()
            if self.text.startswith("->", self.pos):
                self.pos += 2
                self._skip_whitespace()
                if self.pos >= self.length or (
                    stop is not None and self.text[self.pos] == stop
                ):
                    raise ValueError("Invalid DSL syntax: expected step after `->`")
                continue
            break
        return tuple(steps)

    def _parse_step(self) -> Step:  # noqa: C901
        self._skip_whitespace()
        if self.pos >= self.length:
            raise ValueError("Invalid DSL syntax: expected a step")
        if self.text.startswith("@goto", self.pos):
            match = _GOTO_RE.match(self.text, self.pos)
            if match is None:
                raise ValueError("Invalid goto syntax: expected `@goto(node)`")
            self.pos = match.end()
            return GotoStep(match.group(1))

        if self.text.startswith("@{", self.pos):
            content, end = _read_balanced(self.text, self.pos + 1)
            self.pos = end
            self._skip_whitespace()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise ValueError("Invalid while loop syntax: expected `:`")
            self.pos += 1
            body = self._parse_sequence(stop=";")
            if self.pos >= self.length or self.text[self.pos] != ";":
                raise ValueError("Invalid while loop syntax: expected `;`")
            self.pos += 1
            if not body:
                raise ValueError("While loop body cannot be empty")
            return WhileStep(parse_condition(content), body)

        if self.text[self.pos] == "[":
            content, end = _read_balanced(self.text, self.pos)
            self.pos = end
            parts = _split_top(content, ",")
            if not parts or any(not part for part in parts):
                raise ValueError("Parallel step cannot be empty")
            names: list[str] = []
            for part in parts:
                if not _IDENTIFIER_RE.fullmatch(part):
                    raise ValueError(f"Invalid module name in parallel step: {part!r}")
                self._require_module(part)
                names.append(part)
            return ParallelStep(tuple(names))

        if self.text[self.pos] == "{":
            content, end = _read_balanced(self.text, self.pos)
            self.pos = end
            return self._parse_conditional(content)

        match = _IDENTIFIER_RE.match(self.text, self.pos)
        if match is None:
            raise ValueError(f"Invalid DSL syntax: {self.text[self.pos :]!r}")
        name = match.group(0)
        self.pos = match.end()
        self._require_module(name)
        return ModuleStep(name)

    def _parse_conditional(self, content: str) -> ConditionalStep:
        if not content.strip():
            raise ValueError("Empty condition")
        branches: list[tuple[Condition, tuple[Step, ...]]] = []
        default: tuple[Step, ...] | None = None
        for part in _split_top(content, ","):
            if not part:
                raise ValueError("Invalid conditional branch")
            question = _find_top_char(part, "?")
            if question < 0:
                if default is not None:
                    raise ValueError("Conditional has multiple default branches")
                default = self._parse_branch(part)
                continue
            condition_text = part[:question].strip()
            branch_text = part[question + 1 :].strip()
            if not branch_text:
                raise ValueError("Conditional branch cannot be empty")
            if condition_text == "_":
                if default is not None:
                    raise ValueError("Conditional has multiple default branches")
                default = self._parse_branch(branch_text)
                continue
            condition = parse_condition(condition_text)
            branches.append((condition, self._parse_branch(branch_text)))
        if not branches and default is None:
            raise ValueError("Empty condition")
        return ConditionalStep(tuple(branches), default or ())

    def _parse_branch(self, text: str) -> tuple[Step, ...]:
        return _Parser(text, self.modules).parse()

    def _require_module(self, name: str) -> None:
        if name not in self.modules:
            raise ValueError(f"Unknown module: `{name}`")

    def _skip_whitespace(self) -> None:
        while self.pos < self.length and self.text[self.pos].isspace():
            self.pos += 1


def _node_label_separator(source: str, index: int):
    if not source.startswith("@", index) or source.startswith("@{", index):
        return None
    match = _NODE_LABEL_RE.match(source, index)
    if match is None:
        return None
    return match.group(1), match.end() - index


def _split_node_sections(
    expression: str,
) -> list[tuple[str, str]] | None:
    matches = _scan_top(expression, _node_label_separator)
    if not matches:
        return None
    sections: list[tuple[str, str]] = []
    labels: list[str] = []
    first_position = matches[0][0]
    if expression[:first_position].strip():
        raise ValueError(
            "Unlabeled steps before the first node label; label every node"
        )
    for match_index, (position, label) in enumerate(matches):
        label_match = _NODE_LABEL_RE.match(expression, position)
        if label_match is None:
            raise ValueError(f"Invalid node label near: {expression[position:]!r}")
        body_start = label_match.end()
        next_position = (
            matches[match_index + 1][0]
            if match_index + 1 < len(matches)
            else len(expression)
        )
        body = expression[body_start:next_position].strip()
        if not body:
            raise ValueError(f"Node `{label}` has no steps")
        if label in labels:
            raise ValueError(f"Duplicate node label: `{label}`")
        if label == "goto":
            raise ValueError("Node label `goto` is reserved")
        labels.append(label)
        sections.append((label, body))
    return sections


def _validate_gotos(steps: tuple[Step, ...], labels: set[str]) -> None:
    for step in steps:
        if isinstance(step, GotoStep):
            if step.target not in labels:
                raise ValueError(f"Unknown node label: `{step.target}`")
        elif isinstance(step, ConditionalStep):
            for _condition, branch in step.branches:
                _validate_gotos(branch, labels)
            _validate_gotos(step.default, labels)
        elif isinstance(step, WhileStep):
            _validate_gotos(step.body, labels)


def parse_pipeline(expression: str, modules: set[str]) -> tuple[Step, ...] | NodeGraph:
    """Parse an Inline DSL expression into a validated step tree or node graph."""
    if not isinstance(expression, str):
        raise TypeError("`expression` must be a str")
    sections = _split_node_sections(expression)
    if sections is None:
        steps = _Parser(expression, modules).parse()
        _validate_gotos(steps, set())
        return steps
    labels = {label for label, _body in sections}
    for label, _body in sections:
        if label in modules:
            raise ValueError(
                f"Node label `{label}` conflicts with module name `{label}`"
            )
    nodes: list[tuple[str, tuple[Step, ...]]] = []
    for label, body in sections:
        steps = _Parser(body, modules).parse()
        _validate_gotos(steps, labels)
        nodes.append((label, steps))
    return NodeGraph(tuple(nodes))
