"""Tests for the compiled delta-based Inline v2 runtime."""

import asyncio

import msgspec
import pytest

import msgflux as mf
from msgflux import nn
from msgflux.core.update import Update
from msgflux.exceptions import (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.dsl.inline import Inline
from msgflux.models.base import BaseModel
from msgflux.models.response import ModelResponse


def inline(expression: str, modules, state=None) -> dict:
    return Inline(expression, modules)({} if state is None else state)


async def ainline(expression: str, modules, state=None) -> dict:
    return await Inline(expression, modules).acall({} if state is None else state)


def sync_modules():
    def prep(state):
        return {"counter": 0, "output": {"agent": "xpto", "score": 10}}

    def increment(state):
        return {"counter": state.get("counter", 0) + 1}

    def feat_a(state):
        return {"feat_a": "result_a"}

    def feat_b(state):
        return {"feat_b": "result_b"}

    def final(state):
        return {"final": "done"}

    def set_high(state):
        return {"counter": 100}

    def never_stop(state):
        return {"counter": state.get("counter", 0) + 1}

    def setup_value(value):
        return lambda state: {"value": value}

    return {
        "prep": prep,
        "increment": increment,
        "feat_a": feat_a,
        "feat_b": feat_b,
        "final": final,
        "set_high": set_high,
        "never_stop": never_stop,
        "set_none": setup_value(None),
        "set_exists": setup_value("exists"),
        "set_true_string": setup_value("true"),
        "set_false_string": setup_value("false"),
        "set_price": setup_value(19.99),
    }


def async_modules():
    async def prep(state):
        return {"counter": 0, "output": {"agent": "xpto", "score": 10}}

    async def increment(state):
        return {"counter": state.get("counter", 0) + 1}

    async def feat_a(state):
        return {"feat_a": "result_a"}

    async def feat_b(state):
        return {"feat_b": "result_b"}

    async def final(state):
        return {"final": "done"}

    async def set_high(state):
        return {"counter": 100}

    async def set_none(state):
        return {"value": None}

    async def set_exists(state):
        return {"value": "exists"}

    async def set_price(state):
        return {"price": 25.5}

    return {
        "prep": prep,
        "increment": increment,
        "feat_a": feat_a,
        "feat_b": feat_b,
        "final": final,
        "set_high": set_high,
        "set_none": set_none,
        "set_exists": set_exists,
        "set_price": set_price,
    }


# ── Basic execution ─────────────────────────────────────────────────────────


def test_inline_is_module_and_exports():
    pipeline = Inline("a", {"a": lambda state: {"x": 1}})
    assert isinstance(pipeline, nn.Module)
    assert nn.Inline is Inline
    assert mf.Inline is Inline
    assert pipeline({"in": 0}) == {"in": 0, "x": 1}


def test_sync_sequential_flow():
    modules = sync_modules()
    result = inline("prep -> increment -> increment -> final", modules)
    assert result["counter"] == 2
    assert result["final"] == "done"


@pytest.mark.asyncio
async def test_async_sequential_flow():
    modules = async_modules()
    result = await ainline("prep -> increment -> increment -> final", modules)
    assert result["counter"] == 2
    assert result["final"] == "done"


def test_single_module():
    result = inline("feat_a", sync_modules())
    assert result == {"feat_a": "result_a"}


def test_sync_parallel_flow():
    result = inline("prep -> [feat_a, feat_b] -> final", sync_modules())
    assert result["feat_a"] == "result_a"
    assert result["feat_b"] == "result_b"
    assert result["final"] == "done"


@pytest.mark.asyncio
async def test_async_parallel_flow():
    result = await ainline("prep -> [feat_a, feat_b] -> final", async_modules())
    assert result["feat_a"] == "result_a"
    assert result["feat_b"] == "result_b"
    assert result["final"] == "done"


def test_sync_parallel_uses_call_not_acall():
    class DualModeModule(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.module_name = name

        def forward(self, state):
            return {f"{self.module_name}_mode": "sync"}

        async def aforward(self, state):
            return {f"{self.module_name}_mode": "async"}

    pipeline = Inline(
        "[left, right]",
        {"left": DualModeModule("left"), "right": DualModeModule("right")},
    )
    result = pipeline()
    assert result == {"left_mode": "sync", "right_mode": "sync"}


@pytest.mark.asyncio
async def test_async_parallel_runs_concurrently():
    started = 0
    both_started = asyncio.Event()

    async def worker_a(state):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return {"a": 1}

    async def worker_b(state):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return {"b": 2}

    result = await Inline("[a, b]", {"a": worker_a, "b": worker_b}).acall()
    assert result == {"a": 1, "b": 2}


def test_sync_rejects_coroutine_result():
    async def async_step(state):
        return {"x": 1}

    with pytest.raises(RuntimeError, match="returned a coroutine in sync execution"):
        Inline("step", {"step": async_step})()


@pytest.mark.asyncio
async def test_async_accepts_sync_functions():
    def sync_step(state):
        return {"ok": True}

    result = await Inline("step", {"step": sync_step}).acall()
    assert result == {"ok": True}


# ── Deltas and state isolation ──────────────────────────────────────────────


def test_update_delta_preserves_siblings_and_replaces_leaf():
    def prep(state):
        return {"outputs": {"other": 1, "result": "old"}}

    def step(state):
        return Update().set("outputs.result", "new")

    result = inline("prep -> step", {"prep": prep, "step": step})
    assert result == {"outputs": {"other": 1, "result": "new"}}


def test_dict_delta_replaces_top_level_value_without_deep_merge():
    def prep(state):
        return {"outputs": {"old": 1}}

    def step(state):
        return {"outputs": {"new": 2}}

    result = inline("prep -> step", {"prep": prep, "step": step})
    assert result == {"outputs": {"new": 2}}


def test_update_delete_delta():
    def prep(state):
        return {"a": 1, "b": 2}

    def remove(state):
        return Update().delete("a")

    result = inline("prep -> remove", {"prep": prep, "remove": remove})
    assert result == {"b": 2}


def test_mapping_delta_values_are_normalized_for_conditions():
    pipeline = Inline(
        "triage -> {outputs.triage.department == 'billing' ? choose, other}",
        {
            "triage": lambda state: Update().set(
                "outputs.triage",
                mf.dotdict(department="billing", urgency=4),
            ),
            "choose": lambda state: {"chosen": state["outputs"]["triage"]["urgency"]},
            "other": lambda state: {"chosen": None},
        },
    )
    result = pipeline()
    assert result["chosen"] == 4


@pytest.mark.parametrize(
    "value",
    [
        (1, 2),
        {"value": (1, 2)},
        {"value": msgspec.Struct()},
        {"value": __import__("decimal").Decimal("1.2")},
        {"value": __import__("uuid").uuid4()},
    ],
)
def test_unsupported_state_types_raise(value):
    with pytest.raises(ValueError, match="not msgpack-serializable"):
        Inline("a", {"a": lambda state: {"ok": True}})(value)


@pytest.mark.parametrize(
    "value",
    [(1, 2), msgspec.Struct(), __import__("decimal").Decimal("1.2")],
)
def test_unsupported_delta_types_raise(value):
    pipeline = Inline("a", {"a": lambda state: {"bad": value}})
    with pytest.raises(RuntimeError, match="Invalid delta returned by module"):
        pipeline()


def test_none_result_is_noop():
    result = inline("noop", {"noop": lambda state: None}, {"x": 1})
    assert result == {"x": 1}


def test_modules_receive_isolated_snapshot():
    def mutate_snapshot(state):
        state["nested"]["value"] = 99
        state["extra"] = True
        return {"safe": True}

    initial = {"nested": {"value": 1}}
    result = inline("mutate", {"mutate": mutate_snapshot}, initial)
    assert result == {"nested": {"value": 1}, "safe": True}
    assert initial == {"nested": {"value": 1}}


def test_parallel_modules_receive_pre_group_state():
    seen = {}

    def left(state):
        seen["left"] = state.copy()
        return {"left": 1}

    def right(state):
        seen["right"] = state.copy()
        return {"right": 2}

    result = inline("[left, right]", {"left": left, "right": right}, {"base": 0})
    assert seen == {"left": {"base": 0}, "right": {"base": 0}}
    assert result == {"base": 0, "left": 1, "right": 2}


def test_parallel_conflicting_dict_keys_raise():
    def left(state):
        return {"same": 1}

    def right(state):
        return {"same": 2}

    with pytest.raises(ValueError, match="Parallel update conflict"):
        Inline("[left, right]", {"left": left, "right": right})()


def test_parallel_conflicting_nested_update_paths_raise():
    def left(state):
        return Update().set("outputs", {"a": 1})

    def right(state):
        return Update().set("outputs.b", 2)

    with pytest.raises(ValueError, match="Parallel update conflict"):
        Inline("[left, right]", {"left": left, "right": right})()


def test_parallel_failure_reports_all_failures():
    def ok(state):
        return {"ok": True}

    def fail_a(state):
        raise ValueError("boom-a")

    def fail_b(state):
        raise ValueError("boom-b")

    with pytest.raises(RuntimeError, match="Parallel execution failed"):
        Inline(
            "[ok, fail_a, fail_b]",
            {"ok": ok, "fail_a": fail_a, "fail_b": fail_b},
        )()


@pytest.mark.asyncio
async def test_async_parallel_failure_reports_all_failures():
    async def ok(state):
        return {"ok": True}

    async def fail_a(state):
        raise ValueError("boom-a")

    async def fail_b(state):
        raise ValueError("boom-b")

    pipeline = Inline(
        "[ok, fail_a, fail_b]",
        {"ok": ok, "fail_a": fail_a, "fail_b": fail_b},
    )
    with pytest.raises(RuntimeError, match="Parallel execution failed"):
        await pipeline.acall()


def test_non_serializable_delta_raises_without_checkpointer():
    class NotSerializable:
        pass

    def bad(state):
        return {"obj": NotSerializable()}

    # Without a checkpoint store serialization is still checked to keep delta
    # semantics consistent across durable and non-durable execution.
    with pytest.raises(RuntimeError, match="Invalid delta returned by module `bad`"):
        Inline("bad", {"bad": bad})()


# ── Conditionals ────────────────────────────────────────────────────────────


def test_conditional_true_and_false():
    modules = sync_modules()
    assert "feat_a" in inline(
        "prep -> {output.agent == 'xpto' ? feat_a, feat_b}",
        modules,
    )
    result = inline(
        "prep -> {output.agent == 'unknown' ? feat_a, feat_b}",
        modules,
    )
    assert result["feat_b"] == "result_b"


def test_conditional_without_else():
    result = inline(
        "prep -> {output.agent == 'unknown' ? feat_a}",
        sync_modules(),
    )
    assert "feat_a" not in result


def test_multibranch_conditionals():
    modules = sync_modules()
    first = inline(
        "prep -> {output.score > 9 ? feat_a, output.score > 5 ? feat_b, final}",
        modules,
    )
    assert first["feat_a"] == "result_a"
    assert "feat_b" not in first

    default = inline(
        "prep -> {output.score > 100 ? feat_a, output.score > 50 ? feat_b, final}",
        modules,
    )
    assert default["final"] == "done"


def test_multibranch_no_default_and_wildcard():
    modules = sync_modules()
    no_match = inline(
        "prep -> {output.score > 100 ? feat_a, output.score > 50 ? feat_b}",
        modules,
    )
    assert "feat_a" not in no_match and "feat_b" not in no_match
    wildcard = inline(
        "prep -> {output.score > 100 ? feat_a, _ ? feat_b}",
        modules,
    )
    assert wildcard["feat_b"] == "result_b"


def test_conditional_pipeline_branch():
    def expand(state):
        return {"expanded": True}

    def combine(state):
        return {"combined": state["expanded"] and state["feat_a"] == "result_a"}

    result = inline(
        "prep -> {output.agent == 'xpto' ? feat_a -> expand, feat_b} -> combine",
        {**sync_modules(), "expand": expand, "combine": combine},
    )
    assert result["combined"] is True


def test_logical_operators_and_parentheses():
    modules = sync_modules()
    assert (
        inline(
            "prep -> {output.agent == 'xpto' & output.score >= 10 ? feat_a, feat_b}",
            modules,
        )["feat_a"]
        == "result_a"
    )
    assert (
        inline(
            "prep -> {output.agent == 'unknown' || output.score >= 10 ? feat_a, feat_b}",
            modules,
        )["feat_a"]
        == "result_a"
    )
    assert (
        inline(
            "prep -> {!(output.agent == 'unknown') ? feat_a, feat_b}",
            modules,
        )["feat_a"]
        == "result_a"
    )
    assert (
        inline(
            "prep -> {(output.agent == 'xpto' || output.score >= 100) "
            "& !(output.score == 5) ? feat_a, feat_b}",
            modules,
        )["feat_a"]
        == "result_a"
    )


def test_condition_coercion_and_comparisons():
    modules = sync_modules()
    assert (
        inline("set_true_string -> {value == true ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )
    assert (
        inline("set_false_string -> {value == false ? feat_a, feat_b}", modules)[
            "feat_a"
        ]
        == "result_a"
    )
    assert (
        inline("set_price -> {value > 10.5 ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )
    assert (
        inline("set_price -> {value <= 10.5 ? feat_a, feat_b}", modules)["feat_b"]
        == "result_b"
    )
    assert (
        inline("prep -> {output.score >= 10 ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )
    assert (
        inline("prep -> {nonexistent.key == 'value' ? feat_a, feat_b}", modules)[
            "feat_b"
        ]
        == "result_b"
    )
    assert (
        inline('prep -> {output.agent == "xpto" ? feat_a, feat_b}', modules)["feat_a"]
        == "result_a"
    )


def test_condition_is_none_and_is_not_none():
    modules = sync_modules()
    assert (
        inline("set_none -> {value is None ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )
    assert (
        inline("set_exists -> {value is not None ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )
    assert (
        inline("prep -> {missing is None ? feat_a, feat_b}", modules)["feat_a"]
        == "result_a"
    )


def test_nested_conditionals():
    result = inline(
        "prep -> {output.score >= 10 ? "
        "{output.agent == 'xpto' ? feat_a, feat_b}, feat_b}",
        sync_modules(),
    )
    assert result["feat_a"] == "result_a"


@pytest.mark.asyncio
async def test_async_conditionals_and_loops():
    modules = async_modules()
    result = await ainline(
        "prep -> @{counter < 3}: increment; -> "
        "{output.agent == 'xpto' ? feat_a, feat_b}",
        modules,
    )
    assert result["counter"] == 3
    assert result["feat_a"] == "result_a"
    zero = await ainline("set_high -> @{counter < 5}: increment;", modules)
    assert zero["counter"] == 100


@pytest.mark.asyncio
async def test_async_multibranch_and_is_none():
    modules = async_modules()
    result = await ainline(
        "prep -> {output.score > 100 ? feat_a, output.score >= 10 ? feat_b, final}",
        modules,
    )
    assert result["feat_b"] == "result_b"
    result = await ainline("set_none -> {value is None ? feat_a, feat_b}", modules)
    assert result["feat_a"] == "result_a"
    result = await ainline("set_price -> {price > 20.0 ? feat_a, feat_b}", modules)
    assert result["feat_a"] == "result_a"


# ── While loops ─────────────────────────────────────────────────────────────


def test_while_loop_and_nested_parallel():
    result = inline(
        "prep -> @{counter < 3}: increment -> [feat_a, feat_b]; -> final",
        sync_modules(),
    )
    assert result["counter"] == 3
    assert result["feat_a"] == "result_a"
    assert result["feat_b"] == "result_b"
    assert result["final"] == "done"


def test_nested_while_loops():
    def reset_inner(state):
        return {"inner": 0}

    def increment_inner(state):
        return {"inner": state["inner"] + 1, "outer": state["outer"] + 1}

    modules = {
        "prep": lambda state: {"outer": 0, "inner": 0},
        "reset_inner": reset_inner,
        "increment_inner": increment_inner,
    }
    result = inline(
        "prep -> @{outer < 2}: reset_inner -> @{inner < 2}: increment_inner; ;",
        modules,
    )
    assert result["outer"] == 2
    assert result["inner"] == 2


def test_while_loop_zero_iterations():
    result = inline("set_high -> @{counter < 5}: increment;", sync_modules())
    assert result["counter"] == 100


def test_while_loop_max_iterations():
    with pytest.raises(RuntimeError, match="While loop exceeded maximum iterations"):
        pipeline = Inline(
            "prep -> @{counter < 10000}: never_stop;",
            sync_modules(),
            max_iterations=5,
        )
        pipeline()


# ── Parser validation ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("expression", "match"),
    [
        ("", "Empty pipeline expression"),
        ("a ->", "expected step after `->`"),
        ("unknown", "Unknown module"),
        ("[a,]", "Invalid module name in parallel step|Parallel step"),
        ("[]", "Parallel step cannot be empty"),
        ("@{}: a;", "Empty condition"),
        ("@{counter < 1}: ;", "While loop body cannot be empty"),
        ("a$b", "Invalid DSL syntax"),
        ("{(counter > 1 ? a, b}", "Missing closing parenthesis|Unbalanced"),
        ("{invalid_condition ? a, b}", "Invalid condition format"),
        ("{? a, b}", "Empty condition"),
        ("{value is 'x' ? a, b}", "`is` and `is not` operators only support"),
        ("{counter > 1 ? a, counter < 2 ? b, c, d}", "multiple default branches"),
        ("{ }", "Empty condition"),
    ],
)
def test_parser_errors(expression, match):
    modules = {"a": lambda s: None, "b": lambda s: None, "c": lambda s: None}
    with pytest.raises(ValueError, match=match):
        Inline(expression, modules)


def test_inline_configuration_validation():
    with pytest.raises(TypeError, match="expression"):
        Inline(123, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="modules"):
        Inline("a", [])
    with pytest.raises(TypeError, match="modules"):
        Inline("a", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid module name"):
        Inline("a", {"a-b": lambda state: None})
    with pytest.raises(TypeError, match="must be callable"):
        Inline("a", {"a": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="max_iterations"):
        Inline("a", {"a": lambda state: None}, max_iterations=True)
    with pytest.raises(ValueError, match="max_iterations"):
        Inline("a", {"a": lambda state: None}, max_iterations=0)
    with pytest.raises(TypeError, match="checkpointer"):
        Inline("a", {"a": lambda state: None}, checkpointer=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="max_transitions"):
        Inline("a", {"a": lambda state: None}, max_transitions=True)
    with pytest.raises(ValueError, match="max_transitions"):
        Inline("a", {"a": lambda state: None}, max_transitions=0)


# ── nn.Module integration ───────────────────────────────────────────────────


def test_inline_child_modules_and_state_dict():
    class Helper(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("factor", 2)

        def forward(self, state):
            return {"result": state["value"] * self.factor}

    helper = Helper()
    pipeline = Inline("apply", {"apply": helper})
    state_dict = pipeline.state_dict()
    assert state_dict["steps.apply.factor"] == 2
    assert pipeline({"value": 3})["result"] == 6


def test_inline_parameter_expression_recompiles():
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.flux = nn.Parameter("a -> b", "workflow")
            self.pipe = mf.Inline(
                self.flux,
                {
                    "a": lambda state: {"order": state.get("order", "") + "a"},
                    "b": lambda state: {"order": state.get("order", "") + "b"},
                },
            )

        def forward(self, state):
            return self.pipe(state)

    wrapper = Wrapper()
    assert wrapper({})["order"] == "ab"
    wrapper.flux.copy_to_data("b -> a")
    result = wrapper({})
    assert result["order"] == "ba"
    wrapper.load_state_dict({"flux": "a -> b"})
    assert wrapper({})["order"] == "ab"


def test_inline_hooks_run_on_inline_module():
    calls = []

    pipeline = Inline("a", {"a": lambda state: {"x": 1}})
    handle = pipeline.register_forward_hook(
        lambda module, args, kwargs, output: calls.append(output) or output
    )
    result = pipeline()
    assert result == {"x": 1}
    assert calls == [{"x": 1}]
    handle.remove()


# ── Built-in module integration with plain dict state ─────────────────────────


class MockClassifier(BaseModel):
    model_type = "text_classification"
    provider = "mock"

    def __init__(self):
        self.model_id = "mock-classifier"
        self._api_key = None
        self.model = None
        self.processor = None
        self.client = None

    def _initialize(self):
        pass

    def __call__(self, *, data, **kwargs):
        response = ModelResponse()
        response.set_response_type("text_classification")
        response.add({"label": "positive", "score": 0.95})
        return response

    async def acall(self, *, data, **kwargs):
        return self(data=data, **kwargs)


def test_builtin_predictor_works_with_plain_state_and_update_delta():
    classifier = nn.Predictor(
        name="classifier",
        model=MockClassifier(),
        message_fields={"task": "question"},
        response_mode="outputs.classification:",
    )

    def summarize(state):
        prediction = state["outputs"]["classification"]
        return {"answer": f"{prediction['label']}:{prediction['score']}"}

    pipeline = Inline(
        "classify -> summarize",
        {"classify": classifier, "summarize": summarize},
    )
    result = pipeline({"question": "Is this good?", "outputs": {"other": 1}})
    assert result["outputs"]["other"] == 1
    assert result["outputs"]["classification"]["label"] == "positive"
    assert result["answer"] == "positive:0.95"


class MockChatModel(BaseModel):
    model_type = "chat_completion"
    provider = "mock"

    def __init__(self):
        self.model_id = "mock-chat"
        self._api_key = None
        self.model = None
        self.processor = None
        self.client = None

    def _initialize(self):
        pass

    def __call__(self, **kwargs):
        response = ModelResponse()
        response.set_response_type("text_generation")
        response.add("positive")
        return response

    async def acall(self, **kwargs):
        return self(**kwargs)


def test_builtin_agent_works_with_plain_state_and_update_delta():
    from msgflux.nn.modules.agent import Agent

    agent = Agent(
        name="classifier",
        model=MockChatModel(),
        message_fields={"task": "question"},
        response_mode="outputs.answer:",
    )

    def format_answer(state):
        return {"answer": state["outputs"]["answer"].upper()}

    pipeline = Inline(
        "ask -> format",
        {"ask": agent, "format": format_answer},
    )
    result = pipeline({"question": "Is this good?", "outputs": {"other": 1}})
    assert result["outputs"]["other"] == 1
    assert result["outputs"]["answer"] == "positive"
    assert result["answer"] == "POSITIVE"


def test_module_traversal_and_training_modes():
    class Helper(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter("weight", "spec")
            self.register_buffer("factor", 2)

        def forward(self, state):
            return {"result": state["value"] * self.factor}

    helper = Helper()
    pipeline = Inline("apply", {"apply": helper})

    modules = dict(pipeline.named_modules())
    assert "" in modules
    assert "steps" in modules
    assert "steps.apply" in modules
    parameters = dict(pipeline.named_parameters())
    assert "definition" in parameters
    assert "steps.apply.weight" in parameters
    buffers = dict(pipeline.named_buffers())
    assert "steps.apply.factor" in buffers
    assert pipeline.train(mode=False) is pipeline
    assert helper.training is False
    pipeline.eval()
    assert pipeline.training is False


def test_steps_replacement_changes_execution():
    class OldHelper(nn.Module):
        def forward(self, state):
            return {"value": "old"}

    class NewHelper(nn.Module):
        def forward(self, state):
            return {"value": "new"}

    pipeline = Inline("apply", {"apply": OldHelper()})
    assert pipeline()["value"] == "old"
    pipeline.steps["apply"] = NewHelper()
    assert pipeline()["value"] == "new"


def test_direct_inline_registers_definition_parameter():
    def append_a(state):
        return {"order": state.get("order", "") + "a"}

    def append_b(state):
        return {"order": state.get("order", "") + "b"}

    pipeline = Inline(
        nn.Parameter("a -> b", "workflow"),
        {"a": append_a, "b": append_b},
    )
    assert dict(pipeline.named_parameters())["definition"].data == "a -> b"
    assert pipeline.state_dict()["definition"] == "a -> b"
    assert pipeline()["order"] == "ab"
    pipeline.load_state_dict({"definition": "b -> a"})
    assert pipeline()["order"] == "ba"


def test_max_iterations_update_recompiles():
    def increment(state):
        return {"counter": state.get("counter", 0) + 1}

    pipeline = Inline(
        "@{counter < 5}: increment;",
        {"increment": increment},
        max_iterations=2,
    )
    with pytest.raises(RuntimeError, match="maximum iterations"):
        pipeline({"counter": 0})
    pipeline.max_iterations = 10
    assert pipeline({"counter": 0})["counter"] == 5
    with pytest.raises(ValueError, match="max_iterations"):
        pipeline.max_iterations = 0
        pipeline({"counter": 0})


def test_parallel_control_errors_propagate_sync():
    def ok(state):
        return {"ok": True}

    for error in (
        TaskPauseRequestedError(),
        AbortRequestedError(),
        TaskInterruptRequestedError("task-1"),
    ):

        def fail(state, error=error):
            raise error

        pipeline = Inline("[ok, fail]", {"ok": ok, "fail": fail})
        with pytest.raises(type(error)):
            pipeline()


@pytest.mark.asyncio
async def test_parallel_control_errors_and_cancellation_async():
    async def ok(state):
        return {"ok": True}

    async def pause(state):
        raise TaskPauseRequestedError()

    with pytest.raises(TaskPauseRequestedError):
        await Inline("[ok, pause]", {"ok": ok, "pause": pause}).acall()

    async def cancel(state):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await Inline("[ok, cancel]", {"ok": ok, "cancel": cancel}).acall()


def test_parallel_conflict_detects_equivalent_list_indices():
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().set("items.01", "a"),
            "right": lambda state: Update().set("items.1", "b"),
        },
    )
    with pytest.raises(ValueError, match="Parallel update conflict"):
        pipeline({"items": ["x", "y"]})


def test_parallel_conflict_detects_plus_prefixed_list_indices():
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().set("items.+0", "a"),
            "right": lambda state: Update().set("items.0", "b"),
        },
    )
    with pytest.raises(ValueError, match="Parallel update conflict"):
        pipeline({"items": ["x"]})


@pytest.mark.parametrize(
    ("left_path", "right_path"),
    [
        ("items.0", "items.1"),
        ("items.1", "items.2"),
        ("items.+0", "items.01"),
    ],
)
def test_parallel_list_delete_conflicts_with_writes_in_same_list(left_path, right_path):
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().delete(left_path),
            "right": lambda state: Update().set(right_path, "B"),
        },
    )
    with pytest.raises(ValueError, match="Parallel update conflict"):
        pipeline({"items": ["a", "b", "c"]})


def test_parallel_dict_delta_conflicts_with_update_path():
    pipeline = Inline(
        "[dict_branch, update_branch]",
        {
            "dict_branch": lambda state: {"+0": {"x": 10}},
            "update_branch": lambda state: Update().set("+0.x", 34),
        },
    )
    with pytest.raises(ValueError, match="Parallel update conflict"):
        pipeline({})


def test_parallel_dict_delta_keys_with_dots_are_literal_segments():
    pipeline = Inline(
        "[dict_branch, update_branch]",
        {
            "dict_branch": lambda state: {"d.x": 1},
            "update_branch": lambda state: Update().set("d.x", 2),
        },
    )
    assert pipeline({"d": {}}) == {"d": {"x": 2}, "d.x": 1}

    independent = Inline(
        "[left, right]",
        {
            "left": lambda state: {"d..x": 1},
            "right": lambda state: {"other": 2},
        },
    )
    assert independent({}) == {"d..x": 1, "other": 2}


def test_parallel_dict_numeric_keys_are_not_normalized_as_list_indices():
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().set("d.01", 1),
            "right": lambda state: Update().set("d.1", 2),
        },
    )
    assert pipeline({"d": {}}) == {"d": {"01": 1, "1": 2}}

    deleting = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().delete("d.01"),
            "right": lambda state: Update().set("d.1", 2),
        },
    )
    assert deleting({"d": {"01": 1, "1": 0}}) == {"d": {"1": 2}}

    root_keys = Inline(
        "[dict_branch, update_branch]",
        {
            "dict_branch": lambda state: {"0": {"x": 1}},
            "update_branch": lambda state: Update().set("+0.x", 2),
        },
    )
    assert root_keys({}) == {"0": {"x": 1}, "+0": {"x": 2}}


def test_parallel_list_delete_detects_index_after_container_aware_normalization():
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().delete("items.01"),
            "right": lambda state: Update().set("items.1", "B"),
        },
    )
    with pytest.raises(ValueError, match="Parallel update conflict"):
        pipeline({"items": ["a", "b", "c"]})


def test_parallel_nested_writes_on_distinct_list_items_are_allowed():
    pipeline = Inline(
        "[left, right]",
        {
            "left": lambda state: Update().delete("items.0.meta"),
            "right": lambda state: Update().set("items.1.name", "updated"),
        },
    )
    result = pipeline({"items": [{"meta": 1, "name": "a"}, {"meta": 2, "name": "b"}]})
    assert result == {"items": [{"name": "a"}, {"meta": 2, "name": "updated"}]}


def test_state_validator_checks_initial_state_and_every_dispatch():
    seen = []

    def strict_bool_validator(state):
        seen.append(state)
        if type(state["flag"]) is not bool:
            raise TypeError("`flag` must be a bool")

    def flip(state):
        return {"flag": not state["flag"]}

    pipeline = Inline(
        "flip -> flip",
        {"flip": flip},
        state_validator=strict_bool_validator,
    )
    assert pipeline({"flag": True}) == {"flag": True}
    assert seen == [
        {"flag": True},
        {"flag": False},
        {"flag": True},
    ]

    with pytest.raises(TypeError, match="bool"):
        pipeline({"flag": 1})


@pytest.mark.asyncio
async def test_state_validator_works_in_async_execution():
    seen = []

    def validator(state):
        seen.append(state["count"])

    async def add_one(state):
        return {"count": state.get("count", 0) + 1}

    pipeline = Inline(
        "add_one -> add_one",
        {"add_one": add_one},
        state_validator=validator,
    )
    assert await pipeline.acall({"count": 0}) == {"count": 2}
    assert seen == [0, 1, 2]


def test_state_validator_receives_isolated_snapshot_and_can_return_false():
    def mutating_validator(state):
        state["injected"] = True
        return True

    pipeline = Inline(
        "noop",
        {"noop": lambda state: {"ok": True}},
        state_validator=mutating_validator,
    )
    assert pipeline({}) == {"ok": True}

    rejecting = Inline(
        "noop",
        {"noop": lambda state: {"ok": True}},
        state_validator=lambda state: False,
    )
    with pytest.raises(ValueError, match="failed validation"):
        rejecting({})


def test_state_schema_uses_msgspec_strict_type_validation():
    class WorkflowState(msgspec.Struct, forbid_unknown_fields=True):
        question: str
        approved: bool = False

    def approve(state):
        return {"approved": True}

    pipeline = Inline(
        "approve",
        {"approve": approve},
        state_schema=WorkflowState,
    )
    assert pipeline({"question": "Can we ship?"}) == {
        "question": "Can we ship?",
        "approved": True,
    }

    with pytest.raises(msgspec.ValidationError, match="Expected `bool`"):
        pipeline({"question": "Can we ship?", "approved": 1})

    with pytest.raises(msgspec.ValidationError, match="unknown field"):
        pipeline({"question": "Can we ship?", "extra": True})


def test_state_schema_validates_after_dispatch_and_supports_typed_dict():
    from typing import TypedDict

    class State(TypedDict):
        count: int

    def bad_count(state):
        return {"count": True}

    pipeline = Inline(
        "bad_count",
        {"bad_count": bad_count},
        state_schema=State,
    )
    with pytest.raises(msgspec.ValidationError, match="Expected `int`"):
        pipeline({"count": 0})


def test_state_schema_runs_before_custom_validator():
    class WorkflowState(msgspec.Struct):
        flag: bool

    seen = []

    def validator(state):
        seen.append(state)

    pipeline = Inline(
        "noop",
        {"noop": lambda state: None},
        state_schema=WorkflowState,
        state_validator=validator,
    )
    with pytest.raises(msgspec.ValidationError):
        pipeline({"flag": 1})
    assert seen == []

    assert pipeline({"flag": True}) == {"flag": True}
    assert seen == [{"flag": True}, {"flag": True}]


def test_state_validator_configuration_validation():
    def validator(state):
        return None

    async def async_validator(state):
        return None

    with pytest.raises(TypeError, match="state_validator"):
        Inline("a", {"a": lambda state: None}, state_validator=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="state_schema"):
        Inline("a", {"a": lambda state: None}, state_schema="not-a-msgspec-type")
    with pytest.raises(TypeError, match="state_schema"):
        pipeline = Inline("a", {"a": lambda state: None})
        object.__setattr__(pipeline, "state_schema", "not-a-msgspec-type")
        pipeline()
    with pytest.raises(TypeError, match="synchronous"):
        Inline(
            "a",
            {"a": lambda state: None},
            state_validator=async_validator,  # type: ignore[arg-type]
        )
    pipeline = Inline("a", {"a": lambda state: None}, state_validator=validator)
    object.__setattr__(pipeline, "state_validator", object())
    with pytest.raises(TypeError, match="state_validator"):
        pipeline()


def test_direct_plain_dict_payloads_are_not_reinterpreted_as_inline_state():
    class RecordingClassifier(MockClassifier):
        def __init__(self):
            super().__init__()
            self.last_data = None

        def __call__(self, *, data, **kwargs):
            self.last_data = data
            return super().__call__(data=data, **kwargs)

    model = RecordingClassifier()
    predictor = nn.Predictor(
        name="predictor",
        model=model,
        message_fields={"model_preference": "pref"},
    )
    payload = {"text": "hello", "pref": "x"}
    result = predictor(payload)
    assert result["label"] == "positive"
    assert model.last_data == payload


# ── Named nodes and goto ────────────────────────────────────────────────────


def test_goto_skips_intervening_node():
    modules = {
        "a": lambda state: {"a": 1},
        "b": lambda state: {"b": 2},
        "c": lambda state: {"c": 3},
    }
    expression = "@start: a -> @goto(done)\n@skipped: b\n@done: c"
    result = Inline(expression, modules)()
    assert result == {"a": 1, "c": 3}


def test_goto_cycle_and_condition_routing():
    modules = {
        "init": lambda state: {"counter": 0},
        "increment": lambda state: {"counter": state["counter"] + 1},
        "finish": lambda state: {"done": True},
    }
    expression = (
        "@entry: init -> @goto(loop)\n"
        "@loop: increment -> {counter < 3 ? @goto(loop), @goto(done)}\n"
        "@done: finish"
    )
    result = Inline(expression, modules)()
    assert result == {"counter": 3, "done": True}


def test_goto_from_inside_while_unwinds_loop():
    modules = {
        "increment": lambda state: {"counter": state.get("counter", 0) + 1},
        "done": lambda state: {"finished": True},
    }
    expression = (
        "@entry: @{counter < 10}: increment -> "
        "{counter == 2 ? @goto(finish), @goto(entry)};\n"
        "@finish: done"
    )
    result = Inline(expression, modules)({"counter": 0})
    assert result == {"counter": 2, "finished": True}


def test_goto_transition_limit():
    modules = {
        "increment": lambda state: {"counter": state.get("counter", 0) + 1},
    }
    expression = "@loop: increment -> @goto(loop)"
    pipeline = Inline(expression, modules, max_transitions=5)
    with pytest.raises(RuntimeError, match="transition limit exceeded"):
        pipeline({"counter": 0})


@pytest.mark.asyncio
async def test_async_goto_graph():
    async def a(state):
        return {"a": 1}

    async def b(state):
        return {"b": 2}

    expression = "@start: a -> @goto(done)\n@unused: b\n@done: b"
    result = await Inline(expression, [a, b]).acall()
    assert result == {"a": 1, "b": 2}


@pytest.mark.parametrize(
    ("expression", "match"),
    [
        ("@start: a", None),
        ("@start: a -> @goto(missing)", "Unknown node label"),
        ("@start: a\n@start: b", "Duplicate node label"),
        ("@start: a\n@unused:", "has no steps"),
        ("a\n@start: b", "Unlabeled steps before"),
        ("@goto(start)", "Unknown node label"),
        ("@goto: a", "reserved"),
        ("@start: a\n@start: b", "Duplicate node label"),
    ],
)
def test_goto_parser_errors(expression, match):
    modules = {"a": lambda state: None, "b": lambda state: None}
    if match is None:
        assert Inline(expression, modules)() == {}
    else:
        with pytest.raises(ValueError, match=match):
            Inline(expression, modules)


def test_goto_label_cannot_collide_with_module_name():
    modules = {"a": lambda state: None}
    with pytest.raises(ValueError, match="conflicts with module name"):
        Inline("@a: a", modules)


def test_modules_iterable_auto_names_functions_and_modules():
    def first(state):
        return {"order": state.get("order", "") + "1"}

    class NamedStep(nn.Module):
        def __init__(self):
            super().__init__()
            self.set_name("second")

        def forward(self, state):
            return {"order": state.get("order", "") + "2"}

    result = Inline("first -> second", [first, NamedStep()])()
    assert result["order"] == "12"

    with pytest.raises(ValueError, match="Duplicate module name"):
        Inline("first", [first, first])
