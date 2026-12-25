# Inline

## ✦₊⁺ Overview

`Inline` is a compiled, delta-based workflow orchestrator and a
first-class `nn.Module`. It composes small step functions or `nn.Module`
instances using a compact declarative expression.

- Every step receives an isolated snapshot of a plain Python state dictionary.
- Steps return an [`Update`](update.md) delta, a mapping delta, or `None`.
- Deltas use **replace semantics**; there is no shared mutable `dotdict`.
- Expressions compile to Python once and run through a fast sync/async path.
- An optional SQLite checkpoint store provides crash recovery and time travel.

`Inline` is exported as both `mf.Inline` and `nn.Inline`.

---

## 1. **Quick Start**

```python
import msgflux as mf


def prep(state):
    return mf.Update().set("counter", 0).set("output.agent", "xpto")


def increment(state):
    return {"counter": state["counter"] + 1}


def feat_a(state):
    return {"feat_a": "result_a"}


def feat_b(state):
    return {"feat_b": "result_b"}


def final(state):
    return {"final": "done"}


flux = mf.Inline(
    "prep -> @{counter < 3}: increment; -> [feat_a, feat_b] "
    "-> {output.agent == 'xpto' ? final, feat_b}",
    {
        "prep": prep,
        "increment": increment,
        "feat_a": feat_a,
        "feat_b": feat_b,
        "final": final,
    },
)

state = flux({"input": "hello"})
print(state["counter"])  # 3
print(state["final"])    # "done"
```

`flux(state)` runs synchronously. Use `await flux.acall(state)` for async
execution.

---

## 2. **State and Deltas**

### Modules receive isolated snapshots

Each module receives a snapshot of the current state isolated through a
MessagePack round trip. Mutating the snapshot has no effect on workflow state;
changes must be returned as a delta.

```python
def ignored_mutation(state):
    state["value"] = "lost"
    return {"value": "kept"}

state = mf.Inline("step", {"step": ignored_mutation})({})
print(state["value"])  # "kept"
```

### Returning deltas

| Return value | Behavior |
|--------------|----------|
| `None` | No-op |
| `Update().set("a.b", value)` | Replaces `a.b` and preserves sibling keys |
| `Update().delete("a")` | Removes `a` |
| `{"key": value}` | Replaces top-level `key` without deep-merging |

Plain mapping deltas are a convenient shorthand for top-level replacement.
Use `Update` when a step needs nested paths, deletion, or parallel conflict
checking.

```python
import msgflux as mf

def delta(state):
    return mf.Update().set("outputs.answer", "Paris")

state = mf.Inline("step", {"step": delta})({"outputs": {"confidence": 0.9}})
print(state)
# {"outputs": {"confidence": 0.9, "answer": "Paris"}}
```

State and deltas use a strict MessagePack-native domain: mappings with string
keys, lists, strings, numbers, booleans, bytes, and `None`. Mappings (including
`Message`/`dotdict`) are normalized to plain dictionaries. Unsupported Python
types such as tuples, `msgspec.Struct` values, `Decimal`, `UUID`, sets, and
arbitrary objects are rejected with an error instead of being silently coerced.
Module snapshots use the same MessagePack round trip for durable and
non-durable runs.

### Parallel conflict rule

Parallel modules see the same pre-group state. Their deltas are checked for
overlapping paths before being applied; two modules writing the same key or an
ancestor/descendant path raise a `ValueError`.

```python
def left(state):
    return {"same": 1}

def right(state):
    return {"same": 2}

mf.Inline("[left, right]", {"left": left, "right": right})()
# ValueError: Parallel update conflict between `left` and `right` ...
```

Conflict paths are resolved against the pre-group state: numeric path segments
are normalized only when they traverse a list (`items.01` and `items.1` address
the same slot), while dictionary keys stay literal (`d.01` and `d.1` are
independent). A plain dict delta replaces a whole top-level key, and every key
is one literal segment even when it contains dots: `{"d.x": 1}` sets top-level
key `d.x` and does not conflict with `Update().set("d.x", 2)`, which updates
nested `d["x"]`. Because it replaces the whole key, `{"+0": {"x": 10}}`
conflicts with `Update().set("+0.x", 34)`.

List deletions are conservative: deleting a list element conflicts with any
concurrent write under that list, because removing an item shifts later
indexes. Parallel deltas therefore cannot accidentally write to a different item
after another branch's deletion.

### State validation

Use `state_schema` with any msgspec-supported type to validate workflow state
types. A `msgspec.Struct`, a `TypedDict`, or a type annotation such as
`dict[str, bool]` all work; validation runs through
`msgspec.convert(state, type=state_schema, strict=True)` on the initial state
and after every dispatch step, and validates a supplied initial state again
before reusing a durable run. State remains a plain dictionary; the converted
schema value is only used for validation.

```python
import msgspec


class WorkflowState(msgspec.Struct, forbid_unknown_fields=True):
    question: str
    approved: bool = False


def approve(state):
    return {"approved": True}


flux = mf.Inline(
    "approve",
    {"approve": approve},
    state_schema=WorkflowState,
)
flux({"question": "Can we ship?"})
# returns {"question": "Can we ship?", "approved": True}

flux({"question": "Can we ship?", "approved": 1})
# msgspec.ValidationError: Expected `bool`, got `int` - at `$.approved`
```

Strict mode rejects bool/int mixing (`1` is not accepted for a `bool` field and
`True` is not accepted for an `int` field). Required `Struct` fields must be
present; unknown fields are ignored by msgspec unless the struct sets
`forbid_unknown_fields=True` (as in the example).

For custom invariants beyond type checking, pass a synchronous `state_validator`
callable. It receives an isolated snapshot after schema validation, and may
raise an exception or return `False` to reject the state. Schema and validator
failures both apply to initial state, dispatch results, and fork overrides.
Initial-state validation happens before a durable run row is created; a failure
after a dispatch marks the run `failed` and does not checkpoint the invalid
state.

Initial-state comparison on resume is type-sensitive: `True` and `1` are
different even without `state_schema`. A supplied state is validated against
`state_schema` before replay reuse, so an invalid replay input is rejected
instead of silently returning the stored result.

---

## 3. **DSL Syntax**

| Pattern | Description | Example |
|---------|-------------|---------|
| `->` | Sequential | `"a -> b -> c"` |
| `[…]` | Parallel | `"[b, c]"` |
| `{cond ? a}` | Conditional | `"{score > 0.9 ? accept}"` |
| `{cond ? a, b}` | If/else | `"{is_vip == true ? vip, standard}"` |
| `{c1 ? a, c2 ? b, c}` | Multi-branch | `"{score > 90 ? a, score > 50 ? b, c}"` |
| `@{cond}: body;` | While loop | `"@{retries < 3}: fetch;"` |

Conditional branches and loop bodies can contain nested pipelines and other
constructs. The last item without `?` is the default branch. `_ ? branch` is an
explicit wildcard default.

Step names come from the explicit mapping keys, or are inferred automatically
when `modules` is passed as an iterable (`function.__name__` for functions,
`.name` / `get_module_name()` for `nn.Module` instances). Duplicate inferred
names raise an error.

### Named nodes and `@goto`

For workflows that need jumps — retries, routing across named stages, or
cycles — the expression can define named nodes with `@label:` and transfer
control with `@goto(label)`:

```python
import msgflux as mf

workflow = """
@triage_node: classify -> {outputs.triage.department == 'billing' ? @goto(billing_node), @goto(general_node)}
@billing_node: bill -> @goto(review_node)
@general_node: answer -> @goto(review_node)
@review_node: review_step -> {outputs.review.approved == true ? @goto(done_node), @goto(triage_node)}
@done_node: publish
"""

flux = mf.Inline(workflow, modules, max_transitions=20)
state = flux({"question": "Why was I charged twice?"})
```

- The first defined node is the entry node.
- Nodes do **not** fall through to the next definition after finishing; use an
  explicit `@goto(label)` to continue to another node.
- `@goto` can appear in conditional branches and loop bodies; jumping unwinds
  any active structured loop in the current node.
- Node labels live in a separate namespace and cannot collide with module names.
  `goto` is reserved.
- `max_transitions` bounds total node entries (default `1000`) and raises a
  `RuntimeError` when a node cycle exceeds it.
- Because transitions are determined by state and control flow, checkpoint
  replay and time-travel forks continue to work: changing state at a fork can
  route to a different node.

---

## 4. **Conditions**

A condition compares a state path with a literal using `==`, `!=`, `<`, `>`,
`<=`, `>=`, or tests presence with `is None` / `is not None`.

```text
confidence > 0.8
user.profile.age >= 18
value is None
```

Combine conditions with `!` (NOT), `&` (AND), and `||` (OR), using parentheses
for grouping:

```python
flux = mf.Inline(
    "prep -> {(output.score > 8 & active == true) || !ready ? a, b}",
    modules,
)
```

- Missing paths resolve to `None`.
- Unquoted `true` / `false`, numbers, and quoted strings are parsed as typed
  literals.
- String values matching booleans or numbers are coerced for comparison.
- `is` and `is not` only support `None` / `null`.

---

## 5. **Sync and Async**

```python
state = flux({"question": "Why is the sky blue?"})
state = await flux.acall({"question": "Why is the sky blue?"})
```

- Async execution supports sync functions, async functions, and `nn.Module`
  instances (through `acall`).
- Sync execution calls modules through their synchronous interface; if a
  step returns a coroutine, use `acall`.
- Parallel async steps run concurrently.
- While loops are protected by `max_iterations` (default `1000`):

```python
flux = mf.Inline(
    "@{counter < 10000}: increment;",
    {"increment": increment},
    max_iterations=5,
)
```

---

## 6. **Using `Inline` as an `nn.Module`**

`Inline` is an `nn.Module`, so hooks, telemetry, child modules, and
`state_dict()` work as usual. `nn.Module` step instances are registered under
`steps`; plain functions remain callable steps.

```python
import msgflux as mf
from msgflux import nn


class Helper(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.register_buffer("factor", factor)

    def forward(self, state):
        return {"result": state["value"] * self.factor}


flux = mf.Inline("apply", {"apply": Helper(2)})
print(flux.state_dict())  # includes steps.apply.factor
```

### Workflow definition as a Parameter

A workflow expression can live in an `nn.Parameter`, enabling declarative
workflow modules and future optimization of the definition:

```python
import msgflux as mf
from msgflux import nn


class Workflow(nn.Module):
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
```

`Inline` reads `Parameter.data` at call time and recompiles when it changes, so
`load_state_dict()` or optimizer updates to the parameter are picked up
automatically.

### Built-in modules and `response_mode`

Built-in modules can work directly in an Inline workflow when configured with
`message_fields` for input paths and `response_mode="<path>:"` to return an
`Update`:

```python
import msgflux as mf
from msgflux import nn


class Answerer(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    message_fields = {"task": "question"}
    response_mode = "outputs.answer:"


class Analyst(nn.Predictor):
    model = mf.Model.text_classifier("vllm/sentiment-model")
    message_fields = {"task": "outputs.answer"}
    response_mode = "outputs.sentiment:"


flux = mf.Inline(
    "answer -> analyze",
    {"answer": Answerer(), "analyze": Analyst()},
)
state = flux({"question": "Is this release ready?"})
print(state["outputs"]["sentiment"])
```

A plain dictionary is treated as a state envelope when `message_fields` are
configured, so path extraction works without `Message` or `dotdict`.

---

## 7. **Multi-Agent Workflows**

### Support triage with routing, parallel review, and escalation

This example combines structured triage, conditional routing, parallel review
agents, and a final policy gate. Every agent reads from state paths via
`message_fields` and returns an `Update` through `response_mode="<path>:"`.

```python
from typing import Literal

import msgflux as mf
from msgflux import nn


class Triage(mf.Signature):
    """Classify a customer support request."""

    question: str = mf.InputField(desc="The customer's request")
    department: Literal["billing", "technical", "account"] = mf.OutputField()
    urgency: int = mf.OutputField(desc="1 (low) to 5 (critical)")
    summary: str = mf.OutputField(desc="One-sentence request summary")


class TriageAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Triage
    message_fields = {"task": {"question": "question"}}
    response_mode = "outputs.triage:"


class Resolution(mf.Signature):
    """Draft a concise customer-facing resolution."""

    question: str = mf.InputField()
    urgency: int = mf.InputField()
    summary: str = mf.InputField()
    answer: str = mf.OutputField()
    confidence: float = mf.OutputField(desc="Confidence from 0 to 1")


RESOLVER_FIELDS = {
    "task": {
        "question": "question",
        "urgency": "outputs.triage.urgency",
        "summary": "outputs.triage.summary",
    }
}


class BillingAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Resolve billing issues using policy-compliant steps."
    signature = Resolution
    message_fields = RESOLVER_FIELDS
    response_mode = "outputs.resolution:"


class TechnicalAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Resolve technical issues with concrete troubleshooting steps."
    signature = Resolution
    message_fields = RESOLVER_FIELDS
    response_mode = "outputs.resolution:"


class AccountAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Resolve account, access, and profile questions."
    signature = Resolution
    message_fields = RESOLVER_FIELDS
    response_mode = "outputs.resolution:"


class PolicyCheck(mf.Signature):
    """Check whether a reply follows company policy."""

    question: str = mf.InputField()
    answer: str = mf.InputField()
    allowed: bool = mf.OutputField()
    risk: str = mf.OutputField(desc="Risk note or 'none'")


class PolicyAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = PolicyCheck
    message_fields = {
        "task": {
            "question": "question",
            "answer": "outputs.resolution.answer",
        }
    }
    response_mode = "outputs.policy:"


class ToneCheck(mf.Signature):
    """Rate clarity and empathy of a support reply."""

    answer: str = mf.InputField()
    score: int = mf.OutputField(desc="Tone score from 1 to 5")


class ToneAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = ToneCheck
    message_fields = {"task": {"answer": "outputs.resolution.answer"}}
    response_mode = "outputs.tone:"


class Review(mf.Signature):
    """Decide whether a support reply is ready to send."""

    question: str = mf.InputField()
    answer: str = mf.InputField()
    policy_risk: str = mf.InputField()
    tone_score: int = mf.InputField()
    approved: bool = mf.OutputField()
    feedback: str = mf.OutputField()


class ReviewAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Review
    message_fields = {
        "task": {
            "question": "question",
            "answer": "outputs.resolution.answer",
            "policy_risk": "outputs.policy.risk",
            "tone_score": "outputs.tone.score",
        }
    }
    response_mode = "outputs.review:"


def publish_reply(state):
    return (
        mf.Update()
        .set("status", "published")
        .set("outputs.final", state["outputs"]["resolution"]["answer"])
    )


def escalate_ticket(state):
    return (
        mf.Update()
        .set("status", "escalated")
        .set(
            "outputs.escalation",
            {
                "question": state["question"],
                "feedback": state["outputs"]["review"]["feedback"],
            },
        )
    )


support_expression = (
    "triage"
    " -> {outputs.triage.department == 'billing' ? billing,"
    " outputs.triage.department == 'technical' ? technical,"
    " account}"
    " -> [policy, tone]"
    " -> review"
    " -> {outputs.review.approved == true"
    " & outputs.policy.allowed == true ? publish, escalate}"
)

support_modules = {
    "triage": TriageAgent(),
    "billing": BillingAgent(),
    "technical": TechnicalAgent(),
    "account": AccountAgent(),
    "policy": PolicyAgent(),
    "tone": ToneAgent(),
    "review": ReviewAgent(),
    "publish": publish_reply,
    "escalate": escalate_ticket,
}

support_flux = mf.Inline(support_expression, support_modules)

state = support_flux(
    {"question": "I was charged twice for the same order. Can you refund it?"}
)
print(state["outputs"]["triage"]["department"])  # "billing"
print(state["outputs"]["resolution"]["answer"])
print(state["status"])  # "published" or "escalated"
```

What happens:

1. `triage` classifies the ticket into structured `department`, `urgency`, and
   `summary` fields.
2. The conditional routes to exactly one resolver agent (`billing`,
   `technical`, or `account`) that writes `outputs.resolution`.
3. `policy` and `tone` run in parallel; both read the resolution snapshot and
   write disjoint paths, so no conflict occurs.
4. `review` combines triage, resolution, policy, and tone outputs into a final
   approval decision.
5. The final conditional uses both `approved` and `allowed`; the selected step
   returns an `Update` for the ticket status.

### Research report with parallel specialists and a revision loop

This workflow uses a planner, three parallel specialist agents, a writer, a
critic, and a reviser in a bounded improvement loop.

```python
class Plan(mf.Signature):
    """Break a research question into focused investigation tracks."""

    question: str = mf.InputField()
    market_focus: str = mf.OutputField()
    technical_focus: str = mf.OutputField()
    risk_focus: str = mf.OutputField()


class PlannerAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Plan
    message_fields = {"task": {"question": "question"}}
    response_mode = "outputs.plan:"


class Finding(mf.Signature):
    """Produce concise findings for one research track."""

    question: str = mf.InputField()
    focus: str = mf.InputField()
    findings: str = mf.OutputField()


class MarketAnalyst(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Analyze market size, customers, and competitors."
    signature = Finding
    message_fields = {
        "task": {
            "question": "question",
            "focus": "outputs.plan.market_focus",
        }
    }
    response_mode = "outputs.market:"


class TechnicalAnalyst(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Analyze feasibility, architecture, and key technical risks."
    signature = Finding
    message_fields = {
        "task": {
            "question": "question",
            "focus": "outputs.plan.technical_focus",
        }
    }
    response_mode = "outputs.technical:"


class RiskAnalyst(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Analyze regulatory, operational, and financial risks."
    signature = Finding
    message_fields = {
        "task": {
            "question": "question",
            "focus": "outputs.plan.risk_focus",
        }
    }
    response_mode = "outputs.risk:"


class Report(mf.Signature):
    """Write a balanced research report from specialist findings."""

    question: str = mf.InputField()
    market: str = mf.InputField()
    technical: str = mf.InputField()
    risk: str = mf.InputField()
    report: str = mf.OutputField()


class WriterAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Report
    message_fields = {
        "task": {
            "question": "question",
            "market": "outputs.market.findings",
            "technical": "outputs.technical.findings",
            "risk": "outputs.risk.findings",
        }
    }
    response_mode = "outputs.draft:"


class Critique(mf.Signature):
    """Score a draft and give actionable revision feedback."""

    question: str = mf.InputField()
    report: str = mf.InputField()
    score: float = mf.OutputField(desc="Quality score from 0 to 1")
    feedback: str = mf.OutputField()


class CriticAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Critique
    message_fields = {
        "task": {
            "question": "question",
            "report": "outputs.draft.report",
        }
    }
    response_mode = "outputs.review:"


class Revise(mf.Signature):
    """Rewrite a draft using critic feedback."""

    question: str = mf.InputField()
    draft: str = mf.InputField()
    feedback: str = mf.InputField()
    report: str = mf.OutputField()


class ReviserAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    signature = Revise
    message_fields = {
        "task": {
            "question": "question",
            "draft": "outputs.draft.report",
            "feedback": "outputs.review.feedback",
        }
    }
    response_mode = "outputs.draft:"


def count_revision(state):
    return {"revisions": state.get("revisions", 0) + 1}


def finalize_report(state):
    return (
        mf.Update()
        .set("status", "ready")
        .set("final_report", state["outputs"]["draft"]["report"])
    )


def request_human_review(state):
    return (
        mf.Update()
        .set("status", "needs_review")
        .set(
            "outputs.review_request",
            {"feedback": state["outputs"]["review"]["feedback"]},
        )
    )


research_expression = (
    "plan"
    " -> [market, technical, risk]"
    " -> write"
    " -> review"
    " -> @{outputs.review.score < 0.8 & revisions < 3}:"
    " revise -> count_revision -> review;"
    " -> {outputs.review.score >= 0.8 ? finalize, request_human_review}"
)

research_modules = {
    "plan": PlannerAgent(),
    "market": MarketAnalyst(),
    "technical": TechnicalAnalyst(),
    "risk": RiskAnalyst(),
    "write": WriterAgent(),
    "review": CriticAgent(),
    "revise": ReviserAgent(),
    "count_revision": count_revision,
    "finalize": finalize_report,
    "request_human_review": request_human_review,
}

research_flux = mf.Inline(research_expression, research_modules)
state = research_flux(
    {
        "question": "Should we launch a battery-powered espresso maker for remote workers?",
        "revisions": 0,
    }
)
print(state["status"])  # "ready" or "needs_review"
```

What happens:

1. `plan` creates three focus areas in `outputs.plan`.
2. The parallel `[market, technical, risk]` group runs three specialist agents
   concurrently; each reads the same state snapshot and writes a distinct path.
3. `write` composes findings into `outputs.draft`.
4. `review` scores the draft and stores feedback in `outputs.review`.
5. The while loop runs while the score is below `0.8` and `revisions < 3`,
   revisiting the draft and incrementing the revision counter.
6. The final conditional either finalizes the report or requests human review.

Use `await research_flux.acall(...)` to run the same multi-agent workflow
asynchronously, including concurrent specialist agents.

### Reordering execution by updating the definition

Because the workflow definition lives in an `nn.Parameter`, changing execution
order requires no Python control-flow changes and no new agent classes. This
example reuses the same `SummarizerAgent` and `TranslatorAgent` in two orders;
each agent reads and replaces `working_text`.

```python
class SummarizerAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Summarize the working text in one concise paragraph."
    message_fields = {"task": "working_text"}
    response_mode = "working_text:"


class TranslatorAgent(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-6-luna")
    system_prompt = "Translate the working text between English and Portuguese."
    message_fields = {"task": "working_text"}
    response_mode = "working_text:"


class TextPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.flux = nn.Parameter("summarize -> translate", "workflow")
        self.pipe = mf.Inline(
            self.flux,
            {
                "summarize": SummarizerAgent(),
                "translate": TranslatorAgent(),
            },
        )

    def forward(self, state):
        return self.pipe(state)


pipeline = TextPipeline()

# Original order: summarize first, then translate the summary.
state = pipeline({"working_text": "A long product announcement in English..."})
print(state["working_text"])  # summary translated to Portuguese

# Change ONLY the workflow definition; both agents stay identical.
pipeline.load_state_dict({"flux": "translate -> summarize"})
state = pipeline({"working_text": "A long product announcement in English..."})
print(state["working_text"])  # Portuguese summary of the translation
```

`Inline` reads `Parameter.data` at call time and recompiles when the expression
changes. For durable runs, a changed definition is a new graph and should use a
new `run_id`; the checkpoint store rejects resuming an existing run with a
different definition hash.

---

## 8. **Durable Checkpoints**

Use `InlineCheckpointStore` to persist module results, checkpoints, and run
status in SQLite. Reusing the support workflow from the previous section:

```python
store = mf.InlineCheckpointStore(".msgflux/inline.sqlite3")

durable_support = mf.Inline(
    support_expression,
    support_modules,
    checkpointer=store,
    namespace="support",
    session_id="user-42",
    run_id="ticket-1042",
)

state = durable_support(
    {"question": "I was charged twice for the same order. Can you refund it?"}
)
```

What is stored:

- Run metadata: namespace, session, definition hash, initial state, status,
  result/error.
- Per-module journal deltas for deterministic replay.
- A checkpoint state snapshot after every completed dispatch step.

Checkpoints are committed per dispatch — a single module or a whole parallel
group. If one branch of a parallel group succeeds and another fails, no journal
delta or checkpoint from that group is persisted; retrying the run executes all
branches in the group again. Keep parallel branches idempotent, or isolate
side effects, when retries matter.

`InlineCheckpointStore` uses SQLite WAL mode with `synchronous="FULL"` by
default for OS-crash durability. Pass `synchronous="NORMAL"` when lower commit
latency matters more than surviving an OS-level crash; process-crash recovery
and time travel still work through the WAL.

### Crash recovery

If a step fails, the run is marked `failed` and completed steps stay
checkpointed. Calling the same `run_id` with the same initial state resumes from
the last completed dispatch; completed module results are replayed from the
journal instead of being executed again:

```python
try:
    state = durable_support({"question": "I was charged twice for the same order."})
except RuntimeError:
    pass

# Re-run after fixing the failure: completed agents are replayed from the journal.
state = durable_support({"question": "I was charged twice for the same order."})
```

A completed run returns its stored result for the same `run_id` without
re-executing modules. Reusing a `run_id` with a different expression or
different initial state raises `ValueError`. Pass `state=None` when resuming a
run to use its stored initial state.

### Concurrent calls and leases

Each non-completed durable run has a single-writer lease acquired atomically in
SQLite before any module executes. A concurrent call using the same `run_id`
raises `mf.InlineRunBusyError` without executing modules or overwriting the
active run's result. Failed runs and runs whose lease expired can be reclaimed
and resumed from the journal.

Leases default to 300 seconds and are renewed on each checkpoint commit. Configure
the duration with `lease_seconds=...` on `Inline`. While a run executes, a
background heartbeat also renews the lease every third of `lease_seconds`, so a
long-running step keeps its lease while its process is alive. Completed runs
return their stored result without taking a lease.

If a process crashes, is suspended, or stalls beyond `lease_seconds`, another
caller can reclaim the run. SQLite writes are fenced by the lease owner, so a
stale caller cannot overwrite persisted state, but external side effects are not
part of that transaction. Keep external effects idempotent or fence them with
your own idempotency key when retries are possible.

---

## 9. **Time Travel**

Every checkpoint revision can be inspected or branched into a new run. Revision
`0` refers to the initial state.

```python
checkpoints = store.list_checkpoints("ticket-1042")
for item in checkpoints:
    print(item.revision, item.modules)
# 1 ('triage',)
# 2 ('billing',)
# 3 ('policy', 'tone')
# 4 ('review',)
# 5 ('publish',) or ('escalate',)

past_state = store.get_checkpoint("ticket-1042", 4)
```

### Branch from a checkpoint

`fork_run()` copies the journal and checkpoints up to a chosen revision into a
new run. Re-running the new run replays the prefix from cache and executes only
the steps after the fork point. A forked run keeps its source namespace/session,
so pass the same `namespace` and `session_id` when resuming it:

```python
# Branch after the resolution step, before policy/tone review.
store.fork_run("ticket-1042", 2, "ticket-1042-branch")

branch = mf.Inline(
    support_expression,
    support_modules,
    checkpointer=store,
    namespace="support",
    session_id="user-42",
    run_id="ticket-1042-branch",
)
branch_result = branch()  # replays triage + billing, re-runs review steps
```

### Override state at the fork point

Pass `state=` to replace the state at the fork revision. The dispatch at that
revision is skipped and subsequent control flow uses the overridden state:

```python
# Override the review at revision 4 to see what the pipeline would do if the
# reviewer had approved the reply despite the original decision.
past = store.get_checkpoint("ticket-1042", 4)
what_if_state = {
    **past,
    "outputs": {
        **past["outputs"],
        "review": {"approved": True, "feedback": "manual time-travel override"},
    },
}
store.fork_run(
    "ticket-1042",
    4,
    "ticket-1042-what-if",
    state=what_if_state,
)

what_if = mf.Inline(
    support_expression,
    support_modules,
    checkpointer=store,
    namespace="support",
    session_id="user-42",
    run_id="ticket-1042-what-if",
)
what_if()
```

`fork_run(..., revision=0, state=...)` replaces the initial state for the new
run. Forked runs record `parent_run_id` and `fork_revision` metadata and can be
listed with `store.list_runs()`.

---

## 10. **Error Handling**

- Module failures raise `RuntimeError` including the step name.
- Parallel failures wait for all branches and report every failure together.
- Parallel delta conflicts raise `ValueError` before state is modified,
  including list deletions that overlap concurrent writes in the same list.
- Concurrent calls sharing a durable `run_id` raise `mf.InlineRunBusyError`.
- `state_schema` failures raise `msgspec.ValidationError`.
- `state_validator` exceptions propagate; returning `False` raises `ValueError`.
- Reusing a `run_id` with a different initial state, including type-only
  differences such as `True` vs `1`, raises `ValueError`.
- While loops exceeding `max_iterations` raise `RuntimeError`.
- Node graphs exceeding `max_transitions` raise `RuntimeError`.
- Syntax and definition errors are reported eagerly when `Inline` is created.

---

## 11. **DSL Grammar**

```
program      ::= pipeline | node (NEWLINE node)*
node         ::= "@" IDENTIFIER ":" pipeline
pipeline     ::= step ("->" step)*
step         ::= module | parallel | conditional | while_loop | goto
goto         ::= "@goto(" IDENTIFIER ")"
module       ::= IDENTIFIER
parallel     ::= "[" module ("," module)* "]"
conditional  ::= "{" branch ("," branch)* "}"
branch       ::= logical_expr "?" pipeline
default      ::= pipeline
while_loop   ::= "@{" logical_expr "}:" pipeline ";"
logical_expr ::= logical_or
logical_or   ::= logical_and ("||" logical_and)*
logical_and  ::= logical_not ("&" logical_not)*
logical_not  ::= "!" logical_not | primary
primary      ::= "(" logical_expr ")" | comparison
comparison   ::= key_path operator value
               | key_path "is" "None"
               | key_path "is" "not" "None"
key_path     ::= IDENTIFIER ("." IDENTIFIER)*
operator     ::= "==" | "!=" | "<" | ">" | "<=" | ">="
```
