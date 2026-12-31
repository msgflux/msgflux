# OpenAI Chat Completion

The chat architecture is split across two modules:

- `src/msgflux/models/openai_compatible.py` owns the shared runtime used by
  OpenAI-compatible providers.
- `src/msgflux/models/providers/openai.py` contains the concrete OpenAI model
  classes and OpenAI-only capabilities.

`OpenAICompatibleChatCompletion` is the shared runtime, while
`OpenAIChatCompletion` is the concrete OpenAI provider.

The compatible class owns the shared transport lifecycle. The concrete OpenAI
class declares OpenAI-only capabilities, supported API modes, and reasoning
codecs. This is where msgFlux translates the generic `Agent` contract into
either Chat Completions or Responses wire payloads.

That translation is not a thin pass-through. The provider is responsible for:

- building OpenAI request parameters
- adapting msgFlux output contracts to OpenAI constraints
- decoding provider responses into `ModelResponse`
- restoring provider transport payloads back to logical runtime shapes
- enforcing option combinations that should fail early

## Why This Provider Matters

This module is one of the main boundaries between msgFlux runtime semantics and
provider semantics.

Upstream code thinks in terms such as:

- `generation_schema`
- `ToolFlowControl`
- `prefilling`
- `tool_catalog`

The wire API expects either:

- Chat Completions `messages` and `response_format`, or
- Responses `input` items and `text.format`
- `tools`
- `tool_choice`
- provider-specific payload shapes

`OpenAICompatibleChatCompletion` is the reusable adapter boundary.
`OpenAIChatCompletion` enables both `api_mode="chat_completions"` and
`api_mode="responses"` and defaults to Responses. Compatible third-party
providers inherit only the Chat Completions mode unless they explicitly
implement another protocol.

GPT-5.6 Responses can return multiple assistant message items distinguished by
`phase`. The parser selects `final_answer` for normal outputs and `commentary`
for `ToolFlowControl`, avoiding concatenation of independent structured JSON
documents. Each native message remains a distinct history item with its `phase`,
identity, status, and content, so manual replay does not replace it with a
synthetic assistant message. Streaming builds the same item incrementally.
Opaque reasoning items without summary text are reconstructed with an explicit
empty `summary` list before replay.

## Main Flow

The non-streaming path looks like this:

```text
Agent
  -> OpenAICompatibleChatCompletion.__call__(...)
  -> _validate_chat_completion_options(...)
  -> _build_generation_params(...)
  -> _generate(...)
     -> _prepare_generate_kwargs(...)
     -> _execute_model(...)
     -> _process_model_output(...)
  -> ModelResponse
```

The async path mirrors the same structure through `acall(...)` and
`_agenerate(...)`.

## Two Preparation Stages

There are two preparation steps, and they solve different problems.

### 1. `_build_generation_params(...)`

This method dispatches to the envelope builder selected by `api_mode`:

- converts canonical `ChatMessages` inside the Model
- injects `system_prompt`
- keeps `prefilling`
- expands `tool_catalog` into native `tools` and `tool_choice` when present

Chat Completions produces `messages`. Responses produces `input`, flattens
function definitions, and converts the remaining frontend parameters later in
`_adapt_responses_params(...)`.

The messages received here are already the Agent's model-facing projection.
The provider does not add `<task>` wrappers or interpret checkpoint metadata.
If a user item has task context, the Agent has rendered it as `<context>` in a
temporary projection before this boundary; the raw user content remains in the
conversation history. The provider only converts that projection to the
selected wire protocol.

### 2. `_prepare_generate_kwargs(...)`

This is where schema logic becomes provider-specific while the logical schema
remains API-neutral.

It decides how msgFlux output contracts should be exposed to OpenAI.

That includes:

- canonical `generation_schema`
- flow-control metadata carried through `ToolCatalog`
- the OpenAI `response_format`, later mapped to `text.format` for Responses
- transport normalization metadata

This is the method where logical schema and provider schema stop being the same
thing.

## Logical Schema vs Provider Schema

The provider follows the split documented in
[Logical vs Provider Schema](logical-vs-provider-schema.md).

At this layer:

- `generation_schema` is the canonical msgFlux runtime schema
- `transport_generation_schema` is the OpenAI-facing schema metadata

The transport metadata contains two pieces:

- `decoder_schema`
- `normalize`

Conceptually:

```text
generation_schema
  -> maybe lower for OpenAI
  -> response_format
  -> OpenAI returns payload
  -> decode with decoder_schema
  -> normalize transport payload
  -> validate against generation_schema
```

This keeps provider constraints from leaking into the runtime contract.

## Structured Output Branches

`_prepare_generate_kwargs(...)` has two main branches for non-streaming
structured output.

### 1. Plain `generation_schema`

If `generation_schema` is present and is not a `ToolFlowControl`, the provider
derives an OpenAI `response_format` from it.

If necessary, the schema is lowered first. This is where cases such as
`dict[K, V]` become provider-compatible transport shapes.

### 2. `ToolFlowControl`

If `generation_schema` is a `ToolFlowControl`, the provider asks the flow
control whether it wants to override the provider-facing schema.

That happens through:

- `build_provider_response_format(...)`
- `normalize_provider_response(...)`

This is how ReAct can send a provider-specific action schema while still
consuming a normalized runtime shape afterward.

## Response Decoding

For Chat Completions, `_process_completion_model_output(...)` converts the
choice into a `ModelResponse`. For Responses,
`_process_responses_model_output(...)` walks ordered output items and converts
messages, function calls, reasoning summaries, usage, and incomplete status.

The Responses path keeps summaries canonical and stores only provider-only
reasoning state under an identity containing `provider`, `api_mode`, and codec.
It reconstructs the complete native reasoning item only when a later Responses
request uses that same identity.

There are four major result shapes:

- native tool call payloads
- text completions
- structured outputs
- audio outputs

The structured path is the important one for the current architecture.

It does the following:

```text
OpenAI content string
  -> decode transport payload
  -> convert struct to dict when needed
  -> apply transport normalizer
  -> validate against canonical generation_schema
  -> return dotdict payload
```

That last validation step matters. It means the provider does not trust the
transport schema alone. The final runtime object is still checked against the
logical schema expected by msgFlux.

## Tool Calls And Structured Outputs

This provider handles two distinct tool-related modes:

### Native OpenAI Tool Calls

If OpenAI returns `tool_calls`, the provider builds a `ToolCallAggregator` and
returns a `ModelResponse` with `response_type="tool_call"`. The aggregator is a
Model-owned protocol codec: it exposes provider-neutral `ToolIntent` values and
later renders `ToolOutcome` values for the API mode that produced the call.

- Chat Completions renders one assistant tool-call message followed by
  `role="tool"` messages.
- Responses renders `function_call_output` input items.

The loop continues in `Agent`, but provider payload construction does not move
into the Agent or ToolLibrary.

### Structured Tool Loops

If the agent is using a `ToolFlowControl` such as ReAct, the provider does not
rely on native `tool_calls`.

Instead it:

- receives a structured response payload
- decodes it
- normalizes it back to the logical flow shape
- returns that shape to `Agent`

So the provider supports both tool systems, but they are separate branches.

## Early Validation

`_validate_chat_completion_options(...)` exists to reject incompatible
combinations before an OpenAI request is made.

Today that includes:

- `prefilling` + `generation_schema`

The first rule is especially important because `prefilling` appends an
assistant message into the prompt, while `generation_schema` expects the model
to produce a structured payload from the start.

Conceptually:

```text
prefilling
  -> "continue from this assistant text"

generation_schema
  -> "start a strict structured output payload"
```

Those are conflicting instructions in this provider path, so the provider fails
fast instead of sending an ambiguous request.

## Projecting history for native APIs

The shared runtime projects history before preparing an HTTP body.
OpenAI Responses translates system roles to developer roles in their
original positions. Plain dictionaries use a direct lookup. Other mappings
remain supported, and the canonical messages keep their original roles.

The native Anthropic provider can build Messages blocks directly from
privately owned text, turn markers and standard function calls with string
arguments and outputs. It reuses the incremental checks in
[ChatMessages](compaction-and-context-views.md#building-model-requests).
Consecutive calls share an assistant message. Both conversion paths use
the same tool argument parser and tool result builder. An explicit system
prompt takes precedence over the first system message in history.

With the built-in Anthropic codec, assistant reasoning can also take this
path. A separate validation cursor tracks eligible appends without changing
the checks for ChatML or Responses. The codec copies matching thinking and
redacted thinking blocks in order, including signatures. Blocks with only
plain string keys and values need one new dictionary. Nested data and
custom types still use a deep copy. The blocks precede the
next assistant text or tool call, or form a separate assistant message
before a user message or at the end of history. Prompt caching uses the
same message prefix and top-level `cache_control` as the ChatML path.

Other provider state, multimodal parts, compacted views and exposed
histories follow the general ChatML conversion path. Custom projections
and models using the response cache also keep that path so their overrides
and cache keys stay intact. The direct path still builds the complete native
message list for each call. It retains no additional history between calls.

## Uploading large histories

The shared HTTP transport scans `input` or `messages` from newest to oldest,
stopping once content, output or text parts of at least 512 characters each
account for 262,144 characters. For Anthropic blocks the scan also counts
tool result strings and their immediate text parts, thinking text and
signatures, and redacted thinking data. This catches large tool results
even after many shorter turns. For eligible requests it snapshots the JSON
structure and keeps references to immutable long strings. It escapes these
strings in slices to calculate `Content-Length` and again while sending blocks
of up to 64 KiB. The snapshot still grows with the number of items and the
amount of inline data. A large tool result can span many blocks.

The snapshot builder reuses fixed JSON prefixes for standard role/content
messages and text blocks when the keys appear in wire order. It encodes
small, flat objects with short ASCII string keys and values directly into
the current buffer using msgspec. This also covers common tool calls and
results. Long strings remain shared, and nested or extended records retain
the general encoder's ordering, depth and type checks. Only protocol
literals are precomputed. The builder keeps no per-conversation cache.

For a top-level `tools` list, the builder checks the optional native JSON
eligibility guard and encodes that schema subtree as one standard-library JSON
fragment. This preserves the builder's exact float spelling and escapes while
avoiding Python recursion over hundreds of schema objects. Unsupported values,
invalid Unicode, deep trees and environments without the guard fall back to
the general encoder.

The async transport lets other tasks run during sizing and upload. Each HTTP
attempt snapshots the request before yielding during sizing. A steering message accepted
during an upload goes to the run inbox. It can enter a subsequent model call
at an Agent delivery boundary. Retries rebuild the body from the original model
call parameters. Steering leaves those parameters unchanged.

Injected clients, multipart requests, explicit body framing and unsupported
JSON shapes keep the usual HTTPX encoding. To inspect the original request on
a response from a streamed upload, use `response.request.read()` or
`await response.request.aread()`. This explicitly materializes the body.

Run the following offline comparison to check header and body equivalence
and measure median time and peak Python allocations for 2,000 synthetic messages.

```bash
uv run python scripts/benchmark_http_json.py --items 2000 --chars 27000 --rounds 7
```

The benchmark consumes every block and excludes network time, model inference
and history projection. Use `--items 1 --chars 54000000` to isolate a single
long string or `--items 5000 --chars 80` to check the short-message fallback.
Add `--short-tail 100` to simulate a long history followed by short prompts.

## Streaming

The streaming path is intentionally simpler than the structured-output path.

In streaming mode, the selected API adapter:

- creates a `ModelStreamResponse`
- consumes Chat Completions chunks or typed Responses events
- aggregates text, reasoning, and native tool call deltas
- sets response metadata as the stream completes

The shared Chat Completions loop tracks usage, speed and finish reason
directly. Plain deltas skip the full completion metadata builder. Chunks
with annotations or log probabilities and providers with a custom builder
still use it.

### Anthropic Messages

The native adapter sends text, thinking and client tool deltas to the
shared loop immediately using private msgspec structs. Each tool fragment
carries its block index, call ID, function name and partial JSON. The
adapter uses the same structure for calls whose input arrives entirely
in the opening block. The adapter also keeps the
fragments needed for replay. It joins them in batches of 256 so each new
delta avoids copying the preceding text. Thinking blocks include the
signature at block completion. Native text is assembled only when server
tool blocks require ordered replay.

Client tool arguments pass directly to the shared tool accumulator.
The adapter tracks whether it received any nonempty arguments so it can
still emit a call with an empty input. Server tool arguments are assembled
separately and never dispatched as client calls.

## ASCII Diagram

This is the provider's main decision tree:

```text
Agent params
  -> __call__ / acall
  -> validate options
  -> build generation params
  -> prepare generate kwargs
       |
       +--> generation_schema branch
       |      |
       |      +--> lower schema for OpenAI if needed
       |      +--> build response_format
       |
       +--> ToolFlowControl branch
              |
              +--> build_provider_response_format(...)
              +--> keep normalize_provider_response(...)
  -> select api_mode
       |
       +--> ChatAPIAdapter
       |
       +--> chat_completions -> messages / response_format
       |
       +--> responses -> input / text.format
  -> PreparedChatRequest
  -> resolve request credentials
  -> ChatTransport
  -> execute OpenAI request
  -> process completion or Responses output
       |
       +--> tool_calls -> ToolCallAggregator
       |
       +--> text -> plain ModelResponse
       |
       +--> structured
              |
              +--> decode transport payload
              +--> normalize transport payload
              +--> validate against generation_schema
  -> ModelResponse
```

## Relationship To The Rest Of The System

This provider should be read together with:

- [Agent](agent.md)
- [ToolFlowControl](tool-flow-control.md)
- [Logical vs Provider Schema](logical-vs-provider-schema.md)
- [ReAct Provider Schemas](react-provider-schemas.md)

The design line is:

- `Agent` assembles the runtime contract
- `OpenAICompatibleChatCompletion` owns the common frontend and lifecycle
- `ChatAPIAdapter` owns request preparation, endpoint selection, output
  decoding, and streaming for one wire protocol
- `PreparedChatRequest` preserves provider parameters and exposes the expanded HTTP
  body and headers without containing resolved credentials
- `ChatTransport` sends the prepared request; it does not interpret messages
  or provider responses
- `ModelCredentialResolver` resolves one atomic set of request headers and base
  URL immediately before each transport attempt
- `ChatProviderCapabilities` validates provider-wide parameter behavior and
  the declared API modes
- `ChatAPIModeCapabilities` binds each mode to its adapter, reasoning codec,
  context adapter, and hosted-tool behavior
- `ModelProviderHTTPError` preserves status, provider description, categorical
  error fields, and request ID without logging request headers
- `OpenAIChatCompletion` declares OpenAI modes and codecs
- the provider returns normalized output back to the runtime contract

## Why This Shape Matters

Without this adapter layer, provider restrictions would leak into signatures,
generation schemas, flow controls, and tool execution.

These modules keep those concerns localized:

- common lifecycle behavior stays in `models/openai_compatible.py`
- provider-neutral HTTP lifecycle, retries, cancellation, and structured errors
  stay in `models/http_transport.py`
- wire-protocol selection stays behind `ChatAPIAdapter`
- provider and mode capabilities stay in `models/chat_capabilities.py`
- optional token-count and compaction protocol conversion stays in
  `models/chat_context.py`
- `models/chat_transport.py` delegates SSE decoding to `models/sse.py`. Shared
  streams and native Anthropic events use `msgspec` for JSON payloads, with a
  standard-library fallback for compatibility and existing decode errors.
  Anthropic retains its named event framing.
- the standard Chat Completions adapter decodes text, streamed function
  arguments and string reasoning fields directly into internal `msgspec.Struct`
  objects. Each nested schema rejects unknown fields, including extensions
  inside a function. The generic adapter decodes the entire event when it
  carries extensions, structured reasoning, usage or provider errors.
  Custom adapters continue to receive dictionaries.
- the standard Responses adapter uses a strict decoder for text, reasoning,
  reasoning summary and function argument deltas. Events with extensions or
  populated logprobs use the generic adapter. Reasoning and summaries accumulate
  in batches. When both the caller and a tool need the reasoning, they share
  the same final string. Summaries stay separate from tool arguments.
- shared non-chat HTTP lifecycle stays in `models/http_transport.py`
- OpenAI-only capabilities stay in `models/providers/openai.py`
- final runtime validation still points back to msgFlux contracts

That balance is the main reason the newer transport-schema work is sustainable.
