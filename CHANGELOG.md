# Changelog

## [1.0.0rc9] - 2026-12-25

Ninth release candidate, exposing a reusable manifest service builder for
non-HTTP transports.

### AgentService
- Add `build_manifest_service(config_path, runtime_dir, cwd)` to
  `msgflux.runtime.service.local`, reusing manifest coding/account/extension
  composition without HTTP listeners, discovery records, or locks, and securing
  the runtime directory as owner-only. Used by the new `msgflux-acp` package
  (#501).

## [1.0.0rc8] - 2026-12-24

Eighth release candidate, adding per-route authentication policies for service
extensions.

### AgentService
- Add `Router.route(..., auth=policy)` with explicit `identity: AuthIdentity`
  injection, the `RouteAuth` protocol, and `PUBLIC_ROUTE_AUTH` for explicit
  public routes. Native AgentService routes continue to use the host bearer
  token while extension routes authenticate independently before body/query
  decoding (#493).
- Reject identity path-parameter collisions, positional-only injection
  signatures, and identity injection on public routes at registration. Reserve
  query names only for active injections so typed handlers keep using
  `query_string` without `raw_query=True`, and reject duplicate `Authorization`
  headers before invoking custom route policies (#496).

## [1.0.0rc7] - 2026-12-24

Seventh release candidate, adding explicit raw query access for service
extension routes.

### AgentService
- Add opt-in `Router.route(..., raw_query=True)` with `query_string: bytes`
  handlers and public `parse_query_pairs()` preserving duplicates while
  enforcing the 64-field query limit (#490).

## [1.0.0rc6] - 2026-12-23

Sixth release candidate, publishing the AgentService extension API and
explicit prompt run IDs from `1.0.0rc5` after the release workflow trigger.

### AgentService
- Optional service extensions via the `msgflux.service_extensions` entry
  point, with custom HTTP responses and startup/cancellation cleanup (#477).
- Explicit prompt `run_id` support and lightweight run existence checks (#476).

## [1.0.0rc5] - 2026-12-23

Fifth release candidate, including the optional AgentService extension API and
explicit prompt run IDs.

### AgentService
- Add optional service extensions discovered through the
  `msgflux.service_extensions` entry point, with custom HTTP responses and
  startup/cancellation cleanup (#477).
- Allow explicit `run_id` in prompt admission and lightweight run existence
  checks (#476).
- Include the service, checkpoint, provider, streaming and workspace
  improvements merged since `1.0.0rc4`.

## [1.0.0rc4] - 2026-11-02

Fourth release candidate, focused on durable long-running agents, memory and
checkpoint efficiency, native providers, and CLI coordination.

### Coding CLI And AgentService
- Bind an explicit --model or the resolved model default to each new coding
  thread; preserve the selection on restart and report it in admission and
  thread listings (#360).
- Atomically route thread steering to a live worker or admit a new prompt for an
  idle thread, while preserving recovery and ownership guards (#359).
- Read prompts from UTF-8 files or stdin with --prompt-file; bound result
  observation with --wait-timeout without interrupting execution (#359).
- Inspect bounded process-local run activity and pending interruption evidence
  without loading the Agent or checkpoint history (#359).
- Use native httpx2 SSE and negotiated response compression by default with the
  service extra; reduce snapshot copies and watcher retention (#356, #358).
- Reconcile proven local command termination and background recovery without
  treating uncertain external effects as safe to replay (#357).

### Providers And Workspace Tools
- Add native Anthropic Messages support, tool search, checkpoint-backed
  continuation, and streamed tool-call deduplication (#339, #342).
- Add the native Gemini Interactions provider (#340).
- Add OpenCode Go Chat Completions, Responses and Anthropic routing, plus the
  separate OpenCode Zen provider (#343, #344).
- Support multiple exact edits to one file, explicit replace-all, and PEP 604
  union types in tool schemas (#338, #341).

### Agents, Retrievers And Configuration
- Add explorer and builder coding presets with separate tool/permission sets;
  use direct HTTP integrations for web search and web fetch retrievers (#351).
- Simplify builtin agent configuration to one preset selector and standardize
  usage_guidance (#352, #354).
- Send concise parent messages through ordinary in-process subagent tool
  composition (#353). CLI-linked parent/child threads remain a separate change.
- Support MCP 2026-07-28 with legacy fallback, coordinated client lifecycle and
  authentication refresh, and bounded unused stderr (#194, #294, #295, #298).

### Durability, Long Threads And Memory
- Reduce long-thread history copies and checkpoint serialization costs; share
  manifest segments across retained runs and recover checkpoint suffixes
  (#345, #346, #347).
- Append checkpoints incrementally within a run, simplify garbage collection,
  and share SQLite resources across durable Agents (#348, #349, #350).
- Preserve durable outcomes, failure causes, collected tool results, and
  cancellation evidence across stream and cleanup failures.
- Strengthen SQLite snapshot/transaction boundaries, nested extension isolation,
  tool-filter enforcement, task-control thread visibility, late control delivery,
  and accepted steering continuation.
- Preserve falsy and structured task/tool results, native command receipts, and
  model reasoning configuration across durable history and recovery.

### Dependencies And Migration
- Remove the obsolete openai installation extra; provider HTTP clients no longer
  require the OpenAI SDK (#355). Use the coding and service extras for the harness.
- Require the host to load project dotenv files explicitly; automatic project
  dotenv loading is no longer assumed. Honor documented uppercase settings and
  keep service bearer credentials off ambient proxies (#277, #287, #304).
- Create SQLite files privately, escape terminal controls in listings, and
  harden parser/skill/MCP resource handling.
- Remove database integrations and relocate private root internals (#289, #290).
  Applications using removed database integrations must supply their own clients.

### Validation And Installation
- CI covers Python 3.11 through 3.14, including independent-process durability,
  recovery, and deterministic CLI/service tests.
- Install the published pre-release with:

~~~bash
uv tool install --force --python 3.13 'msgflux[coding,service]==1.0.0rc4'
~~~

Cancellation remains cooperative: an interruption request is not confirmation
that a worker or external command has stopped. Recovery of uncertain effects
continues to require an explicit trusted-host decision.


## [1.0.0rc3] - 2026-10-17

Third release candidate for Coding and AgentService.

### Coding CLI And Service Operation
- Observe and steer an existing thread from independent CLI processes (#251).
- Detach prompt admission and always expose thread/request/run identities (#252).
- Retrieve current thread or explicit run status and final answer from the CLI and HTTP
  API, with optional waiting (#253).
- Inspect the running server's loaded HTTP policy, distinct from configuration edits
  pending restart (#260).

### Agent Extensions
- Discover installed extension packages and select/configure them per agent (#255).
- Add or remove extension selections from the CLI with constructor options and
  independent aliases, preserving service TOML formatting and atomic publication (#256).

### Durability And Context
- Safely recover pending approvals after a local daemon restart without bypassing review
  or replaying uncertain effects automatically (#254).
- Compact eligible paused/failed checkpoint-backed threads from the SDK or HTTP API;
  preserve pending approvals and support the native Codex subscription compaction flow
  (#257).

### Browser Access And Observability
- Configure explicit browser origins or a standalone '*' wildcard; bearer authorization
  remains required (#258).
- Manage CORS origins through `msgflux config cors ls/add/remove`; edited policies take
  effect after restart (#260).
- Instrument authenticated HTTP/SSE requests using the existing OpenTelemetry providers
  (#258).
- Link detached execution attempts to their scheduling requests, with model/tool
  ancestry and durable identity/outcome attributes (#259).

### Validation And Installation
- Real Codex subscription checks with concurrent threads, approval pause/resume,
  observer disconnection, a TCP service and an OpenTelemetry Collector.
- Fresh wheel installation with [coding,service], detached admission/result retrieval,
  graceful restart, same-thread history continuity and final shutdown cleanup.
- Install with `uv tool install 'msgflux[coding,service]==1.0.0rc3'` after publication.
- Python 3.11+; no change to explicit host reconciliation for uncertain external
  effects.

## [1.0.0rc2] - 2026-10-15

Second release candidate for Coding and AgentService.

### Service Operation
- Added service inspection and stop commands, thread interruption, stop and
  resume commands, and run inspection (#242).
- Added agent activity listing, effective agent configuration inspection, and
  service configuration validation (#243, #244).

### Durability And Diagnostics
- Preserve non-authentication Codex HTTP errors and their diagnostics (#245).
- Preserve interrupted status and cancellation reasons for aborted background
  tasks instead of reporting them as failed (#247).
- Preserve structured task results, including workspace execution results,
  when persisting and reopening SQLite task stores (#248).
- Preserve partial assistant text and commentary when provider streams fail,
  including failed-run history, without executing incomplete tool calls (#249).
- Added controlled integration coverage for interrupted provider streams,
  checkpoint write failures, receipt write failures, thread isolation, and
  duplicate-request safety (#249).
- Extended live service stress tests to use saved accounts (#246).

### Installation
- Renamed the workspace tool extra to `coding` and validated installed-package
  Coding and AgentService workflows (#245).
- Install with `pip install "msgflux[coding,service]==1.0.0rc2"` or
  `uv tool install "msgflux[coding,service]==1.0.0rc2"`.
- Requires Python 3.11 or newer; CI covers Python 3.11 through 3.14.
- Recovery of uncertain external effects still requires an explicit trusted-host
  decision. This release does not introduce automatic replay or exactly-once
  guarantees for external operations.

## [1.0.0rc1] - 2026-10-14

First release candidate for the 1.0 API, focused on Coding and AgentService.

### Coding And AgentService
- Added `CodingSession`, a coding harness with provider-aware workspace tools,
  configurable agents and subagents, reasoning settings, and a default system prompt.
- Added `AgentService` with durable prompt admission, per-thread workspace and
  account bindings, recorded results, approvals, and explicit recovery.
- Added the optional HTTP/SSE service adapter and session client, supporting
  observation, reconnection, interruption, and frontend-independent execution.
- Added the `msgflux` CLI for initialization, account login, service status and
  restart, and noninteractive coding prompts with JSON or streamed NDJSON output.
- Added named account bundles for API keys and Codex OAuth, including managed
  token refresh and account isolation across concurrent executions.
- Consolidated workspace injection, local and Docker execution, bounded reads,
  approval previews, background tasks, and durable subagent histories.

### Recovery And Validation
- Preserve workspace identity and approval bindings across service restarts.
- Recover lost prompt-admission responses by request ID without resubmission.
- Await streamed response classification on every tool round so subsequent tool
  calls execute and receive matching outputs before final completion.
- Preserve concrete recovery diagnostics and avoid automatic replay of uncertain
  external effects; previous-worker quiescence remains a trusted-host decision.
- Validate coding, service, accounts, approvals, cleanup, and recovery with
  offline integration and independent-process failure tests.

### Compatibility And Installation
- Requires Python 3.11 or newer; CI covers Python 3.11 through 3.14.
- The 1.0 coding/service configuration uses agent entries and named accounts.
  Earlier experimental configuration formats are not retained.
- Install the local/HTTP service dependencies with
  `pip install "msgflux[service]==1.0.0rc1"` or
  `uv add "msgflux[service]==1.0.0rc1"`.
- This is a prerelease for adoption testing. Interruption is cooperative and
  does not undo completed effects; independent background tasks require their
  own inspection and interruption.

## [0.5.1] - 2026-05-29

### CI / Maintenance
- Updated documentation publishing to run on non-prerelease GitHub releases while keeping pull requests as build validation only (#116).
- Enabled PR labeling and release draft automation for forked pull requests, and simplified the release draft template (#117).

## [0.5.0] - 2026-05-29

### Feat
- Added opt-in input validation for signatures (#82).
- Added method hooks beyond `forward` (#87).
- Added `extra_body` passthrough extensions for OpenAI-compatible chat completions (#88).
- Added Open-Meteo weather retriever support and the builtin `Weather` tool (#97).
- Added tool display names and usage guidance metadata (#98).
- Added the Ceramic web retriever (#99).
- Added the SearXNG web retriever (#101).
- Added agent prompt warmup (#105).
- Added `msgspec.Struct` tool parameter support (#110).
- Added Agent Skills runtime support (#111).

### Docs
- Corrected retriever section numbering in `docs/learn/nn/agent/tools.md` (#80).
- Added the Builtin Tools section to `tools.md` (#81).

### Refactor
- Renamed the WebSearch steering parameter to `goal` (#100).
- Clarified tool display-name and usage-guidance examples and aligned `ToolLibrary.get_tool_display_names()` with a fallback to the registered tool name (#114).

### CI / Maintenance
- Updated pre-commit hooks (#86).
- Bumped `packaging` from 25.0 to 26.2 (#92).
- Bumped `openai` from 2.32.0 to 2.38.0 (#106).
- Bumped `bm25s` from 0.3.4 to 0.3.9 (#107).
- Bumped `ruff` from 0.15.11 to 0.15.14 (#108).
- Bumped `pymdown-extensions` from 10.21.2 to 10.21.3 (#109).
- Bumped `pytest-asyncio` from 1.3.0 to 1.4.0 (#113).

## [0.4.1] - 2026-04-22

- Fixes: restored uv.lock file for CI compatibility (#78).

## [0.4.0] - 2026-04-22

- Features: added new web retrievers (Arxiv, Brave, Exa, LinkUp, SerpAPI, Tavily) and model integrations (Brave, Exa), plus configurable WebSearch tool (#71).
- Web Retriever: added support for Wikipedia highlighting in web retriever section (#73).
- Providers: added OpenAI-compatible `extra_body` support for chat completions (#72).
- Maintenance: removed uv.lock file (#74).

## [0.3.0] - 2026-04-20

- Features: added OpenAI prompt cache retention support (#52), token logprobs metadata for chat completions (#53), and the `LLMAsVerifier` workflow with docs and examples (#54).
- Fixes: mapped OpenRouter `reasoning_max_tokens` to `extra_body.reasoning.max_tokens` and enforced the `reasoning_effort` conflict rule (#57).
- Docs: updated chat completion and agent reasoning docs to reflect the OpenRouter-only reasoning budget behavior (#56, #57).
- Maintenance: updated pre-commit hooks (#55).

## [0.2.0] - 2026-04-17

- Features: added `provider/model-id` string shorthand support to `Agent`, `Speaker`, and `Transcriber` (#26, #27, #28), plus runtime tool controls for `Agent` (#30).
- Fixes: fixed registry naming for generic callables (#29).
- Maintenance: updated release automation and cleaned up the release script (#36, #49).

## [0.1.1] - 2026-04-15

- Fixed message copying in the OpenAI provider (#47).
- Fixed isolation of injected messages for agent tools (#46).
- Updated CI and dependency tooling to keep release checks passing (#45, #44, #38, #37, #35, #34, #33, #32).

## [0.1.0] - 2026-04-09

## [0.1.0a31] - 2026-04-09
