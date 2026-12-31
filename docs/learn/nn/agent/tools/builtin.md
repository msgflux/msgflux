# Builtin Tools

msgFlux provides built-in tools that work out of the box:

## End a turn silently

Add `end_turn` to the Agent's tool list to let it complete a turn without a
final assistant message.

```python
from msgflux.nn import Agent
from msgflux.tools.builtin import end_turn

monitor = Agent(
    name="inventory-monitor",
    model=model,
    tools=[check_inventory, end_turn],
    system_prompt=(
        "Check inventory. Report changes to the user. "
        "If there are no changes, call end_turn."
    ),
)
```

This example gives the Agent an application-supplied `check_inventory` tool and
a way to finish quietly when it has nothing to report. The Agent records the tool
call and completes the checkpoint. Event consumers receive `run.end` with
`outcome="completed"` and `stop_reason="end_turn"`. An accepted steering message
gets a model request before the run can finish. Any previously published progress
remains visible. The thread can receive new steering immediately, including
[scheduled messages](../service-local.md#schedule-a-steering-message).

## Send a progress message

For models without a trusted Responses `commentary` phase, add
`SendUserMessageTool` to the Agent's tools. The application reads the `message`
argument from a successful `tool.end` event and displays it to the user. The
tool requires an active event stream and returns an acknowledgment so the model
can continue. Do not put private reasoning in the message.

```python
import asyncio
import msgflux as mf
from msgflux.nn import Agent
from msgflux.tools.builtin import SendUserMessageTool
from msgflux.runtime.events import EventType

model = mf.Model.chat_completion(
    "openrouter/meta/muse-spark-1.3-contributor", api_mode="responses"
)
agent = Agent(
    name="assistant", model=model, tools=[SendUserMessageTool()], config={"stream": True}
)

async def main():
    async for event in agent.stream_events("Check the inventory"):
        if (
            event.type == EventType.TOOL_END
            and event.data.get("tool_name") == "send_user_message"
            and event.data.get("error") is None
        ):
            print("Progress:", event.data["arguments"]["message"])
        elif event.type == EventType.MESSAGE_DELTA:
            print(event.data["delta"], end="")

asyncio.run(main())
```

The example prints progress from the tool result before the Agent's final
answer. Models that emit native commentary still use `commentary.delta`, and
`message.delta` carries answer text.

## Send a message to the parent

`SendParentMessageTool` is an ordinary tool added to a subagent's `tools=`.
Its constructor receives the parent library's `ToolLibraryHandle`; the model
supplies only `message: str`. Write objective updates with findings, blockers,
or decisions in 1-3 sentences, without raw logs or private reasoning.

```python
import msgflux as mf
from msgflux.nn import Agent
from msgflux.tools.builtin import AgentTool, SendParentMessageTool

model = mf.Model.chat_completion("opencode-go/deepseek-v4.1-flash")
parent = Agent(name="coordinator", model=model, tools=[AgentTool()])
explorer = Agent(
    name="explorer",
    model=model,
    tools=[SendParentMessageTool(parent.tool_library.get_handle())],
    system_prompt=(
        "Investigate the delegated question. Report useful findings with "
        "send_parent_message, then finish with a concise result."
    ),
)
parent.tool_library.add(explorer)
response = parent("Delegate an investigation to explorer")
```

This example configures the coordinator first, then supplies its handle when
constructing the explorer. Adding the explorer to the coordinator's library
makes it available through `agent(name, message)`. The message tool belongs to
the explorer's normal tool list, including its schemas and tool filters.
The coding CLI factory performs this composition automatically for configured
subagents; it does not add the tool to the root agent.

The parent receives `[explorer:reference] message` with `origin="subagent"`.
The reference is the child run id for inline delegation, or the stable task id
for background delegation, including resumed tasks. Nested subagents each
receive their immediate parent's handle.

The tool resolves the parent run from the execution scope and uses the effective
inbox storage, including managed persistence. A successful acknowledgement means
the notice was queued; the parent consumes it at its normal inbox boundaries.
It does not restart a completed parent. A closed parent inbox rejects the
message. Calling the tool without a delegated execution raises an error.

## Workspace tools

`ReadFileTool`, `WriteTool`, `EditTool`, `DeleteTool` and `ApplyPatchTool`
operate through an injected `AgentWorkspace` with shared file and command paths.
For a local project, pass `workspace=AgentWorkspace.local(".")` to the Agent; no
context manager is required. See the [workspace API](../runtime.md#workspace)
for configuration, custom tools and read-only scopes.
`DeleteTool` removes one UTF-8 file or one empty directory and uses the same
review and approval mechanism as write/edit. It does not implement recursive
`rm`, follow symlinks or remove the workspace root. A directory review records
its identity and requires it to remain the same empty directory at execution.

```python
from msgflux import AgentWorkspace
from msgflux.tools.builtin import DeleteTool, EditTool, ReadFileTool, WriteTool

workspace = AgentWorkspace.local(".")
tools = [ReadFileTool(), WriteTool(),
         EditTool(), DeleteTool()]
```

Pass these tools and `workspace=workspace` to an Agent. Relative paths start
at the workspace cwd, initially virtual `/` for the local factory. To select
another directory, use `workspace.with_cwd("src")`. Configure
`AgentApprovals` when changes require user confirmation; a standalone tool call
does not create a confirmation UI. See the
[runtime guide](../runtime.md#write-edit-and-delete-tools-with-agent-previews)
for configuration, review previews and checkpoint recovery.

For example, a model call `delete(path="build-empty")` from workspace cwd `/`
removes virtual `/build-empty` only if it is empty. Grant
`filesystem.list` and `filesystem.delete` on that directory; no file-read grant
is needed. If content appears after approval, deletion fails and the content is
preserved. A local backend uses cooperative comparison, not a transaction
against unrelated host processes.

### Edit several exact matches in one call

`EditTool` accepts exactly one input form: the legacy `path`, `old`, `new`
arguments, or a non-empty `edits` list of `TextEdit` structs. `TextEdit` has
`old`, `new`, and an optional `replace_all=False`. The legacy call also accepts
`replace_all=False` as a keyword. An empty `new` deletes the matched text.

Edits in a list run sequentially against the evolving text. A later `old` can
therefore match text produced by an earlier edit. By default each `old` must
match exactly once at its step, including the existing rejection of overlapping
ambiguous matches. With `replace_all=True`, that step replaces every
non-overlapping occurrence and requires at least one match.

The whole batch is prepared from one file snapshot as one approval preview and
one application. If an early edit succeeds in memory but a later edit is missing,
ambiguous, or invalid, the file is not changed and no partial write occurs.
Every step is checked against the environment's `max_edit_bytes` in UTF-8 bytes
before that replacement is constructed. An oversized intermediate result rejects
the whole batch even if later edits would shrink it below the limit. Permissions,
stale-snapshot checks, and the backend's existing cooperative or
compare-and-swap guarantee apply to the whole prepared change. This is not a
stronger multi-file transaction.

Application code can construct the typed entries directly:

```python
from msgflux.tools.builtin import EditTool, TextEdit

improve = EditTool()
edits = [
    TextEdit(old="TODO", new="DONE", replace_all=True),
    TextEdit(old="name = 'old'", new="name = 'new'"),
    TextEdit(old="DONE\nname = 'new'", new="DONE: renamed"),
]
# Register ``improve`` on an Agent, or call it inside a live workspace scope.
```

The model-facing JSON form is equivalent. This call replaces every `TODO`,
then replaces the unique `name` assignment, and finally depends on both earlier
results:

```json
{
  "path": "notes.txt",
  "edits": [
    {"old": "TODO", "new": "DONE", "replace_all": true},
    {"old": "name = 'old'", "new": "name = 'new'"},
    {"old": "DONE\nname = 'new'", "new": "DONE: renamed"}
  ]
}
```

Use the legacy form for one replacement, optionally replacing all matches:

```python
EditTool()("notes.txt", "TODO", "DONE", replace_all=True)
```

Do not combine legacy `old`/`new` with `edits`, set top-level
`replace_all=True` alongside `edits`, or pass an empty edit list. Set
`replace_all` on each `TextEdit` instead. Strict tool providers may send `null`
for unused legacy fields, such as `old`, `new`, or `replace_all`, when `edits`
is present; those nulls mean "omitted". Raw arguments and direct calls reject
non-boolean flags; the pre-existing shared transport normalization may still
coerce some primitive values before a tool receives them.

### List, glob and grep

Install query dependencies with `uv add 'msgflux[coding]'` in your
application. These tools use the same workspace API on local and in-memory
backends, without invoking shell commands:

```python
from msgflux.tools.builtin import GlobTool, GrepTool, LsTool

tools = [
    LsTool(max_entries=10_000),
    GlobTool(max_results=1_000),
    GrepTool(max_results=100, max_file_bytes=1_000_000),
]
```

This configures host-side limits without adding budget parameters to every model
call. The model sees `ls(path)`, `glob(pattern, path)` and `grep(pattern, path)`.
`path` defaults to `.` and identifies a directory relative to the workspace
cwd. Configure that cwd on the workspace; the tools have no independent cwd.
The virtual cwd is not a security boundary.

`ls` returns `{"path": ..., "entries": [{"name": ..., "kind": ...}]}` for one
directory. `glob` returns `{"matches": [{"path": ..., "kind": ...}],
"truncated": ...}`. Its patterns support `*`, `?`, character classes and `**`
for recursive path segments. `grep` searches UTF-8 text line by line, returning
matches with virtual `path`, one-based `line` and `text`, plus skipped-file
information and a truncation flag. Non-UTF-8, NUL-containing and oversized
files are skipped instead of being loaded without a bound.
Each matching line is previewed up to 4,096 characters, with its own `truncated`
flag; use `ReadFileTool` with `offset`/`limit` to inspect the surrounding text.
Grep's output budget counts encoded match and skipped-file records, excluding
the small enclosing JSON object. Reaching the result limit conservatively marks
the result as truncated even when it happens to equal the number of matches.

Glob and grep apply nested `.gitignore` rules **starting at the selected search
directory**. They do not inspect ancestor directories, global Git configuration
or `.git/info/exclude`. Search from the project root when project-wide ignore
rules must apply. The `.git` directory is always pruned. `ls` intentionally shows
all entries, including ignored names. Neither recursive tool follows symlinks
or other unsafe entry types.

Grant `filesystem.list` for each directory visited and `filesystem.read` for
existing `.gitignore` files and each file searched by grep. A list grant does
not imply a read grant. An inaccessible ignore file or unignored target raises
an error; it is not silently omitted as though the search were complete.

Traversal is bounded by host-configured depth, node count and elapsed-time
checks. Grep additionally bounds file bytes, match output and regex search time.
Result limits report truncation; traversal limits raise. Time checks are
cooperative and cannot interrupt a blocking backend operation. Large results
can still be handled by `ToolOutputOffloadExtension`; offload does not remove
the need to bound search work.

### Bound Text Reads

`ReadFileTool` returns at most 32 KiB of text per call by default, in addition
to its 2,000-line ceiling. Configure the byte budget on the tool instance:

```python
reader = ReadFileTool(max_text_bytes=16 * 1024)
```

The budget counts UTF-8 bytes. If the selected page exceeds it, the error asks
for `offset` and a smaller `limit`. If a single line exceeds it, the error asks
for another available tool, such as Bash. These are separate errors, and
neither returns file content. Opt into the tool's default guidance on its
library to explain both cases before execution:

```python
from msgflux.nn import ToolLibrary

library = ToolLibrary(
    name="files", tools=[ReadFileTool(max_text_bytes=16 * 1024)]
)
library.apply_default_usage_guidance()
```

This selects the tool-owned `default_usage_guidance` when no explicit guidance
is supplied. Without the library opt-in, the default text instructions stay
inactive. This also applies to saved tool results;
rejecting a read does not create another offload file. If a single line exceeds
the budget, `read` cannot retrieve it: use another available tool, such as Bash,
to filter or extract a smaller portion. Image reads retain their separate
`max_image_bytes` budget. Successive reads can still accumulate context.


## WebFetchTool

`WebFetchTool` delegates page extraction to a `web_fetch` retriever and returns
its content as text. Its default retriever tries **markdown.new**, then
**Firecrawl** when the primary service fails or returns empty content. Neither
service requires a key for its free usage; service quotas apply.

You can inject another provider:

```python
import msgflux as mf
from msgflux.tools.builtin import WebFetchTool

fetch = WebFetchTool(retriever=mf.Retriever.web_fetch("firecrawl"))
try:
    content = fetch("https://example.com")
finally:
    fetch.close()
```

This example uses Firecrawl directly. See [Web Fetch](../../../retrievers/web_fetch.md)
for the standard result shape, asynchronous calls, fallback configuration, and
Cloudflare or direct-HTTP retrievers. Existing parser endpoint, header and timeout
arguments configure the default chain.

```python
import msgflux as mf
import msgflux.nn as nn
from msgflux.tools.builtin import WebFetchTool

class WebReader(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    system_prompt = "You help users understand web content."
    tools = [WebFetchTool]
    config = {"verbose": True}

agent = WebReader()
result = agent("Summarize the main points from https://news.ycombinator.com")
```

## WebSearchTool

`WebSearchTool` performs web searches backed by either a retriever or a model:

```python
import msgflux as mf
import msgflux.nn as nn
from msgflux.tools.builtin import WebSearchTool

# Retriever-backed search (using Exa, Brave, Tavily, etc.)
retriever_search = WebSearchTool("retriever/exa")

# Model-backed search
model_search = WebSearchTool("model/openai/gpt-4o-search-preview")

# Default: Firecrawl Keyless, without an API key.
# Override with an environment variable when needed:
# export MSGFLUX_TOOL_WEB_SEARCH_ENGINE="retriever/wikipedia"
env_search = WebSearchTool()

class Researcher(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    system_prompt = "You help users find up-to-date information."
    tools = [retriever_search, model_search, env_search]
    config = {"verbose": True}

agent = Researcher()
result = agent("What is the latest Python version?")
```

Supported retriever engines: `firecrawl` (default), `wikipedia`, `searxng`, `serpapi`, `ceramic`, `brave`, `tavily`, `linkup`, `exa`, `arxiv`.

Supported model engines: any OpenAI-compatible model.

### WebSearch Parameters

- **`init_params`**: Passed when initializing the retriever or model backend.

- **`call_params`**: Passed on each retriever call (retriever engines only).

- **`goal`**: Optional call-time instruction for model-backed search only.
  It steers the model backend before it answers.

```python
# init_params: configure the backend at initialization
search = WebSearchTool(
    "retriever/exa",
    init_params={"include_text": True, "max_characters": 2000},
    call_params={"top_k": 5},
)

# call_params: passed on each call (retriever engines only)
result = search("Python news")

# goal: passed at call time for model-backed search only
model_search = WebSearchTool("model/openai/gpt-4o-search-preview")
result = model_search("Python news", goal="Answer with concise bullet points.")
```

Alternatively, read from environment variables:
```bash
export MSGFLUX_TOOL_WEB_SEARCH_INIT_PARAMS='{"include_text": true}'
export MSGFLUX_TOOL_WEB_SEARCH_CALL_PARAMS='{"top_k": 5}'
```

## WeatherTool

`WeatherTool` gets current, forecast, or historical weather data for a location:

```python
import msgflux as mf
import msgflux.nn as nn
from msgflux.tools.builtin import WeatherTool

weather = WeatherTool()

class WeatherAssistant(nn.Agent):
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    system_prompt = "You help users understand weather conditions."
    tools = [weather]
    config = {"verbose": True}

agent = WeatherAssistant()
result = agent("Is it raining in Fortaleza right now?")
```

The public tool call accepts:

- **`location`**: A simple city/place name such as `"Fortaleza"`. Coordinates like `"-3.71722,-38.54306"` are also accepted when the user provides them.

- **`when`**: `"now"`, a relative time like `"+6h"` or `"-3d"`, or an ISO datetime.

```python
weather = WeatherTool(
    engine="open_meteo",
    max_future_days=7,
    max_past_days=90,
    forecast_hours_when_now=6,
)

current = weather("Fortaleza")
forecast = weather("Fortaleza", when="+6h")
historical = weather("-3.71722,-38.54306", when="-3d")
```

If `engine` is not passed, `WeatherTool` reads `MSGFLUX_TOOL_WEATHER_ENGINE`. When
neither is set, it defaults to `open_meteo`.

The tool returns a structured `dotdict` with:

- `location`: resolved name, coordinates, and resolution source
- `when`: requested target time, kind (`now`, `future`, or `past`), and whether it was clamped
- `weather`: temperature, apparent temperature, humidity, condition, rain, cloud cover, and wind data
- `forecast`: next hourly items when available
- `source`: provider and endpoint metadata
- `units`: units reported by the weather provider

## Examples

???+ example "Builtin tool examples"

    === "Web Fetch"

        Extract text content from web pages using `httpx2`:

        ```python
        # pip install msgflux beautifulsoup4
        import msgflux as mf
        import msgflux.nn as nn
        from msgflux.tools.builtin import WebFetchTool

        # mf.set_envs(OPENAI_API_KEY="...")

        class WebReader(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            system_prompt = "You help users understand web content."
            tools = [WebFetchTool]
            config = {"verbose": True}

        agent = WebReader()

        response = agent("Summarize the main points from https://news.ycombinator.com")
        ```

    === "Web Search"

        Use a built-in web search tool backed by either a retriever or a model:

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn
        from msgflux.tools.builtin import WebSearchTool

        # Option 1: retriever-backed web search
        wikipedia_search = WebSearchTool(
            "retriever/wikipedia",
            call_params={"top_k": 2},
        )

        # Option 2: model-backed web search
        openai_search = WebSearchTool(
            "model/openai/gpt-4o-search-preview",
            init_params={
                "web_search_options": {"search_context_size": "low"},
            },
        )

        # Or read the engine and params from the environment:
        # export MSGFLUX_TOOL_WEB_SEARCH_ENGINE="retriever/wikipedia"
        # export MSGFLUX_TOOL_WEB_SEARCH_INIT_PARAMS='{"language": "pt"}'
        # export MSGFLUX_TOOL_WEB_SEARCH_CALL_PARAMS='{"top_k": 2}'
        env_search = WebSearchTool()

        class Researcher(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            system_prompt = "You help users find up-to-date information."
            tools = [wikipedia_search, openai_search, env_search]
            config = {"verbose": True}

        agent = Researcher()

        result = agent("What is the latest Python version?")
        ```

        The tool returns a `dict` with:

        - `data`: the search result payload
        - `annotations`: citation metadata when available

        `init_params` is unpacked into the backend constructor
        (`Retriever.web_search(...)` or `Model.chat_completion(...)`).
        `call_params` is supported only for retriever engines and is unpacked
        whenever the retriever is called. If these values are not passed
        explicitly, `WebSearchTool` reads the JSON objects from
        `MSGFLUX_TOOL_WEB_SEARCH_INIT_PARAMS` and
        `MSGFLUX_TOOL_WEB_SEARCH_CALL_PARAMS`.
        Model-backed search also accepts `goal` at call time to steer
        the model before it answers.

    === "WeatherTool"

        Get current, forecast, or historical weather data:

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn
        from msgflux.tools.builtin import WeatherTool

        # mf.set_envs(OPENAI_API_KEY="...")

        weather = WeatherTool(
            engine="open_meteo",
            max_future_days=7,
            max_past_days=90,
            forecast_hours_when_now=6,
        )

        class WeatherAssistant(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            system_prompt = "You help users understand weather conditions."
            tools = [weather]
            config = {"verbose": True}

        agent = WeatherAssistant()

        response = agent("Will it rain in Fortaleza in the next few hours?")
        ```

        You can also call the tool directly:

        ```python
        current = weather("Fortaleza")
        forecast = weather("Fortaleza", when="+6h")
        historical = weather("-3.71722,-38.54306", when="-3d")
        ```

        The tool returns structured weather data instead of prose, so the agent
        can decide how to summarize current conditions, forecasts, and
        historical observations.

    === "Wikipedia Search"

        Use msgflux's built-in Wikipedia retriever as a tool:

        ```python
        # pip install msgflux wikipedia
        import msgflux as mf
        import msgflux.nn as nn

        # mf.set_envs(OPENAI_API_KEY="...")

        # Create Wikipedia search tool from built-in retriever
        wikipedia = mf.Retriever.web_search("wikipedia")

        class Researcher(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            system_prompt = "You are a research assistant with access to Wikipedia."
            tools = [wikipedia]
            config = {"verbose": True}

        response = agent("Tell me about the history of the Python programming language")
        ```

## TaskTool Bucket

The coding harness automatically groups the controls needed by background-capable
tools into one `task` tool. Its typed request schema exposes only available
operations: `status`, `list`, `output`, `wait`, `interrupt`, and, when supported,
`activity` and `message`. Adding or removing sources updates the schema.

```json
{"request": {"operation": "status", "task_id": "..."}}
```

```json
{"request": {"operation": "wait", "task_id": "...", "timeout": 10.0}}
```

`status` returns compact state; `activity` shows progress; `output` and `wait`
retrieve final results. Results can be fetched repeatedly. Each operation accepts
its own fields, rather than requiring unrelated optional fields for every call.

An execution abort observed by a background worker records `interrupted` and
preserves the reason in task inspection and results. Provider and tool exceptions
record `failed`. A shell command's nonzero exit code remains in its `ShellResult`;
it does not by itself mark the background task as failed.

Generic ToolLibrary users can opt in after installing their tools:

```python
library.extensions["background_tasks"].enable_grouping()
```

The individual task controls remain the default outside the coding harness.
`TaskTool` is also exported from `msgflux.tools.builtin` for explicit composition.


A background dispatch returns only its task identifier:

```text
task_id='abc123'
```

Instructions for consulting and controlling tasks belong to the controller's
usage guidance, rather than being repeated in each dispatch result. The coding
harness applies TaskTool's default usage guidance automatically. Generic
ToolLibrary users can opt in with `library.apply_default_usage_guidance()`.
The guidance is associated with the registered tool name, so a renamed controller
uses that name without changes to the background runtime.
