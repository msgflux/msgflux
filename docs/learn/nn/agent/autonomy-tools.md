# Optional Autonomy Tools

`msgflux.runtime.service.autonomy` provides opt-in tools that let an Agent
schedule follow-up work and subscribe to external events for **one fixed
service thread**. Importing the module has no side effects: a trusted host must
explicitly build the tools, provide server/event allowlists, and add them to the
Agent's tool list. Model input cannot choose another thread or event source.

The tools target `AgentService.subscribe_thread()` and
`AgentService.schedule_thread()`, plus their list/unsubscribe and
list-schedules/cancel-schedule controls when those methods are available.

## Build Tools For One Thread

```python
import asyncio

import msgflux as mf
import msgflux.nn as nn
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.autonomy import autonomy_tools


async def main():
    service = AgentService(store=SQLiteServiceStore(), default_agent="main")

    def create_session(thread):
        model = mf.Model.chat_completion("opencode-go/deepseek-v4.1-flash")
        tools = autonomy_tools(
            service,
            thread.thread_id,
            servers={"host": ["build.finished", "approval.requested"]},
            max_content_chars=2000,
            max_arguments_chars=4096,
            max_subscriptions=4,
            max_schedules=4,
            max_subscription_ttl=24 * 3600,
            max_schedule_delay=24 * 3600,
            max_list_items=16,
        )
        agent = nn.Agent(name="main", model=model, tools=[*tools])
        return AgentSession(agent, on_close=model.aclose)

    service.register("main", create_session)
    thread = await service.open_thread()
    try:
        receipt = await service.prompt(
            thread.thread_id,
            "Watch the build and remind me to check it in ten minutes.",
            request_id="autonomy-1",
        )
        await service.wait(thread.thread_id, receipt.request_id)
    finally:
        await service.aclose()
```

The example builds tools inside the service factory, where the service event
loop is running. Every tool closes over `thread.thread_id`, so the model only
sees per-thread actions. `servers` maps each allowed MCP server to its allowed
event names. You can also pass a collection of server names with a global
`events` collection. Subscriptions always use the built-in `mcp` source.

The factory runs on the service loop. Tool invocations that execute on another
event loop are bridged to the captured service loop with
`run_coroutine_threadsafe`; calls fail safely if the service loop is closed or
not running, and cancellation propagates to the submitted call.

## Tool Set And Bounds

| Tool | Purpose | Key bounds |
| --- | --- | --- |
| `subscribe_thread` | Subscribe the fixed thread to an allowlisted server/event. | Exact allowlist, JSON `arguments`/`filters` size, positive `expires_in`, `event_ttl`, `min_interval`, and active subscription count. |
| `schedule_thread` | Schedule one follow-up message for the fixed thread. | Non-empty bounded `content`, bounded duration or timezone-aware future ISO timestamp within `max_schedule_delay`, and pending schedule count. |
| `list_subscriptions` | Return bounded subscription summaries. | Omits arguments, filters, and private service cursors. |
| `unsubscribe_thread` | Stop one subscription by ID. | Requires the handle ID; thread ID is fixed. |
| `list_schedules` | Return bounded schedule summaries. | Includes only a truncated content preview and no payloads. |
| `cancel_schedule` | Cancel one pending schedule by ID. | Requires the delivery handle ID; thread ID is fixed. |

`list_subscriptions`, `unsubscribe_thread`, `list_schedules`, and
`cancel_schedule` are included only when the service exposes the corresponding
public methods. Lists include a `truncated` flag when more records exist than
`max_list_items`.

All tool inputs are validated before calling the service. Invalid allowlists,
non-dictionary JSON arguments, oversized content, out-of-range expiration or
schedule horizons, and exhausted subscription/schedule limits raise an error
instead of reaching the service. The service remains the authority for
authorization, approval, persistence, scheduling, and delivery.

Use `servers={}` to expose only scheduling controls. A subscription with no
explicit `expires_in` expires after `max_subscription_ttl`. Only grant these
tools to an agent allowed to inspect and cancel existing work on its thread.
Limits bound outstanding requests, not total inference spend.

## Give an agent a turn policy

```python
from msgflux.nn.extensions import AutonomyExtension

handle = agent.register_extension("autonomy", AutonomyExtension())
```

This adds the agent identity, guidance for external messages and the
`end_turn` tool. A bot can reply on a board and finish without a duplicate
assistant message. The turn completes and releases the model. A later delivery
starts another run on the same thread. Direct user questions still get answers.

Pass `install_end_turn=False` if the host already provides that tool.
Guidance for scheduling and subscriptions appears only when their tools are
visible. The extension itself opens no connection and grants no MCP access.
Use `handle.remove()` to withdraw its contributions.
