# mfx Terminal Interface

mfx is the interactive terminal client for the msgFlux Agent Service. It uses
the same local daemon, configuration, and threads as the
[coding CLI](coding-cli.md). The daemon keeps running after the terminal
disconnects.

## Start A Conversation

Install the terminal dependencies with the `mfx` extra.

```bash
pip install "msgflux[mfx]"
```

Use an existing Agent Service configuration, or follow the
[coding CLI setup](coding-cli.md) to configure an agent. Start mfx from the
project directory.

```bash
mfx
```

This opens a thread bound to the current project. The header shows the
thread's model beside mfx and animates during a run. Use `/status` to see
the full binding, including the thread ID and workspace. Run `mfx --agent explorer --account-name work` to select
a configured agent and credential bundle. Use `--cwd PATH` to select another
project and `--model PROVIDER/MODEL` to choose a model for a new thread. The
agent factory must support model overrides.

| Key | Action |
| --- | --- |
| Enter | Submit a prompt, steer the active run, or execute a slash command. |
| Esc | Dismiss an open menu or request interruption of the active run. |
| / | Open the command menu. Type to filter, use the arrow keys to select, and press Enter to choose or Tab to fill the draft. |
| Ctrl+J | Insert a new line. Shift+Enter also works in terminals that report it distinctly. |
| Ctrl+R | Open the thread picker. |
| Ctrl+T | Collapse or expand the latest turn. |
| Page Up / Page Down | Scroll the transcript or move a page in the thread picker. |
| Mouse wheel | Scroll the transcript or move through the thread picker. |
| Click on a turn header | Collapse or expand that turn. |
| Ctrl+O | Copy the latest assistant response like `/copy`. |
| Ctrl+P | Show or hide the side panel like `/panel`. |
| Tab / Shift+Tab | Switch tabs when the side panel has focus. |
| Ctrl+Q | Close mfx and leave admitted work running. Ctrl+C also detaches. |

The composer grows as you type, up to 20 visible lines when the terminal has
room. The line above the composer shows `Ready`, `Running`, or `Interrupting`. Longer
drafts scroll inside the composer with the cursor.

When the Agent streams assistant text, MFX updates the current message as
chunks arrive. If the model goes on to call a tool, the same text becomes a
commentary entry in the transcript.

## Interrupt Or Steer A Run

Press Esc during a run to request interruption. MFX stays attached and keeps
the current draft. `Interrupting` stays visible until the run settles. When
a menu or dialog is open, Esc handles that UI first.

Type a follow-up while the run is working and press Enter to send it to that
run's inbox. MFX shows the text as `Queued steer` until an inbox drain confirms
it was inserted. It then appears in the transcript as a highlighted user
message. The agent can consume it at its next safe boundary.

If the inbox rejects the request or delivery is uncertain, MFX keeps the
draft. After uncertain delivery, check the thread before resending. A fresh
snapshot uses saved inbox receipts to reconcile already consumed messages.

## Reopen A Thread

Press Ctrl+R or run `/resume` to open the directory picker. Each
directory is the working directory saved when the thread was opened. Press
Enter on a directory to see its threads and press Enter again to reopen the
selected thread. Esc goes back to the directory list and closes the picker
from there.

When the thread opens, MFX fetches the latest turns and draws the most recent
part of the transcript first. Older pages fill in above it without moving the
visible rows. You can scroll or send a prompt while the transcript fills in.

Directories and their threads are ordered by the most recent admitted run.
Threads without runs appear after those with runs. Each row shows an excerpt
of the first prompt when available. With an older daemon, mfx loads the
focused preview on demand. Use the arrow keys, Page Up / Page Down or the
mouse wheel to move. Type to filter by directory, agent, thread ID or an
available preview.

Ctrl+C, Ctrl+Q, `/exit` and its alias `/quit` display a command you can run
from your shell to reopen the thread. The terminal prints the command below
`Resume this session with:`.

```bash
mfx --resume THREAD_ID
```

`msgflux tui` is an alias for `mfx`. The reopened transcript loads the thread's
saved messages and the service's current live state. If the event stream
disconnects, mfx attempts to reconnect and refresh the transcript from a new
snapshot. Missed token deltas are transient. If admission is unconfirmed,
pressing Enter with the same draft uses the original request ID.

## Slash Commands

Use `/help` to list the commands available in the current terminal. Press
Enter on a selected command like `/clear` or `/new` to run it immediately.
When a command requires an argument, Enter fills in the command so you can
supply that argument. Extension authors can declare a required argument with
`register_command(..., requires_argument=True)`.
Command output is headed by the command that produced it. `/status` shows the
MFX version, service location, active model and provider, thread reasoning effort,
account, permissions, thread ID, and workspace. Its context window line uses
the latest reported token usage of the main agent and shows the model's capacity
when known. Cached input is already included in the input count.
`/resume THREAD_ID` attaches directly to a thread.
`/new` opens a fresh thread for the current agent and model, and clears the
visible transcript. Use `/new DIRECTORY` to choose a workspace for that thread.
Relative paths resolve from the current thread's working directory. For
example, `/new ../msgflux-new-server` opens a thread in a sibling worktree,
and `/new ~/projects/another project` uses a path with spaces.
Start a prompt with `//` to send a literal leading slash.

### Choose A Model And Reasoning Effort

Run `/model` to see credential accounts and the chat providers configured for
each one. Choose an account, then type to filter chat models by provider, ID,
or display name. The service lists models from models.dev for
providers configured on that account. Choose **Enter a model ID manually…**
to select a configured provider and type an ID that is absent from the catalog.
If its catalog is unavailable, that provider still supports manual entry. Use
`/login` to configure a provider first.

```text
/model opencode-go/glm-5.3
/effort high
```

The first command opens a new thread in the same workspace with the current
agent and account. Its model and account are restored by `/resume`. If the
provider rejects the model ID on the first prompt, MFX shows the run error.
The second command queues a reasoning change for the next prompt you send in
that thread. Use `/effort` without an argument to see the current and pending
levels and choose from the values available for the model and API. An existing
run keeps its admitted setting. `/status` shows the effective level.

```bash
mfx --account-name work --model opencode-go/glm-5.3
```

This opens MFX with the configured OpenCode Go credentials in `work` and
skips the picker. Both the picker and the flag require an Agent Service daemon
that supports account-based model selection.

### Delete A Session

```text
/delete
```

Confirm **Delete session** to remove the current thread from `/resume` and
open a fresh session in the same workspace. The service refuses deletion while
a run is active or paused. Deletion retires the thread ID and retains its
stored execution data and workspace files.

### Terminal Title

```text
/title Review streaming
/title --clear
```

The first command names the current thread and updates the terminal tab or
window title. The second removes the saved title. Run `/title` alone to see
the current title. MFX reapplies the saved title when reopening the thread and
uses it in the `/resume` picker. You can set a title before sending a prompt.

### Update MFX

```text
/update
```

`/update` checks for a newer release and reports when the installed version is
current. If an update is available and the local service has no active runs,
MFX leaves the terminal interface and runs the same updater as
[`msgflux update`](coding-cli.md#check-versions-and-update). The updater
supports index-based `uv tool` installations and restarts the local service.
Use the printed resume command to reopen the same thread after the update.

### Workspace Permissions

Run `/permissions` to see the current thread's access and choose a preset.
**Show effective permissions** lists the grants, any resource-specific grants
and the current approval policy. You can also apply a preset directly.

```text
/permissions read-only
/permissions full-access
```

Use `read-only` to limit workspace access to reading and listing files, for
example before a code review. Use `full-access` to restore all workspace
permissions allowed by the service's configuration. A default coding agent
starts with read, write and execute access. Changing presets preserves the
approval policy.

You can change permissions immediately after `/new`, before sending the first
prompt. The service saves the selection for that thread and returns the
effective grants. If another client changes the policy while the picker is
open, reopen `/permissions` to review the latest revision.

### Git Worktrees

Run `/worktree` in a thread with a Git workspace to list that repository's
worktrees. Type to filter by branch or path and press Enter to open a new
thread in the selected checkout. **Create worktree** fills in the creation
command. You can also enter the command directly.

```text
/worktree new feat/example
/worktree new feat/example example-checkout
/worktree new feat/example example-checkout --from origin/main
```

The first two examples create a branch from the current checkout's `HEAD`.
The first derives the directory name from the branch, and the second uses
`example-checkout` inside the service's managed root. The third explicitly
starts from `origin/main` using `--from`. Use a directory name without
whitespace. MFX starts the new thread with the current agent and model after
Git completes the operation. If a checkout hook fails, the terminal
shows the error and keeps the current thread open. Run `/worktree` to locate a
checkout that Git already registered.

Configure the root and creation limits in the
[local service configuration](service-local.md#manage-git-worktree-creation).

Run `/login` to open the login dialog. Select an existing account with the
arrow keys or use the **Type a new account name** field. As you type, the
hint disappears and **Create** appears with the new name. Press Enter to
continue. The service's default account is selected initially, or the
account passed with `--account-name`.
Then choose a provider. The list shows the authentication method next to each
supported provider and can be filtered by typing.

For an API-key provider, enter or paste the key into the masked field and
press Enter to save it. For an OAuth provider, follow the sign-in instructions
in the dialog. Ctrl+O copies the sign-in link when one is available. Esc goes
back a step, and Ctrl+C dismisses the dialog.

You can preselect the provider and account from the command line inside mfx.

```text
/login opencode-go work
/login openai-codex
```

The first command preselects `work` and OpenCode Go. The second preselects
OpenAI Codex. The dialog saves credentials to the account you select and
returns to the transcript. To run with another saved account, launch mfx
with its name.

## Tool Activity And Token Usage

User messages appear on a shaded background. The rest of the conversation
flows below each prompt without speaker labels. A tool card shows a status
dot, the tool's display name in bold and its arguments in light gray.
The dot is yellow while running, green on success and red on error. The card
updates in place with a result or error next to `└`. Large or offloaded
results show a preview when one is available. Bash shows a short
preview of command output and stderr, with nonzero exit codes and timeouts
shown explicitly. Successful commands with no output show `No output`.

Click a tool card to open its output in the right panel. The panel shows all
output received by MFX, including separate stdout and stderr for Bash. When
the service sends a stored-result reference, the panel shows the preview and
reference ID it received. Use Page Up, Page Down or the scrollbar to navigate.

Workspace tools such as Write, Edit, Delete and ApplyPatch show a compact card
after changing a file. For example, `Update path=src/config.py` can show
`Added 1 line · Removed 1 line`. Click the card to open that change with
additions in green and removals in red.

In a local Git worktree, `/diff` shows the current changes relative to HEAD,
including staged, unstaged and untracked files that Git does not ignore.
It refreshes every three seconds while open. Select a file in the list to
review it individually, or choose **All files** to scroll through every
diff. Enter the same command again to close the view.

Use `/diff session` to review edits recorded by workspace tools, including
after `/resume` or after committing those edits. This is also the default
when the service is remote or the current workspace has no Git worktree.

MFX opens **Live** automatically when a run starts or when you attach to an
active run with the panel closed. The prompt keeps keyboard focus and an open
panel keeps its current view. Closing the panel with the header button or
`/panel` pauses automatic opening until the next run. The **Changes** section
follows the latest edited file unless you pin one.
Changes already present when MFX attaches form the initial Git baseline.
Recorded tool edits also appear in **Changes** outside a Git worktree.

**Auto-open Live** is enabled by default. Turn it off in `/config` or set it
in `~/.msgflux/mfx.toml`:

```toml
auto_open_live = false
```

An existing `auto_open_diff` value applies until you set `auto_open_live`.

Click a turn header to collapse or expand it in terminals that send mouse
events. The prompt and event count stay visible, and updates that arrive
while the turn is folded appear when it is expanded. Press Ctrl+T or use
`/fold` for the latest turn, or use `/fold NUMBER` for a specific turn.

Drag with the left mouse button to select visible transcript text, then
right-click to copy it. The selection follows the rendered lines, including
line breaks introduced by wrapping.

Ctrl+O and `/copy` copy the latest assistant response. mfx first tries an
installed desktop clipboard command. In an SSH session, or if no local
clipboard command succeeds, it sends an OSC 52 request to the terminal.
The copy notification clears after a short delay.

Markdown tables wrap when their rendered rows exceed the terminal width.
If Markdown rendering fails, mfx displays the affected answer as text so
the thread stays accessible.

## Navigate The Side Panel

Use `/panel` or Ctrl+P to show or hide the side panel. Click the **×**
in the header to close it. Reopening it restores the selected tab and open items for
the current session. The panel starts on **Live**, and **Workspace** is
available alongside it. Open the standalone file or diff views with
`/panel files` or `/panel changes`. With the panel focused, Tab and Shift+Tab
cycle the main areas.
While typing a slash command, Tab completes the command.

Open `/panel live` to follow the agent in three sections. **Execution**
shows tool calls, including reads and searches, with compact Bash labels
such as `git diff, cat, pytest`.
The markers **◌**, **✓** and **×** indicate a running, successful or failed
operation. Execution shows the four most recent completions. Click **History**
to expand older calls from this session. Long labels use up to two lines.
Click either line to inspect the full command or tool arguments and the
available output. **Exploration** shows recognized reads, searches, and listings,
including commands such as `sed -n '1,20p' README.md`, `rg -n 'pattern' src`
and `rg --files src`. Reading and search use blue and purple labels.
Reads show up to five lines. Click **Open file** by the path to read it in
**Workspace** when MFX has local access to it. On narrow panels the action can
move to the next row. Long paths in read headers and Changes retain the filename.
Numbered search excerpts are grouped by file
and contiguous line range. Source excerpts use syntax highlighting when the
file can be identified. Bash commands that change files, such as `rm` or
`sed -i`, appear in **Execution**. **Exploration** displays the two most recent
results and waits about a second before replacing an older result. Each new
turn clears the list. Use **Workspace → Explored** for the activity tree.
**Changes** follows the most recently edited file. Press Enter in **Changes**
to browse **Follow latest**, **All files** and individual files with Up and
Down. Press Esc to return to section
navigation. Selecting a file pins its diff until you select **Follow latest**.
Each section has its
own scroll position. Click its header to collapse or expand it. With the
panel focused, Up and Down move between sections, Left and Right collapse
or expand the selected section, and Page Up and Page Down scroll it.
On short terminals, the focused section gets preview space first. Click a
section header or use Up and Down to bring its preview into view.
Execution uses up to four rows for operations. Exploration and Changes share
the rest of the preview space when both have content. When only one has a
preview, it gets more room.
Manually scrolling **Changes** pauses it on the selected diff. The other
sections continue to update. Select **Follow latest** to catch up with the agent.

Open `/panel workspace` and select **All files**, **Changed** or **Explored**
in the directory header. With the panel focused, Left and Right cycle those
views. All files browses the local working directory.
Changed shows Git changes or, when Git is unavailable, edits recorded by
the session. Explored shows paths the agent accessed in the current turn.
Remote threads offer Changed and Explored.

Opening a file collapses the **Directory** tree. Open files stay listed at
the bottom. Click **Directory** or the arrow beside the file's **×** to
switch between the tree and the open file. Click **×** to close that file.
Select **Content**, **Diff** or **Activity** in the file's horizontal menu.
Left and Right also cycle the menu when the panel has focus. Activity shows
counts of operations on that path in the current turn.
Use **Find** or Ctrl+F to filter the tree or search a file. Moving back to
Live preserves the Workspace view and its scroll position.

Click a Markdown link to a local file, such as
`[README](file:///home/user/project/README.md)`, to preview the file in the
**Files** tab. Click a tool result to inspect its arguments, status and
available output. Long results appear progressively as you inspect them.
You can also open this inspector by clicking an operation in
**Execution**, the heading of a search result in **Exploration**, or an operation in a
file's **Activity** view. The inspector updates when the selected tool
finishes. Press Esc or click **Back** to restore the previous view and its
scroll position. Use `/panel outputs` to reopen the last inspected output.
If an extension has opened an Outputs tab, the command selects that area.
Workspace edit cards in the transcript continue to open the
diff directly. Relative links such
as `[README](docs/README.md)` resolve from
the current thread's working directory. A failed open displays a brief notice
with the path. Click a filename to switch files and its **×** to close it.
The full path wraps below the tab list. When it takes up too much space,
it scrolls together with the file.
Scroll over the file to read more or over the list to switch through open
files. Click the scrollbar track to jump or drag its thumb to scroll.
Click inside the panel to send Page Up and Page Down to the file, or click
the transcript to page through the conversation again.
Closing the last file shows the current turn's activity when available.
Closing the last open item otherwise hides the panel. On very narrow terminals the
preview fills the screen. Click **↔** in the header to
change the panel width, or drag the divider. The preview renders Markdown
and highlights recognized code formats based on the filename. It reads up to
512 KiB from each file.

Drag over the preview with the left mouse button and right-click to copy the
selection, just as in the transcript. A link ending in `#L42` opens at
source line 42. For a range such as `#L42-L50`, the preview jumps to the
first line. Markdown links with a line fragment open the highlighted source.
Open previews check for disk changes periodically and reuse their rendered
rows while the file contents stay the same.

### Browse Files And Turn Activity

Open `/panel files` to see **This turn** when there is no file preview.
The tree groups the agent's reads, searches, matches and edits by path.
The latest path is highlighted in the tree. Click a file to open its preview.
An open preview stays selected as activity arrives.

The tree uses `⌕` for search, `≡` for read or metadata, `✎` for edits,
`☷` for listing, `+` for creation and `−` for deletion. A number beside
an icon counts repeated activity. A spinner marks a running operation, and
`↳ NAME` identifies activity from a subagent. Native file deletions are
reported after they are applied. Simple `rm` and `rmdir` calls identify
their explicit targets.

Click **Directory** to browse the local thread's working directory. The
tree loads each folder when expanded. Use **This turn** or **Show all** to
switch views, and **Back** to return to an open preview.

Click **Find** or press Ctrl+F in **Files** to filter the loaded tree or
search the open file. Enter jumps to the next text match in a file.
Esc closes Find, or closes the panel when Files has focus.
Opening a file from the activity tree marks read ranges in blue and search
matches in purple, both beside the source and along the right edge of the
panel. MFX can mark workspace reads, simple `cat`, `head`, `tail` and
`sed -n` calls, and searches that report line numbers or return text that
matches a unique line in the file.

For example, a prompt that runs `cat README.md`, `sed -n '1,20p' README.md`
and `rg -n 'setup' src` shows two reads next to `README.md` and **Searched**
next to `src` and each matching file whose path is in the tool output. MFX
also marks matching paths returned by native workspace tools. For shell
searches, it recognizes output with file prefixes such as `rg -n`, filename
lists such as `grep -l`, positive per-file counts such as `grep -rc`, and
`rg --json`. A `wc -l` call records a read, `stat` records a metadata
lookup, and a simple `find` records the directory and the paths it returns.
For example, `find src -name '*.py' -newer pyproject.toml 2>/dev/null`
keeps the returned files in the activity tree and suppresses stderr.
Bash calls with
ambiguous paths, pipelines or scripts count as shell activity. A recognized
`sed -i` command is labeled **Edit command**. Workspace edit tools report
applied edits directly. The panel counts timeouts, skipped commands and
unattributed commands with nonzero exit codes separately.

Activity remains visible after the run finishes and resets when the next
root run starts. A resumed run keeps the activity already seen by the
current MFX instance. The tree starts with live events observed after
attaching.

The transcript shows input tokens, output tokens and cache hit for each
observed model response that reports those counters. `/usage` also shows the
latest cached token count and the input and output totals reported since
attaching. To add the latest usage to a status bar, register a field that
reads `context.usage` in an mfx extension.

`/extensions` lists the Agent extensions enabled for new runs in the current
thread, including extensions installed by its factory or preset. With an
older daemon, it shows the configured names when agent inspection provides
them. mfx's own UI extensions are configured separately.

## Review Tool Approvals

An approval request opens a dialog above the prompt, with the agent and tool
name. Press Esc or choose **Later** to defer the request. Run `/approvals`
to reopen it. When the service provides a verified file preview, MFX shows a
colored diff in the right panel beside the dialog. Large diffs fill in
progressively. You can scroll the rendered lines while the rest loads, and the
panel status indicates when rendering is still in progress.

Choose **Approve** or **Deny**, with optional feedback. MFX closes the diff
after the decision and presents the next request in the batch. The run
continues automatically after the last decision. On reconnect, MFX can finish
continuing a run whose approval decisions are already recorded. When the
service requires recovery, type `continue` in the prompt to resume the saved
run. Use `/approvals` if a tool decision is still pending. In an idle session
that needs no recovery, `continue` is sent as a regular prompt.

Approvals remain visible with subagent activity hidden. Child-run notices
identify the requesting subagent. The current service can review checkpoints
owned by the session's registered agent.

## Follow Subagents And Background Tasks

MFX shows a collapsed card for each observed subagent run. Click a card to
inspect its tools, messages and nested subagents. Click a tool row to expand its
result preview. Cards summarize the run state, observed tool count and elapsed
time when available. Background task progress updates one line per task.

Run `/config` to set subagent activity to **Collapsed**, **Expanded**, or
**Hidden**. MFX saves the setting in the active configuration file and applies
it immediately. On reconnect, the service snapshot restores active cards and
tools. Completed subagent timelines are local to the current observation.

## Configure And Extend mfx

mfx reads `~/.msgflux/mfx.toml`. Pass `--mfx-config PATH` to use a different
file. The default accent is msgFlux yellow, `#ffc300`. Extension factories are
selected by name in the terminal configuration.

```toml
accent = "#ffc300"
subagents = "collapsed"

[extensions.project]
factory = "my_mfx_extensions:setup"
options = { label = "Project" }
```

Put `my_mfx_extensions` in a Python package installed in the environment
that runs mfx. This extension adds a `/project` command, a keyboard shortcut,
and a widget above the editor.

```python
from pathlib import Path

from msgflux.tui.extensions import ExtensionAPI


def setup(mfx: ExtensionAPI, *, label: str = "Project") -> None:
    def project_name(context):
        return Path(context.thread.cwd).name if context.thread.cwd else "unbound"

    def command(argument, context):
        return f"{argument or label} · {project_name(context)}"

    mfx.register_command(
        "project",
        command,
        description="Show the current project",
        complete=lambda prefix, context: ["Workspace", "Project"],
    )
    mfx.register_shortcut("alt-p", lambda context: command("", context))
    mfx.register_widget(
        "project", lambda context, width: [f"{label} · {project_name(context)}"]
    )
```

The command's argument suggestions appear after `/project `. Command and
shortcut handlers can be async. Return a string to add a transcript entry,
or call `context.notify(text)` to update the status. Widget renderers return
plain text rows. `register_observer(callback)` gives a synchronous callback
the current context on each snapshot or live event. Use observers to maintain
extension state that commands and widgets can read. A snapshot replaces the
previous view and has `context.event is None`.

To distribute an extension, publish its setup function in the
`msgflux.mfx_extensions` entry point group. Users enable an installed entry
point by adding its name under `[extensions]` without a `factory` field.
The factory runs in the terminal process. Agent extensions continue to run in
the Agent Service and can be configured independently.

### Format Tool Activity

Use `register_tool_formatter` with a tool's registered name to format its
arguments and result in the transcript. Each synchronous callback returns
plain text, or `None` to use the default preview. Arguments are decoded from
JSON when available. Result callbacks receive the service value, which may be
a structured value in a live event or serialized text in a saved thread.

```python
def setup(mfx):
    def format_path(arguments):
        if isinstance(arguments, dict):
            return arguments.get("path")

    def format_read(content):
        if isinstance(content, str):
            return f"{len(content.splitlines())} lines"

    mfx.register_tool_formatter("read", arguments=format_path, result=format_read)
```

This extension displays the requested path inside the `read` call and the
line count below it. Tool execution errors keep their default display. The
built-in Bash preview shows a bounded excerpt with exit or timeout details.

### Present A Tool As Progress

Use `register_tool_presenter` to decide what a completed tool call adds to the
transcript. The callback receives decoded arguments, the result, and any error
reported by the service. MFX runs the callback for live completions and for
calls restored from a thread snapshot. Saved results may be serialized text
and may lack a separate error field.

```python
from msgflux.tui.extensions import ToolMessage


def setup(mfx):
    def present_progress(outcome):
        if outcome.error is None and outcome.result == "recorded":
            if isinstance(outcome.arguments, dict):
                note = outcome.arguments.get("note")
                if isinstance(note, str):
                    return ToolMessage(note)
        return None

    mfx.register_tool_presenter("report_progress", present_progress, show_pending=False)
```

This extension displays the `note` from a successful `report_progress` call
as an assistant progress message. It keeps the usual card for other results.
`ToolMessage(None)` hides the call entirely. Return `ToolFailure(text)` to
display an error carried inside the result as a failed card. Set
`show_pending=False` to wait for completion before showing anything.

MFX installs the `send_user_message` presenter through this API by default.
An extension can replace any existing registration by passing `replace=True`.
Progress messages stay with their turn and are excluded from `/copy`, which
copies the last final answer.

### Open Content In The Side Panel

The experimental `register_panel(scheme, handler)` API opens a tab when the
user clicks a Markdown link with that URI scheme. The file preview is
registered by default for `file://` links using the same API.

```python
from msgflux.tui.panels import PanelArea, PanelContent, PanelTab


def setup(mfx):
    mfx.register_panel_area(
        PanelArea("notes", "Notes", "Note", "Open a notes link to preview it here.")
    )

    def open_notes(uri, context):
        def render(width, accent):
            return PanelContent(("Review the workspace", "Run the focused tests"))

        return PanelTab(key=uri, title="Notes", render=render, area="notes")

    mfx.register_panel("notes", open_notes)
```

With this extension enabled, `/panel notes` selects the new **Notes** area.
Clicking `[Open notes](notes://current)` opens its preview there. The area
appears after the built-in areas and participates in Tab and Shift+Tab
navigation. A narrow header uses the supplied short label.

A `PanelTab` uses **Files** by default. Set `area="outputs"` or
`area="changes"` to route previews to another built-in area.
Set `contextual=True` on a `PanelArea` to include it in the header only while
selected. For example, an area registered as
`PanelArea("details", "Details", "Info", "", contextual=True)` remains
available through `/panel details` and links, and Tab skips it when cycling.
Set `directory_header=True` to use the area's default view as a collapsible
directory and list open previews at the bottom, as **Workspace** does.
Opening the same key replaces its content and keeps the scroll position.
The host provides resizing, paging, mouse scrolling, text selection and
copying for every preview.

The handler receives the URI and current thread context and can be async.
Renderers receive the available width and accent color. `PanelContent` can
also supply a heading, status text and a zero-based target row. Set
`jump=True` on the tab to scroll to that target when opened. An optional
async `refresh` callback returns `True` when the display needs to redraw.
The host calls it periodically while the tab is open.
Set `reset_scroll_on_option=False` when the tab manages separate scroll
positions for its own options.
Set `on_scroll` to react when the user moves the viewport. For example,
Live uses this callback to pin the preview while you scroll.
`PanelContent.row_actions` maps rendered content rows to keys handled by
`PanelTab.select_option`. Use `None` for a row without an action. For example,
`PanelContent(("First result", "Details"), row_actions=("first", None))`
makes the first row selectable and leaves the second available as plain text.
`PanelContent(("Read excerpt", "Match"), activity_spans=((range(0, 1), "#8ABFE5"),))`
marks the first rendered row as a read and adds a blue marker to the scrollbar
when the content scrolls.
`PanelContent.menu_choices` puts options side by side in the menu heading
and highlights the key in `selected_choice`. For example, set
`menu_choices=(PanelOption("all", "All files", short_label="All"),)` and
`selected_choice="all"` to show a selectable view with a compact label.
`PanelTab.move_menu_selection` can handle Left and Right for that menu.

### Compose A Side Panel Area

Pass a `default_view` factory to `register_panel_area` to show content as
soon as the user opens an area. The factory receives the current thread
context and creates a view for that session. A view can contain several
`PanelSection` objects with independent collapse and scroll state.

```python
from msgflux.tui.panels import PanelArea, PanelContent, PanelSection, PanelTab


def setup(mfx):
    def overview(context):
        def session(width, accent):
            return PanelContent((context.thread.thread_id,))

        def checks(width, accent):
            return PanelContent(("Ready for review.",))

        return PanelTab(
            key="overview",
            title="Overview",
            render=lambda width, accent: PanelContent(()),
            area="overview",
            sections=(
                PanelSection(tab=PanelTab("overview-session", "Session", session),
                             preferred=4),
                PanelSection(tab=PanelTab("overview-checks", "Checks", checks)),
            ),
        )

    mfx.register_panel_area(
        PanelArea("overview", "Overview", "View", ""),
        default_view=overview,
    )
```

`/panel overview` displays the current thread ID above a review section.
`preferred=4` gives the Session section up to four rows, including its
header, before distributing extra space to Checks. Use unique section keys
so mouse and keyboard actions reach the intended view.
`preferred_height` can supply a height that changes with the content.
For example, `preferred_height=lambda: 2` requests a header and one content
row. Return `None` to use the section's regular sizing rules.

### Update The Status Bars

Use `register_status` to add fields to either status bar. Set `interval` in
seconds to refresh the field while the terminal is idle. Without an interval,
the field is evaluated when the screen redraws.

```python
from itertools import cycle

from msgflux.tui.extensions import ExtensionAPI


def setup(mfx: ExtensionAPI) -> None:
    labels = cycle(("Work", "Staging"))
    mfx.register_status(
        "environment", lambda context: next(labels), placement="top", interval=5
    )
    mfx.register_status(
        "agent", lambda context: context.thread.agent_id, placement="bottom"
    )
```

This rotates the upper field every five seconds and shows the current agent in
the lower field. The render callbacks return one line of plain text.
