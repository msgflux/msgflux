from io import BytesIO

import msgspec
import pytest

from msgflux.nn.extensions import ToolOutputOffloadExtension
from msgflux.nn.hooks.events import AfterTool
from msgflux.runtime.shell_capture import ShellOutputCapture
from msgflux.runtime.tool_results import LocalToolResultStore
from msgflux.tools.shell import ShellCommandResult, ShellResult


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize(
    "batch, preview_bytes",
    [
        ("sparse", 2048),
        ("dense", 2048),
        ("dense", 0),
        ("skipped", 2048),
        ("skipped", 0),
    ],
)
def test_large_shell_batches_preserve_useful_previews(
    tmp_path, incremental, batch, preview_bytes
):
    first = ShellCommandResult(
        status="exited", returncode=0, stdout="🌍 important\n", stderr="warning\n"
    )
    other = (
        ShellCommandResult(
            status="not_executed",
            stderr="Batch output limit exhausted; command not executed.",
        )
        if batch == "skipped"
        else ShellCommandResult(
            status="exited", returncode=0, stdout="second\n" if batch == "dense" else ""
        )
    )
    original = ShellResult(results=(first, *(other for _ in range(2048))))
    store = LocalToolResultStore(tmp_path)
    options = {"max_inline_bytes": 32 * 1024, "preview_bytes": preview_bytes}

    if incremental:
        capture = ShellOutputCapture(store, max_capture_bytes=1_000_000, **options)

        def stream(text):
            data = text.encode()
            return BytesIO(data), 0, len(data)

        result = capture._finish(
            [
                (part.status, part.returncode, stream(part.stdout), stream(part.stderr))
                for part in original.results
            ]
        )
    else:
        extension = ToolOutputOffloadExtension(store, **options)
        outcome = AfterTool(tool_call_id="call", tool_name="bash", result=original)
        result = extension.hooks()[0].handle(outcome).result

    reference = result.output_reference
    assert reference is not None
    assert (
        msgspec.json.decode(b"".join(store.iter_bytes(reference)), type=ShellResult)
        == original
    )
    preview_size = sum(
        len(part.stdout.encode()) + len(part.stderr.encode()) for part in result.results
    )
    assert preview_size <= preview_bytes
    if not preview_bytes:
        assert preview_size == 0
    elif batch == "dense":
        assert result.results[0].stdout == "🌍"
        assert result.results[0].stderr == "w"
        assert result.results[1].stdout == "s"
        assert preview_size == preview_bytes
    elif batch == "skipped":
        assert result.results[0].stdout == "🌍"
        assert result.results[1] == other
    else:
        assert result.results[0] == first
