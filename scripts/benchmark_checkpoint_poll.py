"""Measure SQLite checkpoint reads with the writer in a separate process."""

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from benchmark_event_memory import _rss_bytes, positive

from msgflux.data.stores import CheckpointCursor, SQLiteCheckpointStore

_RUN = ("benchmark", "thread", "run")
_ITEMS_PER_TURN = 4


def _message(role, index, size, *, nested):
    user = role == "user"
    prefix = "prompt" if user else "answer"
    text = f"{prefix} {index}:" + ("x" if user else "y") * size
    item = {
        "type": "message",
        "role": role,
        "item_id": f"b{index}" if user else f"c{index}",
        "content": text,
    }
    if nested:
        item["content"] = [
            {"type": "text", "text": text},
            {"type": "text", "text": f"part{index}"},
        ]
        item["metadata"] = {
            "model": {"name": "model", "usage": {"prompt": 42, "generated": 123}},
            "flags": ["a", "b", "c"],
        }
    return item


def _turn_items(count, size, *, paused, nested=False):
    turns = count // _ITEMS_PER_TURN
    for i in range(turns):
        last = i == turns - 1
        turn = {"type": "turn", "turn_id": _RUN[2] if last else f"r{i}", "index": i}
        yield {**turn, "event": "start", "item_id": f"a{i}"}
        yield _message("user", i, size, nested=nested)
        yield _message("assistant", i, size, nested=nested)
        yield {
            **turn,
            "event": "pause" if paused and last else "complete",
            "item_id": f"d{i}",
        }


def _seed(path, args):
    store = SQLiteCheckpointStore(path, item_codec=args.item_codec)
    try:
        if args.restore:
            paused = args.restore == "resume"
            items = list(
                _turn_items(
                    args.items, args.payload_bytes, paused=paused, nested=args.nested
                )
            )
            status = "paused" if paused else "completed"
        else:
            items = [
                {
                    "role": "user",
                    "item_id": str(i),
                    "content": f"{i}:" + "x" * args.payload_bytes,
                }
                for i in range(args.items)
            ]
            status = "completed" if args.admission else "running"
        commit = store.commit_state(
            *_RUN, {"status": status, "messages": {"items": items}}
        )
        return commit.state["_checkpoint"]["stream_id"]
    finally:
        store.close()


def _agent_reader(store, args):
    from unittest.mock import Mock  # noqa: PLC0415

    from msgflux.chat_messages import ChatMessages  # noqa: PLC0415
    from msgflux.nn import Agent  # noqa: PLC0415
    from msgflux.runtime.context import ExecutionScope  # noqa: PLC0415
    from msgflux.runtime.service import AgentService, AgentSession  # noqa: PLC0415

    agent = Agent(
        name=_RUN[0],
        model=Mock(model_type="chat_completion"),
        checkpoint_store=store,
    )
    if args.admission:
        session = AgentSession(agent)
        if session.namespace != _RUN[0]:
            raise RuntimeError("Unexpected checkpoint namespace")

        return lambda: AgentService._validate_new_input(session, _RUN[1])

    scope = ExecutionScope(namespace=_RUN[0], thread_id=_RUN[1], run_id=_RUN[2])

    def restore():
        if args.restore == "resume":
            result = agent._try_resume_from_checkpoint(None, scope=scope)
            messages = result["messages"]
            if len(messages) != args.items + 1 or messages[-1]["event"] != "resume":
                raise RuntimeError("Expected the last turn to resume")
        else:
            messages, _, _ = agent._continue_thread_from_checkpoint(
                messages=ChatMessages(),
                vars={},
                model_preference=None,
                thread_id=_RUN[1],
                run_id="next",
            )
            if len(messages) != args.items or messages[-1]["event"] != "complete":
                raise RuntimeError("Expected a complete previous conversation")

    return restore


def _reader(store, cursor, args):
    if args.admission or args.restore:
        return _agent_reader(store, args)

    def read():
        page = store.read_commits(*_RUN, after=None if args.snapshot else cursor)
        if page.cursor != cursor or page.events:
            raise RuntimeError("Unexpected checkpoint position")
        if args.snapshot:
            if len(page.snapshot["messages"]["items"]) != args.items:
                raise RuntimeError("Incomplete snapshot")
        elif page.snapshot is not None:
            raise RuntimeError("Unexpected snapshot")

    return read


def _measure(path, args):
    # Keep writer allocations and the first full snapshot out of reconnect RSS.
    stream_id = subprocess.check_output(  # noqa: S603 - this script seeds a private DB
        [
            sys.executable,
            __file__,
            "--seed",
            str(path),
            "--item-codec",
            args.item_codec,
            "--items",
            str(args.items),
            "--payload-bytes",
            str(args.payload_bytes),
            *(["--admission"] if args.admission else []),
            *(["--restore", args.restore] if args.restore else []),
            *(["--nested"] if args.nested else []),
        ],
        text=True,
    ).strip()
    database_bytes = path.stat().st_size
    cursor = CheckpointCursor(*_RUN, stream_id, 1)
    store = SQLiteCheckpointStore(path, item_codec=args.item_codec)

    try:
        read = _reader(store, cursor, args)
        conn = store._conn
        if args.cache_kib:
            conn.execute(f"PRAGMA cache_size=-{args.cache_kib}")
        cache_size = conn.execute("PRAGMA cache_size").fetchone()[0]
        gc.collect()
        before = _rss_bytes()
        durations = []
        for _ in range(args.reads):
            start = perf_counter_ns()
            read()
            durations.append((perf_counter_ns() - start) / 1e6)
        gc.collect()
        after = _rss_bytes()
        # Diagnostic only. This is not a normal service operation.
        conn.execute("PRAGMA shrink_memory")
        shrunk = _rss_bytes()
        statements = []
        conn.set_trace_callback(statements.append)
        read()
        conn.set_trace_callback(None)
        tracemalloc.start()
        try:
            read()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        item_bytes = conn.execute(
            "SELECT sum(length(CAST(item AS BLOB))) FROM checkpoint_message_items"
        ).fetchone()[0]
    finally:
        store.close()
    return {
        "item_codec": args.item_codec,
        "database_bytes": database_bytes,
        "item_bytes": item_bytes,
        "items": args.items,
        "payload_bytes": args.payload_bytes,
        "reads": args.reads,
        "snapshot": args.snapshot,
        "admission": args.admission,
        "restore": args.restore,
        "nested": args.nested,
        "pragma_cache_size": cache_size,
        "p50_ms": median(durations),
        "p95_ms": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        "rss_before_bytes": before,
        "rss_after_gc_bytes": after,
        "rss_after_shrink_bytes": shrunk,
        "python_peak_bytes": peak,
        "selects_per_read": sum(
            s.lstrip().upper().startswith("SELECT") for s in statements
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--item-codec", choices=("msgpack", "json"), default="msgpack")
    parser.add_argument("--items", type=positive, default=2048)
    parser.add_argument("--payload-bytes", type=positive, default=4096)
    parser.add_argument("--reads", type=positive, default=20)
    parser.add_argument("--cache-kib", type=positive)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", action="store_true")
    mode.add_argument("--admission", action="store_true")
    mode.add_argument(
        "--restore",
        choices=("continue", "resume"),
        help="Restore four items per turn without running a model",
    )
    parser.add_argument(
        "--nested",
        action="store_true",
        help="Include multipart content and nested model metadata in restored messages",
    )
    args = parser.parse_args()
    if args.nested and not args.restore:
        parser.error("--nested requires --restore")
    if args.restore and args.items % _ITEMS_PER_TURN:
        parser.error("--restore requires --items to be a multiple of four")
    if args.seed:
        sys.stdout.write(_seed(args.seed, args))
        return
    with tempfile.TemporaryDirectory() as directory:
        result = _measure(Path(directory) / "checkpoint.db", args)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
