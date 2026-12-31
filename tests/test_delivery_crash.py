"""Terminate a real dispatcher without running Python or SQLite cleanup."""

import asyncio
import os
import subprocess
import sys

import pytest

from msgflux.runtime.service import DeliveryPolicy, SQLiteServiceStore
from tests.test_thread_delivery import _enqueue, _make


async def _crash(path, boundary):
    store = SQLiteServiceStore(path)
    service, _ = _make(store)
    await service.open_thread("main", thread_id="t")
    if boundary == "claimed":

        async def stop(*args):
            os._exit(71)

        service._steer_thread = stop
    else:

        def stop_after_commit(item, status, *args, **kwargs):
            assert status == "delivered"
            assert store.get("t", item.delivery_id) is not None
            os._exit(72)

        store.finish_delivery = stop_after_commit
    await _enqueue(service)
    await asyncio.sleep(5)
    raise AssertionError("dispatcher did not reach crash boundary")


@pytest.mark.parametrize(
    "boundary,code,budget,expected",
    [
        ("claimed", 71, 2, "dispatching"),
        ("claimed", 71, 1, "dead_letter"),
        ("committed", 72, 1, "delivered"),
    ],
)
def test_process_crash_at_admission(tmp_path, boundary, code, budget, expected):
    path = tmp_path / "journal.db"
    child = subprocess.run(  # noqa: S603 - fixed test module and current interpreter
        [
            sys.executable,
            "-c",
            "import asyncio, sys; from tests.test_delivery_crash import _crash; asyncio.run(_crash(*sys.argv[1:]))",
            str(path),
            boundary,
        ],
        check=False,
        timeout=30,
    )
    assert child.returncode == code
    store = SQLiteServiceStore(path)
    try:
        (item,) = store.list_deliveries()
        assert item.status == "dispatching"
        policy = DeliveryPolicy(max_attempts=budget)
        lease_end = item.updated_at + 60
        assert store.claim_delivery(lease_end - 1, policy=policy)[0] is None
        retry, _ = store.claim_delivery(lease_end, policy=policy)
        (after,) = store.list_deliveries()
        assert after.status == expected
        if expected == "dispatching":
            assert retry.delivery_id == item.delivery_id
            assert retry.attempts == 2
        else:
            assert retry is None
            assert after.attempts == 1
            if expected == "delivered":
                assert after.run_id == store.get("t", item.delivery_id).receipt.run_id
            else:
                assert after.last_error == "lease_expired"
    finally:
        store.close()
