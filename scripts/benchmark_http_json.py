"""Compare HTTPX JSON encoding and the model transport without opening a socket."""

import argparse
import gc
import hashlib
import json
import sys
import tracemalloc
from statistics import median
from time import perf_counter_ns

import httpx2
from benchmark_event_memory import positive

from msgflux.models.transport.http_transport import HTTPTransport


def _request(transport, payload):
    options = transport._request_kwargs(headers={}, json=payload, data=None, files=None)
    return httpx2.Request("POST", "https://example.invalid/responses", **options)


def _digest(request):
    digest = hashlib.sha256()
    for block in request.stream:
        digest.update(block)
    return digest.digest()


def _consume(transport, payload):
    request = _request(transport, payload)
    if sum(map(len, request.stream)) != int(request.headers["content-length"]):
        raise RuntimeError("Incorrect body length")


def measure(items: int, chars: int, rounds: int, short_tail: int = 0) -> dict:
    payload = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"{i}\n" + "x" * chars}],
            }
            for i in range(items)
        ],
        "temperature": 1e-7,
    }
    payload["input"].extend(
        {"type": "message", "role": "user", "content": "continue"}
        for _ in range(short_tail)
    )
    # Injected clients retain the original json= path.
    variants = {"httpx": HTTPTransport(client=object()), "model": HTTPTransport()}
    baseline, candidate = (_request(t, payload) for t in variants.values())
    if baseline.headers != candidate.headers or _digest(baseline) != _digest(candidate):
        raise RuntimeError("HTTP request headers or JSON bytes differ")
    result = {"body_bytes": int(candidate.headers["content-length"])}
    del baseline, candidate
    times = {name: [] for name in variants}
    for index in range(rounds):
        for name in reversed(variants) if index % 2 else variants:
            gc.collect()
            start = perf_counter_ns()
            _consume(variants[name], payload)
            times[name].append((perf_counter_ns() - start) / 1e6)
    for name, transport in variants.items():
        gc.collect()
        tracemalloc.start()
        try:
            _consume(transport, payload)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        result[name] = {"p50_ms": median(times[name]), "python_peak_bytes": peak}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=positive, default=2000)
    parser.add_argument("--chars", type=positive, default=27000)
    parser.add_argument("--short-tail", type=positive, default=0)
    parser.add_argument("--rounds", type=positive, default=7)
    json.dump(measure(**vars(parser.parse_args())), sys.stdout, indent=2)
    sys.stdout.write("\n")
