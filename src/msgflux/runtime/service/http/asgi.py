"""ASGI primitives for the fixed AgentService JSON and event-stream protocol."""

import asyncio
import inspect
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import aclosing
from typing import get_type_hints
from urllib.parse import parse_qs, parse_qsl

import msgspec

from msgflux.runtime.service.http.auth import (
    AUTH_IDENTITY_SCOPE_KEY,
    DEFAULT_ROUTE_AUTH,
    PUBLIC_ROUTE_AUTH,
    AuthIdentity,
)
from msgflux.runtime.service.http.records import ErrorResponse
from msgflux.runtime.service.http.serialization import encode_json

_MAX_BODY_BYTES = 10_000_000
MAX_QUERY_FIELDS = 64
_SSE_HEADERS = (
    (b"content-type", b"text/event-stream"),
    (b"cache-control", b"no-cache"),
    (b"x-accel-buffering", b"no"),
)


def _header_bytes(value: bytes | str) -> bytes:
    return value.encode("latin-1") if isinstance(value, str) else value


def _normalize_headers(
    headers: Iterable[tuple[bytes | str, bytes | str]],
) -> list[tuple[bytes, bytes]]:
    return [
        (_header_bytes(name).lower(), _header_bytes(value)) for name, value in headers
    ]


def _merge_headers(
    defaults: Iterable[tuple[bytes, bytes]],
    overrides: Iterable[tuple[bytes, bytes]],
) -> list[tuple[bytes, bytes]]:
    override_list = list(overrides)
    overridden = {name.lower() for name, _ in override_list}
    return [
        (name, value) for name, value in defaults if name.lower() not in overridden
    ] + override_list


class Response(msgspec.Struct, frozen=True):
    content: bytes
    status_code: int = 200
    on_sent: Callable[[], None] | None = None
    allow: bytes | None = None
    headers: tuple[tuple[bytes | str, bytes | str], ...] = ()

    async def send(self, _receive, send):
        defaults = []
        if self.status_code != 204:
            defaults = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(self.content)).encode()),
            ]
        if self.allow:
            defaults.append((b"allow", self.allow))
        if self.status_code == 401:
            defaults.append((b"www-authenticate", b"Bearer"))
        headers = _merge_headers(defaults, _normalize_headers(self.headers))
        await send(
            {
                "type": "http.response.start",
                "status": self.status_code,
                "headers": headers,
            }
        )
        await send({"type": "http.response.body", "body": self.content})
        if self.on_sent is not None:
            self.on_sent()


def error(code: str, message: str, status_code: int) -> Response:
    return Response(encode_json(ErrorResponse(code, message)), status_code)


async def _disconnected(receive):
    while (await receive())["type"] != "http.disconnect":
        pass


class EventStream(msgspec.Struct, frozen=True):
    iterator: AsyncGenerator[bytes, None]
    headers: tuple[tuple[bytes | str, bytes | str], ...] = ()

    async def _write(self, send):
        headers = _merge_headers(_SSE_HEADERS, _normalize_headers(self.headers))
        async with aclosing(self.iterator):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": headers,
                }
            )
            async for chunk in self.iterator:
                await send(
                    {"type": "http.response.body", "body": chunk, "more_body": True}
                )
                del chunk
            await send({"type": "http.response.body", "body": b""})

    async def send(self, receive, send):
        # Idle watchers need a receive task even if no more events are published.
        # A cancellation inside send must still close the suspended iterator.
        writer = asyncio.create_task(self._write(send))
        listener = asyncio.create_task(_disconnected(receive))
        try:
            done, _ = await asyncio.wait(
                (writer, listener), return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            writer.cancel()
            listener.cancel()
            await asyncio.gather(writer, listener, return_exceptions=True)


class _TooLargeError(Exception):
    pass


async def _body(receive, headers):
    length = headers.get(b"content-length", b"0")
    if not length.isdigit():
        raise ValueError("Invalid Content-Length")
    if int(length) > _MAX_BODY_BYTES:
        raise _TooLargeError
    chunks = None
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        chunk = message.get("body", b"")
        if (len(chunks) if chunks else 0) + len(chunk) > _MAX_BODY_BYTES:
            raise _TooLargeError
        if chunks is None:
            if not message.get("more_body"):
                # bytes() reuses immutable ASGI chunks and protects borrowed buffers.
                return bytes(chunk)
            chunks = bytearray()
        chunks.extend(chunk)
        if not message.get("more_body"):
            return chunks


def parse_query_pairs(
    query_string: bytes,
    *,
    max_fields: int = MAX_QUERY_FIELDS,
) -> list[tuple[str, str]]:
    """Parse query string bytes into ordered ``(name, value)`` pairs.

    Duplicate names are preserved. The parser enforces the same field limit as
    the host router by default and raises ``ValueError`` for invalid encoding
    or too many fields.
    """
    if not isinstance(query_string, bytes):
        raise TypeError("query_string must be bytes")
    if not query_string:
        return []
    try:
        return parse_qsl(
            query_string.decode(),
            keep_blank_values=True,
            errors="strict",
            max_num_fields=max_fields,
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError("Invalid query string") from error


def _uses_identity_injection(template, auth, parameters, hints) -> bool:
    if hints.get("identity") is not AuthIdentity:
        return False
    if auth is PUBLIC_ROUTE_AUTH:
        raise ValueError("Public routes cannot inject an AuthIdentity handler argument")
    if any(
        segment.startswith("{") and segment[1:-1] == "identity"
        for segment in template.split("/")[1:]
    ):
        raise ValueError(
            "Route path parameter `identity` conflicts with AuthIdentity injection"
        )
    identity_parameter = parameters.get("identity")
    if identity_parameter is None or identity_parameter.kind not in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        raise TypeError(
            "AuthIdentity-injected handlers must accept `identity` by keyword"
        )
    return True


class _Route:
    """Compile typed body and keyword-only query arguments once at registration."""

    def __init__(
        self,
        template,
        handler,
        *,
        raw_query: bool = False,
        auth=DEFAULT_ROUTE_AUTH,
    ):
        self.template = template
        self.handler = handler
        self.raw_query = raw_query
        self.auth = auth
        hints = get_type_hints(handler)
        parameters = inspect.signature(handler).parameters
        self.decoder = msgspec.json.Decoder(hints["data"]) if "data" in hints else None
        self.include_headers = "headers" in hints
        self.include_identity = _uses_identity_injection(
            template, auth, parameters, hints
        )
        if raw_query:
            if "query_string" not in hints:
                raise ValueError(
                    "raw_query route handlers must declare `query_string: bytes`"
                )
            if hints["query_string"] is not bytes:
                raise TypeError(
                    "raw_query route handlers must annotate `query_string: bytes`"
                )
            query_parameter = parameters.get("query_string")
            if query_parameter is None or query_parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise TypeError(
                    "raw_query route handlers must accept `query_string` by keyword"
                )
            self.query = {}
        else:
            injected = set()
            if self.decoder is not None:
                injected.add("data")
            if self.include_headers:
                injected.add("headers")
            if self.include_identity:
                injected.add("identity")
            self.query = {
                name: hints[name]
                for name, param in parameters.items()
                if param.kind == inspect.Parameter.KEYWORD_ONLY and name not in injected
            }

    async def call(self, scope, receive, params):  # noqa: C901
        try:
            if self.decoder is not None:
                raw = await _body(receive, dict(scope["headers"]))
                if raw is None:
                    return None
                params["data"] = self.decoder.decode(raw)
                # Drop the body before session loading can suspend. Shrink our
                # assembly buffer first to reduce allocator retention on large POSTs.
                if isinstance(raw, bytearray):
                    raw.clear()
                del raw
            if self.include_headers:
                params["headers"] = dict(scope["headers"])
            if self.include_identity:
                params["identity"] = scope.get(AUTH_IDENTITY_SCOPE_KEY)
            if self.raw_query:
                params["query_string"] = scope.get("query_string", b"")
            elif self.query and scope.get("query_string"):
                values = parse_qs(
                    scope["query_string"].decode(),
                    keep_blank_values=True,
                    errors="strict",
                    max_num_fields=MAX_QUERY_FIELDS,
                )
                for name, kind in self.query.items():
                    if name in values:
                        (value,) = values[name]
                        params[name] = msgspec.convert(value, type=kind, strict=False)
        except _TooLargeError:
            return error("http_error", "The HTTP request is unsupported", 413)
        except ValueError:
            return error("invalid_request", "The request is invalid", 422)
        return await self.handler(**params)


class Router:
    """Match literal segments first with full-path backtracking to parameters."""

    def __init__(self):
        self.children = {}
        self.parameter = None
        self.methods = {}

    def route(  # noqa: C901
        self,
        method,
        template,
        *,
        raw_query: bool = False,
        auth=DEFAULT_ROUTE_AUTH,
    ):
        if not isinstance(raw_query, bool):
            raise TypeError("`raw_query` must be a boolean")
        if (
            auth is not DEFAULT_ROUTE_AUTH
            and auth is not PUBLIC_ROUTE_AUTH
            and not callable(getattr(auth, "authenticate", None))
        ):
            raise TypeError("`auth` must be a RouteAuth policy or PUBLIC_ROUTE_AUTH")

        def register(handler):
            segments = template.split("/")[1:]
            if raw_query and any(
                segment.startswith("{") and segment[1:-1] == "query_string"
                for segment in segments
            ):
                raise ValueError(
                    "Route path parameter `query_string` conflicts with "
                    "raw_query injection"
                )
            node = self
            for segment in segments:
                part = segment
                if part.startswith("{"):
                    name = part[1:-1]
                    if node.parameter not in (None, name):
                        raise ValueError(f"Conflicting path parameters in {template}")
                    node = node.children.get(None)
                else:
                    node = node.children.get(part)
                if node is None:
                    break
            else:
                if method in node.methods:
                    raise ValueError(f"Duplicate route {method} {template}")
            route = _Route(template, handler, raw_query=raw_query, auth=auth)
            node = self
            for segment in segments:
                part = segment
                if part.startswith("{"):
                    node.parameter = part[1:-1]
                    part = None
                if part not in node.children:
                    node.children[part] = Router()
                node = node.children[part]
            node.methods[method] = route
            return handler

        return register

    def match(self, scope):
        path = scope["path"]
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        parts = path.removesuffix("/").split("/")[1:]
        return self._match(parts, 0, {}, scope["method"])

    def _match(self, parts, index, params, method):  # noqa: C901
        if index == len(parts):
            route = self.methods.get(method)
            if route is not None:
                return route, params, tuple(self.methods)
            if self.methods:
                return None, params, tuple(self.methods)
            return None, {}, ()
        part = parts[index]
        fallback_methods = []
        fallback_params = {}
        literal = self.children.get(part)
        if literal is not None:
            route, matched_params, methods = literal._match(
                parts, index + 1, params, method
            )
            if route is not None:
                return route, matched_params, methods
            if methods:
                fallback_methods.extend(methods)
                fallback_params = matched_params
        if self.parameter and part:
            parameter_node = self.children.get(None)
            if parameter_node is not None:
                route, matched_params, methods = parameter_node._match(
                    parts,
                    index + 1,
                    {**params, self.parameter: part},
                    method,
                )
                if route is not None:
                    return route, matched_params, methods
                if methods:
                    fallback_methods.extend(methods)
                    if not fallback_params:
                        fallback_params = matched_params
        if fallback_methods:
            return None, fallback_params, tuple(dict.fromkeys(fallback_methods))
        return None, {}, ()


async def lifespan(receive, send, close, startup=None):
    if (await receive())["type"] != "lifespan.startup":
        raise RuntimeError("Expected ASGI lifespan.startup")
    if startup is not None:
        try:
            await startup()
        except BaseException as startup_error:
            if close is not None:
                try:
                    await close()
                except Exception as cleanup_error:
                    startup_error.add_note(
                        "Service cleanup after startup failure also failed: "
                        f"{cleanup_error}"
                    )
            if isinstance(startup_error, Exception):
                await send(
                    {
                        "type": "lifespan.startup.failed",
                        "message": "Service startup failed",
                    }
                )
            raise
    try:
        await send({"type": "lifespan.startup.complete"})
        if (await receive())["type"] != "lifespan.shutdown":
            raise RuntimeError("Expected ASGI lifespan.shutdown")
    finally:
        if close is not None:
            try:
                await close()
            except Exception:
                await send(
                    {
                        "type": "lifespan.shutdown.failed",
                        "message": "Service cleanup failed",
                    }
                )
                raise
    await send({"type": "lifespan.shutdown.complete"})
