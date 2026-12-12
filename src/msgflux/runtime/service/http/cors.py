"""HTTP-only CORS policy for the AgentService routes."""

from msgflux.runtime.service.http.compression import add_vary

_METHODS = (b"GET", b"POST", b"PUT", b"OPTIONS")
_HEADERS = (
    b"authorization",
    b"content-type",
    b"last-event-id",
    b"traceparent",
    b"tracestate",
    b"baggage",
    b"accept",
    b"accept-language",
    b"content-language",
)


def _valid_preflight(method, requested):
    return method in _METHODS and all(
        item.strip().lower() in _HEADERS
        for item in requested.split(b",")
        if item.strip()
    )


def _grant_origin(headers, grant, wildcard):
    if not wildcard:
        add_vary(headers, b"Origin")
    if grant:
        headers.append((b"access-control-allow-origin", grant))


def cors_middleware(app, origins):
    allowed = frozenset(origin.encode() for origin in origins)
    wildcard = b"*" in allowed

    async def cors(scope, receive, send):
        headers = dict(scope["headers"])
        origin = headers.get(b"origin")
        if not origin:
            return await app(scope, receive, send)
        grant = b"*" if wildcard else origin if origin in allowed else None

        method = headers.get(b"access-control-request-method")
        if scope["method"] == "OPTIONS" and method is not None:
            requested = headers.get(b"access-control-request-headers", b"")
            valid = grant and _valid_preflight(method, requested)
            fields = []
            if valid:
                _grant_origin(fields, grant, wildcard)
                fields.extend(
                    [
                        (b"access-control-allow-methods", b", ".join(_METHODS)),
                        (b"access-control-allow-headers", b", ".join(_HEADERS)),
                        (b"access-control-max-age", b"600"),
                    ]
                )
            await send(
                {
                    "type": "http.response.start",
                    "status": 204 if valid else 400,
                    "headers": fields,
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        async def wrapped(message):
            if message["type"] == "http.response.start":
                _grant_origin(message["headers"], grant, wildcard)
                if grant:
                    message["headers"].append(
                        (b"access-control-expose-headers", b"WWW-Authenticate")
                    )
            await send(message)

        await app(scope, receive, wrapped)

    return cors
