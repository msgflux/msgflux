"""Service extension registration, lifecycle, headers, and discovery contracts."""

import asyncio
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import msgspec
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.runtime.service.extensions import (
    GROUP,
    ServiceExtension,
    ServiceExtensionCatalog,
    ServiceExtensionConfig,
)
from msgflux.runtime.service.http import (
    MAX_QUERY_FIELDS,
    PUBLIC_ROUTE_AUTH,
    AuthIdentity,
    EventStream,
    Response,
    Router,
    create_service_app,
    parse_query_pairs,
)
from msgflux.runtime.service.http.config import ServiceHTTPConfig
from msgflux.runtime.service.local.manifest import load_service_manifest
from msgflux.runtime.service.local.runner import _make_manifest_extensions
from tests.service_asgi import asgi_client

_AUTH = {"Authorization": "Bearer secret"}


class _DummyExtension(ServiceExtension):
    def __init__(self, name="dummy", *, headers=((b"x-extension", b"yes"),)):
        self.name = name
        self.headers = headers
        self.service = None
        self.startup_calls = 0
        self.close_calls = 0

    def on_register(self, service):
        self.service = service

    def register_http(self, router):
        headers = self.headers

        @router.route("GET", "/ext/ping")
        async def ping() -> Response:
            return Response(b'{"ok":true}', headers=headers)

    async def on_startup(self):
        self.startup_calls += 1

    async def aclose(self):
        self.close_calls += 1


class _CustomResponse:
    async def send(self, _receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 201,
                "headers": [
                    (b"content-type", b"text/plain"),
                    (b"x-custom-response", b"yes"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b"custom"})


@pytest.mark.asyncio
async def test_extension_route_is_absent_until_selected_and_supports_headers():
    service = Mock()
    plain_app = create_service_app(service, token="secret")
    async with asgi_client(plain_app) as client:
        missing = await client.get("/ext/ping", headers=_AUTH)
        assert missing.status_code == 404

    extension = _DummyExtension()
    app = create_service_app(service, token="secret", extensions=[extension])
    async with asgi_client(app) as client:
        response = await client.get("/ext/ping", headers=_AUTH)
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert response.headers["content-type"] == "application/json"
    assert response.headers["x-extension"] == "yes"
    assert extension.service is service


@pytest.mark.asyncio
async def test_raw_query_route_receives_query_string_bytes_without_host_parsing():
    class RawQueryExtension(ServiceExtension):
        name = "raw_query"

        def register_http(self, router):
            @router.route("GET", "/ext/raw-query", raw_query=True)
            async def raw_query(query_string: bytes) -> Response:
                return Response(msgspec.json.encode({"query": query_string.decode()}))

            @router.route("GET", "/ext/raw-query-parsed", raw_query=True)
            async def parsed_query(query_string: bytes) -> Response:
                return Response(
                    msgspec.json.encode({"pairs": parse_query_pairs(query_string)})
                )

    app = create_service_app(
        Mock(),
        token="secret",
        extensions=[RawQueryExtension()],
    )
    async with asgi_client(app) as client:
        raw = await client.get(
            "/ext/raw-query?tag=a&tag=b&empty=",
            headers=_AUTH,
        )
        parsed = await client.get(
            "/ext/raw-query-parsed?tag=a&tag=b&empty=",
            headers=_AUTH,
        )
    assert raw.status_code == 200
    assert raw.json() == {"query": "tag=a&tag=b&empty="}
    assert parsed.status_code == 200
    assert parsed.json() == {"pairs": [["tag", "a"], ["tag", "b"], ["empty", ""]]}


def test_parse_query_pairs_preserves_duplicates_and_enforces_field_limit():
    assert parse_query_pairs(b"tag=a&tag=b&empty=&plus=a+b") == [
        ("tag", "a"),
        ("tag", "b"),
        ("empty", ""),
        ("plus", "a b"),
    ]
    fields = [f"k{index}=v{index}" for index in range(MAX_QUERY_FIELDS)]
    assert len(parse_query_pairs("&".join(fields).encode())) == MAX_QUERY_FIELDS
    with pytest.raises(ValueError, match="Invalid query string"):
        parse_query_pairs("&".join([*fields, "extra=1"]).encode())
    with pytest.raises(ValueError, match="Invalid query string"):
        parse_query_pairs(b"x=%FF")
    with pytest.raises(TypeError, match="bytes"):
        parse_query_pairs("tag=a")  # type: ignore[arg-type]


def test_raw_query_route_requires_bytes_query_string_parameter():
    router = Router()
    with pytest.raises(ValueError, match="query_string"):

        @router.route("GET", "/ext/missing-query-string", raw_query=True)
        async def missing() -> Response:
            return Response(b"{}")

    with pytest.raises(TypeError, match="query_string: bytes"):

        @router.route("GET", "/ext/wrong-query-string", raw_query=True)
        async def wrong(query_string: str) -> Response:
            return Response(b"{}")

    with pytest.raises(TypeError, match="raw_query"):

        @router.route("GET", "/ext/bad-raw-flag", raw_query=1)  # type: ignore[arg-type]
        async def bad_flag() -> Response:
            return Response(b"{}")

    with pytest.raises(TypeError, match="by keyword"):

        @router.route("GET", "/ext/positional-query-string", raw_query=True)
        async def positional_only(query_string: bytes, /) -> Response:
            return Response(b"{}")


def test_raw_query_route_rejects_query_string_path_parameter():
    router = Router()
    with pytest.raises(ValueError, match="query_string"):

        @router.route("GET", "/items/{query_string}", raw_query=True)
        async def collision(query_string: bytes) -> Response:
            return Response(b"{}")

    @router.route("GET", "/items/{item_id}", raw_query=True)
    async def valid(item_id: str, query_string: bytes) -> Response:
        return Response(b"{}")

    route, params, methods = router.match({"path": "/items/item-123", "method": "GET"})
    assert route is not None
    assert params == {"item_id": "item-123"}
    assert methods == ("GET",)


def test_failed_route_registration_does_not_mutate_router_tree():
    router = Router()
    with pytest.raises(TypeError, match="query_string: bytes"):

        @router.route("GET", "/tasks/{wrong}", raw_query=True)
        async def bad(query_string: str) -> Response:
            return Response(b"{}")

    @router.route("GET", "/tasks/{task_id}", raw_query=True)
    async def good(task_id: str, query_string: bytes) -> Response:
        return Response(b"{}")

    route, params, methods = router.match({"path": "/tasks/t1", "method": "GET"})
    assert route is not None
    assert params == {"task_id": "t1"}
    assert methods == ("GET",)


@pytest.mark.asyncio
async def test_route_auth_policy_identity_public_route_and_admin_isolation():
    class HarnessAuth:
        def __init__(self, tokens):
            self.tokens = tokens

        def authenticate(self, headers):
            authorization = headers.get(b"authorization")
            for token, harness_id in self.tokens.items():
                if authorization == f"Bearer {token}".encode():
                    return AuthIdentity(id=harness_id)
            return None

    class AuthExtension(ServiceExtension):
        name = "auth"

        def register_http(self, router):
            @router.route(
                "GET",
                "/ext/protected",
                auth=HarnessAuth({"harness-token": "harness-a"}),
            )
            async def protected(identity: AuthIdentity) -> Response:
                return Response(msgspec.json.encode({"identity": identity.id}))

            @router.route("GET", "/ext/public", auth=PUBLIC_ROUTE_AUTH)
            async def public() -> Response:
                return Response(b'{"public":true}')

            @router.route(
                "POST",
                "/ext/protected-body",
                auth=HarnessAuth({"harness-token": "harness-a"}),
            )
            async def protected_body(data: dict, identity: AuthIdentity) -> Response:
                return Response(
                    msgspec.json.encode({"identity": identity.id, "data": data})
                )

            @router.route(
                "GET",
                "/ext/protected-query",
                auth=HarnessAuth({"harness-token": "harness-a"}),
            )
            async def protected_query(*, identity: AuthIdentity) -> Response:
                return Response(msgspec.json.encode({"identity": identity.id}))

    service = Mock()
    service.threads.return_value = ()
    service.default_agent = "main"
    app = create_service_app(
        service,
        token="admin-token",
        extensions=[AuthExtension()],
    )
    async with asgi_client(app) as client:
        public = await client.get("/ext/public")
        admin_on_ext = await client.get(
            "/ext/protected",
            headers={"Authorization": "Bearer admin-token"},
        )
        ext_on_native = await client.get(
            "/v1/health",
            headers={"Authorization": "Bearer harness-token"},
        )
        protected = await client.get(
            "/ext/protected",
            headers={"Authorization": "Bearer harness-token"},
        )
        native = await client.get(
            "/v1/health",
            headers={"Authorization": "Bearer admin-token"},
        )
        unauthenticated_invalid_body = await client.post(
            "/ext/protected-body",
            content=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        authenticated_invalid_body = await client.post(
            "/ext/protected-body",
            content=b"{not-json",
            headers={
                "Authorization": "Bearer harness-token",
                "Content-Type": "application/json",
            },
        )
        protected_body = await client.post(
            "/ext/protected-body",
            json={"ok": True},
            headers={"Authorization": "Bearer harness-token"},
        )
        duplicate_auth = await client.get(
            "/ext/protected",
            headers=[
                ("Authorization", "Bearer harness-token"),
                ("Authorization", "Bearer wrong-token"),
            ],
        )
        query_cannot_override_identity = await client.get(
            "/ext/protected-query?identity=attacker",
            headers={"Authorization": "Bearer harness-token"},
        )
    assert public.status_code == 200
    assert public.json() == {"public": True}
    assert admin_on_ext.status_code == 401
    assert ext_on_native.status_code == 401
    assert protected.status_code == 200
    assert protected.json() == {"identity": "harness-a"}
    assert native.status_code == 200
    assert unauthenticated_invalid_body.status_code == 401
    assert authenticated_invalid_body.status_code == 422
    assert protected_body.status_code == 200
    assert protected_body.json() == {"identity": "harness-a", "data": {"ok": True}}
    assert duplicate_auth.status_code == 401
    assert query_cannot_override_identity.status_code == 200
    assert query_cannot_override_identity.json() == {"identity": "harness-a"}


@pytest.mark.asyncio
async def test_identity_injection_is_explicit_and_typed_query_names_work():
    class HarnessAuth:
        def authenticate(self, headers):
            if headers.get(b"authorization") == b"Bearer harness-token":
                return AuthIdentity(id="harness-a")
            return None

    class TypedExtension(ServiceExtension):
        name = "typed"

        def register_http(self, router):
            @router.route("GET", "/ext/items/{identity}")
            async def item(identity: str) -> Response:
                return Response(msgspec.json.encode({"identity": identity}))

            @router.route("GET", "/ext/typed-query")
            async def typed_query(*, query_string: str) -> Response:
                return Response(msgspec.json.encode({"query_string": query_string}))

            @router.route(
                "GET",
                "/ext/typed-identity-query",
                auth=HarnessAuth(),
            )
            async def typed_identity_query(*, identity: str) -> Response:
                return Response(msgspec.json.encode({"identity": identity}))

    service = Mock()
    service.threads.return_value = ()
    service.default_agent = "main"
    app = create_service_app(
        service,
        token="admin-token",
        extensions=[TypedExtension()],
    )
    async with asgi_client(app) as client:
        path_identity = await client.get(
            "/ext/items/item-1",
            headers={"Authorization": "Bearer admin-token"},
        )
        typed_query_string = await client.get(
            "/ext/typed-query?query_string=hello",
            headers={"Authorization": "Bearer admin-token"},
        )
        typed_identity_query = await client.get(
            "/ext/typed-identity-query?identity=from-query",
            headers={"Authorization": "Bearer harness-token"},
        )
    assert path_identity.status_code == 200
    assert path_identity.json() == {"identity": "item-1"}
    assert typed_query_string.status_code == 200
    assert typed_query_string.json() == {"query_string": "hello"}
    assert typed_identity_query.status_code == 200
    assert typed_identity_query.json() == {"identity": "from-query"}


@pytest.mark.asyncio
async def test_duplicate_authorization_rejected_before_custom_policy():
    calls = []

    class AcceptingAuth:
        def authenticate(self, headers):
            calls.append(headers)
            return AuthIdentity(id="accepted")

    class AcceptExtension(ServiceExtension):
        name = "accept-auth"

        def register_http(self, router):
            @router.route("GET", "/ext/accept", auth=AcceptingAuth())
            async def accept(identity: AuthIdentity) -> Response:
                return Response(msgspec.json.encode({"identity": identity.id}))

    service = Mock()
    service.threads.return_value = ()
    service.default_agent = "main"
    app = create_service_app(
        service,
        token="admin-token",
        extensions=[AcceptExtension()],
    )
    duplicate_headers = httpx2.Headers(
        [
            ("Authorization", "Bearer one-token"),
            ("Authorization", "Bearer another-token"),
        ]
    )
    async with asgi_client(app) as client:
        duplicate = await client.get("/ext/accept", headers=duplicate_headers)
        accepted = await client.get(
            "/ext/accept",
            headers={"Authorization": "Bearer one-token"},
        )
    assert duplicate.status_code == 401
    assert len(calls) == 1
    assert accepted.status_code == 200
    assert accepted.json() == {"identity": "accepted"}


def test_identity_injection_contract_is_validated_at_registration():
    router = Router()

    with pytest.raises(ValueError, match="identity"):

        @router.route("GET", "/items/{identity}")
        async def path_collision(identity: AuthIdentity) -> Response:
            return Response(b"{}")

    with pytest.raises(TypeError, match="identity"):

        @router.route("GET", "/ext/positional-identity")
        async def positional_identity(identity: AuthIdentity, /) -> Response:
            return Response(b"{}")

    with pytest.raises(ValueError, match="Public routes"):

        @router.route("GET", "/ext/public-identity", auth=PUBLIC_ROUTE_AUTH)
        async def public_identity(identity: AuthIdentity) -> Response:
            return Response(b"{}")


def test_route_auth_policy_must_be_callable_or_public():
    router = Router()
    with pytest.raises(TypeError, match="RouteAuth"):

        @router.route("GET", "/ext/bad-auth", auth=object())
        async def bad_auth() -> Response:
            return Response(b"{}")


@pytest.mark.asyncio
async def test_extension_can_return_custom_response_and_stream_headers():
    class Extension(ServiceExtension):
        name = "custom"

        def register_http(self, router):
            @router.route("GET", "/ext/custom")
            async def custom():
                return _CustomResponse()

            @router.route("GET", "/ext/stream")
            async def stream():
                async def events():
                    yield b"event: message\r\ndata: {}\r\n\r\n"

                return EventStream(events(), headers=((b"x-stream", b"yes"),))

    app = create_service_app(
        Mock(),
        token="secret",
        http_config=ServiceHTTPConfig(compression=False),
        extensions=[Extension()],
    )
    async with asgi_client(app) as client:
        custom = await client.get("/ext/custom", headers=_AUTH)
        stream = await client.get("/ext/stream", headers=_AUTH)
    assert custom.status_code == 201
    assert custom.headers["x-custom-response"] == "yes"
    assert custom.text == "custom"
    assert stream.status_code == 200
    assert stream.headers["content-type"] == "text/event-stream"
    assert stream.headers["x-stream"] == "yes"
    assert stream.text == "event: message\r\ndata: {}\r\n\r\n"


@pytest.mark.asyncio
async def test_extension_literal_route_does_not_shadow_native_parameter_routes():
    class ShadowExtension(ServiceExtension):
        name = "shadow"

        def register_http(self, router):
            @router.route("GET", "/v1/threads/example/custom")
            async def custom() -> Response:
                return Response(b'{"custom":true}')

            @router.route("POST", "/v1/threads/example/runs")
            async def custom_runs() -> Response:
                return Response(b'{"custom_runs":true}')

    service = Mock(runs=AsyncMock(return_value=()))
    app = create_service_app(service, token="secret", extensions=[ShadowExtension()])
    async with asgi_client(app) as client:
        custom = await client.get("/v1/threads/example/custom", headers=_AUTH)
        native = await client.get("/v1/threads/example/runs", headers=_AUTH)
        extension_runs = await client.post("/v1/threads/example/runs", headers=_AUTH)
        wrong_method = await client.post("/v1/threads/example/custom", headers=_AUTH)
        wrong_both = await client.put("/v1/threads/example/runs", headers=_AUTH)
    assert custom.status_code == 200
    assert custom.json() == {"custom": True}
    assert native.status_code == 200
    assert native.json() == {"runs": []}
    service.runs.assert_awaited_once_with("example")
    assert extension_runs.status_code == 200
    assert extension_runs.json() == {"custom_runs": True}
    assert wrong_method.status_code == 405
    assert wrong_method.headers["allow"] == "GET"
    assert wrong_both.status_code == 405
    assert set(wrong_both.headers["allow"].split(", ")) == {"GET", "POST"}


@pytest.mark.asyncio
async def test_extension_startup_cancellation_closes_owned_service():
    class CancellingExtension(_DummyExtension):
        async def on_startup(self):
            await super().on_startup()
            raise asyncio.CancelledError

    extension = CancellingExtension()
    service = Mock(start=AsyncMock(), aclose=AsyncMock())
    app = create_service_app(
        service, token="secret", close_service=True, extensions=[extension]
    )
    receive = AsyncMock(side_effect=[{"type": "lifespan.startup"}])
    send = AsyncMock()
    with pytest.raises(asyncio.CancelledError):
        await app({"type": "lifespan"}, receive, send)
    assert extension.startup_calls == 1
    assert extension.close_calls == 1
    service.aclose.assert_awaited_once()
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_response_and_event_stream_header_overrides():
    sent = []

    async def send(message):
        sent.append(message)

    await Response(
        b"ok",
        headers=(
            (b"content-type", b"text/plain"),
            (b"x-test", b"yes"),
        ),
    ).send(None, send)
    headers = dict(sent[0]["headers"])
    assert headers[b"content-type"] == b"text/plain"
    assert headers[b"content-length"] == b"2"
    assert headers[b"x-test"] == b"yes"

    sent.clear()

    async def events():
        yield b"data: ok\r\n\r\n"

    async def idle_receive():
        await asyncio.Event().wait()

    await EventStream(
        events(), headers=((b"cache-control", b"private"), (b"x-stream", b"yes"))
    ).send(idle_receive, send)
    stream_headers = dict(sent[0]["headers"])
    assert stream_headers[b"content-type"] == b"text/event-stream"
    assert stream_headers[b"cache-control"] == b"private"
    assert stream_headers[b"x-stream"] == b"yes"
    assert sent[1]["body"] == b"data: ok\r\n\r\n"


@pytest.mark.asyncio
async def test_extension_lifecycle_runs_with_app_lifespan():
    extension = _DummyExtension()
    service = Mock(start=AsyncMock(), aclose=AsyncMock())
    app = create_service_app(
        service, token="secret", close_service=True, extensions=[extension]
    )
    receive = AsyncMock(
        side_effect=[{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]
    )
    send = AsyncMock()
    await app({"type": "lifespan"}, receive, send)
    assert extension.startup_calls == 1
    assert extension.close_calls == 1
    service.start.assert_awaited_once()
    service.aclose.assert_awaited_once()
    assert [call.args[0]["type"] for call in send.await_args_list] == [
        "lifespan.startup.complete",
        "lifespan.shutdown.complete",
    ]


@pytest.mark.asyncio
async def test_extension_startup_failure_closes_extensions_and_reports_failure():
    class FailingExtension(_DummyExtension):
        async def on_startup(self):
            await super().on_startup()
            raise RuntimeError("startup failed")

    extension = FailingExtension()
    service = Mock(start=AsyncMock(), aclose=AsyncMock())
    app = create_service_app(
        service, token="secret", close_service=True, extensions=[extension]
    )
    receive = AsyncMock(side_effect=[{"type": "lifespan.startup"}])
    send = AsyncMock()
    with pytest.raises(RuntimeError, match="startup failed"):
        await app({"type": "lifespan"}, receive, send)
    assert extension.startup_calls == 1
    assert extension.close_calls == 1
    service.aclose.assert_awaited_once()
    assert send.await_args_list[-1].args[0] == {
        "type": "lifespan.startup.failed",
        "message": "Service startup failed",
    }


def test_extension_validation_rejects_duplicates_and_non_extensions():
    with pytest.raises(TypeError, match="ServiceExtension"):
        create_service_app(Mock(), token="secret", extensions=[object()])
    with pytest.raises(ValueError, match="Duplicate service extension"):
        create_service_app(
            Mock(),
            token="secret",
            extensions=[_DummyExtension("same"), _DummyExtension("same")],
        )
    with pytest.raises(ValueError, match="non-empty"):
        create_service_app(Mock(), token="secret", extensions=[_DummyExtension(" ")])


def _entry(name, factory, *, distribution="test-service-extensions", version="1.0"):
    module, _, attribute = factory.partition(":")
    return SimpleNamespace(
        name=name,
        module=module,
        attr=attribute,
        dist=SimpleNamespace(metadata={"Name": distribution}, version=version),
    )


@pytest.fixture
def service_plugins(monkeypatch):
    entries = []
    imports = []
    factories = {}

    def discover(*, group):
        assert group == GROUP
        return tuple(entries)

    def import_module(name):
        imports.append(name)
        if name not in factories:
            raise ModuleNotFoundError(name)
        module = ModuleType(name)
        module.build = factories[name]
        return module

    monkeypatch.setattr("msgflux.utils.factories.metadata.entry_points", discover)
    monkeypatch.setattr("msgflux.utils.imports.importlib.import_module", import_module)
    return entries, imports, factories


class _CatalogExtension(ServiceExtension):
    def __init__(self, *, label):
        self.name = "internal"
        self.label = label


def test_service_extension_catalog_is_lazy_and_requires_explicit_selection(
    service_plugins,
):
    entries, imports, factories = service_plugins
    entries.extend(
        [
            _entry("zeta", "plugins.zeta:build"),
            _entry("alpha", "plugins.alpha:build"),
        ]
    )
    configured = ServiceExtensionCatalog(
        {"custom": ServiceExtensionConfig(factory="missing.custom:build")}
    )
    assert configured.selected_names() == ("custom",)
    assert [info.name for info in configured.list()] == ["alpha", "custom", "zeta"]
    assert imports == []
    unknown = ServiceExtensionCatalog({"missing": ServiceExtensionConfig()})
    assert unknown.selected_names() == ("missing",)
    with pytest.raises(ValueError, match="Unknown service extension 'missing'"):
        unknown.resolve("missing")

    factories["plugins.alpha"] = lambda *, label: _CatalogExtension(label=label)
    catalog = ServiceExtensionCatalog(
        {"alpha": ServiceExtensionConfig(options={"label": "hello"})}
    )
    catalog.validate()
    assert imports == ["plugins.alpha"]
    extension = catalog.create("alpha")
    assert extension.name == "alpha"
    assert extension.label == "hello"
    assert ServiceExtensionCatalog().selected_names() == ()


@pytest.mark.parametrize("result", [None, object()])
def test_service_extension_catalog_rejects_non_service_extensions(
    service_plugins, result
):
    _entries, _imports, factories = service_plugins
    factories["plugins.bad"] = lambda: result
    catalog = ServiceExtensionCatalog(
        {"bad": ServiceExtensionConfig(factory="plugins.bad:build")}
    )
    with pytest.raises(ValueError, match="must return a ServiceExtension"):
        catalog.create("bad")


def test_service_extension_catalog_rejects_async_factories(service_plugins):
    _entries, _imports, factories = service_plugins

    async def build():
        return _CatalogExtension(label="async")

    factories["plugins.async"] = build
    catalog = ServiceExtensionCatalog(
        {"async": ServiceExtensionConfig(factory="plugins.async:build")}
    )
    with pytest.raises(ValueError, match="factories must be synchronous"):
        catalog.validate()


def test_service_extension_config_is_strict():
    with pytest.raises(msgspec.ValidationError, match="unknown field"):
        msgspec.convert({"unexpected": True}, type=ServiceExtensionConfig)


@pytest.mark.asyncio
async def test_manifest_parses_selected_service_extensions_and_builds_factory(tmp_path):
    module = tmp_path / "demo_service_extension.py"
    module.write_text(
        "from msgflux.runtime.service.extensions import ServiceExtension\n"
        "class Demo(ServiceExtension):\n"
        "    def __init__(self, label):\n"
        "        self.name = 'internal'\n"
        "        self.label = label\n"
        "    def register_http(self, router):\n"
        "        pass\n"
        "def build(label):\n"
        "    return Demo(label)\n"
    )
    config = tmp_path / "config.toml"
    config.write_text(
        "[defaults]\nagent='worker'\n"
        "[agents.worker]\n"
        "factory='tests.test_local_service_runner:local_factory'\n"
        "[service_extensions.demo]\n"
        "factory='demo_service_extension:build'\n"
        "[service_extensions.demo.options]\n"
        "label='configured'\n"
    )
    manifest = load_service_manifest(config, cwd=tmp_path)
    assert manifest.service_extension_catalog.selected_names() == ("demo",)
    assert (
        manifest.service_extension_catalog.resolve("demo").factory
        == "demo_service_extension:build"
    )
    extensions = await _make_manifest_extensions(manifest, tmp_path)
    assert len(extensions) == 1
    assert extensions[0].name == "demo"
    assert extensions[0].label == "configured"


@pytest.mark.asyncio
async def test_manifest_extension_factory_failure_closes_prior_extensions(tmp_path):
    module = tmp_path / "failing_service_extensions.py"
    module.write_text(
        "from pathlib import Path\n"
        "from msgflux.runtime.service.extensions import ServiceExtension\n"
        "class Closing(ServiceExtension):\n"
        "    def __init__(self, label):\n"
        "        self.name = 'internal'\n"
        "        self.label = label\n"
        "    async def aclose(self):\n"
        "        with Path(__file__).with_name('closed.txt').open('a') as stream:\n"
        "            stream.write(self.label + '\\n')\n"
        "def build(label):\n"
        "    return Closing(label)\n"
        "def fail():\n"
        "    raise RuntimeError('factory failed')\n"
    )
    config = tmp_path / "config.toml"
    config.write_text(
        "[defaults]\nagent='worker'\n"
        "[agents.worker]\n"
        "factory='tests.test_local_service_runner:local_factory'\n"
        "[service_extensions.a_first]\n"
        "factory='failing_service_extensions:build'\n"
        "[service_extensions.a_first.options]\n"
        "label='first'\n"
        "[service_extensions.b_second]\n"
        "factory='failing_service_extensions:build'\n"
        "[service_extensions.b_second.options]\n"
        "label='second'\n"
        "[service_extensions.c_fail]\n"
        "factory='failing_service_extensions:fail'\n"
    )
    manifest = load_service_manifest(config, cwd=tmp_path)
    with pytest.raises(ValueError, match="factory failed"):
        await _make_manifest_extensions(manifest, tmp_path)
    assert (tmp_path / "closed.txt").read_text().splitlines() == ["second", "first"]


def test_manifest_rejects_unknown_service_extension_without_import(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        "[defaults]\nagent='worker'\n"
        "[agents.worker]\n"
        "factory='tests.test_local_service_runner:local_factory'\n"
        "[service_extensions.missing]\n"
    )
    with pytest.raises(ValueError, match="Unknown service extension 'missing'"):
        load_service_manifest(config)
