"""Service extension registration, lifecycle, headers, and discovery contracts."""

import asyncio
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.runtime.service.extensions import (
    GROUP,
    ServiceExtension,
    ServiceExtensionCatalog,
    ServiceExtensionConfig,
)
from msgflux.runtime.service.http import EventStream, Response, create_service_app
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
    service = Mock(aclose=AsyncMock())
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
    service = Mock(aclose=AsyncMock())
    app = create_service_app(
        service, token="secret", close_service=True, extensions=[extension]
    )
    receive = AsyncMock(side_effect=[{"type": "lifespan.startup"}])
    send = AsyncMock()
    with pytest.raises(RuntimeError, match="startup failed"):
        await app({"type": "lifespan"}, receive, send)
    assert extension.startup_calls == 1
    assert extension.close_calls == 1
    service.aclose.assert_not_awaited()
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


def test_manifest_parses_selected_service_extensions_and_builds_factory(tmp_path):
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
    extensions = _make_manifest_extensions(manifest, tmp_path)
    assert len(extensions) == 1
    assert extensions[0].name == "demo"
    assert extensions[0].label == "configured"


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
