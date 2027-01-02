from msgflux.models.model_credentials import (
    ModelCredentialResolver,
    ResolvedModelCredentials,
)


class _InjectedResolver(ModelCredentialResolver):
    def resolve(self, owner):
        return ResolvedModelCredentials(headers={"Authorization": "Bearer injected"})


def test_custom_resolver_skips_initial_api_key_environment_check(monkeypatch):
    from msgflux.models.providers.groq import GroqChatCompletion

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    resolver = _InjectedResolver()
    model = GroqChatCompletion(
        model_id="openai/gpt-oss-20b", credential_resolver=resolver
    )

    assert model.credential_resolver is resolver


def test_codex_preserves_injected_resolver(monkeypatch, tmp_path):
    from msgflux.models.providers.openai_codex import (
        OpenAICodexChatCompletion,
        CodexCredentialResolver,
    )

    resolver = _InjectedResolver()
    model = OpenAICodexChatCompletion(
        "gpt-5.6",
        auth_file=tmp_path / "missing-auth.json",
        credential_resolver=resolver,
    )

    assert model.credential_resolver is resolver
    default_model = OpenAICodexChatCompletion(
        "gpt-5.6", auth_file=tmp_path / "missing-auth.json"
    )
    assert isinstance(default_model.credential_resolver, CodexCredentialResolver)


def test_response_cache_is_partitioned_by_execution_account(monkeypatch):
    from msgflux.models.providers.groq import GroqChatCompletion
    from msgflux.runtime.context import ExecutionScope, execution_context

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    model = GroqChatCompletion(model_id="openai/gpt-oss-20b", enable_cache=True)
    kwargs = {"messages": [{"role": "user", "content": "same prompt"}]}
    with execution_context(scope=ExecutionScope(account_name="work")):
        key, cached = model._lookup_cache(kwargs)
        assert cached is None
        model._store_cache(key, "work response")
    with execution_context(scope=ExecutionScope(account_name="personal")):
        personal_key, cached = model._lookup_cache(kwargs)
        assert personal_key != key
        assert cached is None
    with execution_context(scope=ExecutionScope(account_name="work")):
        assert model._lookup_cache(kwargs) == (key, "work response")


def test_disabled_response_cache_skips_key_generation(monkeypatch):
    from msgflux.models.chat import openai_compatible
    from msgflux.models.providers.groq import GroqChatCompletion

    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def unexpected_key(**_kwargs):
        raise AssertionError("disabled cache generated a key")

    monkeypatch.setattr(openai_compatible, "generate_cache_key", unexpected_key)
    model = GroqChatCompletion(model_id="openai/gpt-oss-20b", enable_cache=False)
    key, cached = model._lookup_cache({"messages": []})
    assert key is None and cached is None
    model._store_cache(key, "response")
    assert model._response_cache is None
