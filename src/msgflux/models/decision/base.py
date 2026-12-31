"""Shared HTTP runtime for Decision models.

Decision models evaluate a shared ``state`` against named typed
``questions`` and return one typed ``answer`` per question with probabilities.
They do not generate text and have no streaming surface.

The same runtime also exposes the decision adapter path used by
``msgflux.nn.Agent``: when called with compiled chat artifacts (``messages``,
``system_prompt``, ``generation_schema``), the adapter derives the shared
state and one independent question per signature output field, then returns a
structured response with one rich answer per field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Union

from msgflux.core.dotdict import dotdict
from msgflux.data.types.base import MediaType
from msgflux.models.cache import generate_cache_key
from msgflux.models.decision.adapter import (
    build_decision_request,
    build_output_from_answers,
)
from msgflux.models.decision.api import (
    DecisionAPIAdapter,
    canonical_questions,
    normalize_questions,
)
from msgflux.models.decision.primitives import DecisionQuestion
from msgflux.models.http_transport import HTTPTransport
from msgflux.models.model_credentials import ModelCredentialResolver
from msgflux.models.openai_compatible import OpenAICompatibleHTTPModel
from msgflux.models.response import ModelResponse
from msgflux.models.types import DecisionModel
from msgflux.models.usage import UsageCodec, default_usage_codec


def _materialize_state_sync(value: Any) -> Any:
    if isinstance(value, MediaType):
        return value()
    if isinstance(value, Mapping):
        return {key: _materialize_state_sync(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_materialize_state_sync(item) for item in value]
    return value


async def _materialize_state_async(value: Any) -> Any:
    if isinstance(value, MediaType):
        return await value.acall()
    if isinstance(value, Mapping):
        return {
            key: await _materialize_state_async(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [await _materialize_state_async(item) for item in value]
    return value


class DecisionHTTPModel(OpenAICompatibleHTTPModel, DecisionModel):
    """Shared direct-HTTP runtime for Decision providers."""

    api_adapter: DecisionAPIAdapter | type[DecisionAPIAdapter] | None = None
    usage_codec: UsageCodec = default_usage_codec

    def __init__(
        self,
        model_id: str,
        *,
        base_url: Optional[str] = None,
        enable_cache: Optional[bool] = False,
        cache_size: Optional[int] = 128,
        retry: Optional[Any] = None,
        http_transport: Optional[Union[HTTPTransport, type[HTTPTransport]]] = None,
        credential_resolver: Optional[ModelCredentialResolver] = None,
    ):
        super().__init__()
        self.model_id = model_id
        self.sampling_params = {"base_url": base_url or self._get_base_url()}
        self.sampling_run_params = {}
        self.enable_cache = enable_cache
        self.cache_size = cache_size
        self.retry = retry
        if http_transport is not None:
            self.http_transport = http_transport
        self._set_credential_resolver(credential_resolver)
        if self.api_adapter is None:
            raise TypeError(f"{type(self).__name__} must define `api_adapter`")
        self._initialize()

    @property
    def adapter(self) -> DecisionAPIAdapter:
        adapter = self.api_adapter
        if isinstance(adapter, type):
            adapter = adapter()
            self.api_adapter = adapter
        if not isinstance(adapter, DecisionAPIAdapter):
            raise TypeError(
                "`api_adapter` must be a DecisionAPIAdapter instance or class"
            )
        return adapter

    # ------------------------------------------------------------------
    # Wire execution
    # ------------------------------------------------------------------

    def _execute_request(
        self,
        *,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dotdict:
        self._raise_if_aborted()
        prepared = self.adapter.prepare_request(
            self,
            state=state,
            questions=questions,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        response = self.http_transport.request(
            self,
            prepared.endpoint,
            headers=prepared.headers,
            json=prepared.json,
        )
        self._raise_if_aborted()
        return self.adapter.decode_response(
            self,
            response.json(),
            questions=questions,
        )

    async def _aexecute_request(
        self,
        *,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dotdict:
        self._raise_if_aborted()
        prepared = self.adapter.prepare_request(
            self,
            state=state,
            questions=questions,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        response = await self.http_transport.arequest(
            self,
            prepared.endpoint,
            headers=prepared.headers,
            json=prepared.json,
        )
        self._raise_if_aborted()
        return self.adapter.decode_response(
            self,
            response.json(),
            questions=questions,
        )

    def _build_metadata(self, decoded: dotdict) -> dotdict:
        metadata = dotdict(
            {
                "model": {
                    "provider": self.provider,
                    "model_id": self.model_id,
                    "api_mode": "decision",
                }
            }
        )
        resolved_model = decoded.get("model")
        if isinstance(resolved_model, str) and resolved_model:
            if resolved_model != self.model_id:
                metadata.model["resolved_model"] = resolved_model
        usage = self.usage_codec.normalize(decoded.get("usage"))
        if usage is not None:
            metadata.usage = usage
        for extra_key in (
            "annotations",
            "search_results",
            "fetched_results",
            "provider",
        ):
            value = decoded.get(extra_key)
            if value is not None:
                metadata[extra_key] = value
        return metadata

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate(
        self,
        *,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        output_paths: Mapping[str, tuple[str, ...]] | None = None,
    ) -> ModelResponse:
        normalized = normalize_questions(questions)
        cache_key = None
        if self.enable_cache and self._response_cache:
            cache_key = generate_cache_key(
                state=state,
                questions=canonical_questions(normalized),
                extra_body=dict(extra_body) if extra_body else None,
            )
            hit, cached_response = self._response_cache.get(cache_key)
            if hit:
                return cached_response

        decoded = self._execute_request(
            state=state,
            questions=normalized,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        response = self._build_response(decoded, output_paths=output_paths)
        if cache_key is not None and self._response_cache:
            self._response_cache.set(cache_key, response)
        return response

    async def _agenerate(
        self,
        *,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        output_paths: Mapping[str, tuple[str, ...]] | None = None,
    ) -> ModelResponse:
        normalized = normalize_questions(questions)
        cache_key = None
        if self.enable_cache and self._response_cache:
            cache_key = generate_cache_key(
                state=state,
                questions=canonical_questions(normalized),
                extra_body=dict(extra_body) if extra_body else None,
            )
            hit, cached_response = self._response_cache.get(cache_key)
            if hit:
                return cached_response

        decoded = await self._aexecute_request(
            state=state,
            questions=normalized,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        response = self._build_response(decoded, output_paths=output_paths)
        if cache_key is not None and self._response_cache:
            self._response_cache.set(cache_key, response)
        return response

    def _build_response(
        self,
        decoded: dotdict,
        *,
        output_paths: Mapping[str, tuple[str, ...]] | None = None,
    ) -> ModelResponse:
        response = ModelResponse()
        answers = decoded.answers
        if output_paths is not None:
            response.set_response_type("structured")
            response.add(build_output_from_answers(answers, output_paths))
        else:
            response.set_response_type("decision")
            response.add(answers)
        response.set_metadata(self._build_metadata(decoded))
        return response

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def _resolve_request(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion] | None,
        *,
        messages: Any,
        system_prompt: str | None,
        prefilling: Any,
        stream: bool,
        generation_schema: Any,
        tool_catalog: Any,
    ) -> tuple[Any, dict[str, DecisionQuestion], dict[str, tuple[str, ...]] | None]:
        if stream:
            raise ValueError("Decision models do not support streaming")
        if prefilling is not None:
            raise ValueError("Decision models do not support prefilling")
        if tool_catalog is not None:
            raise ValueError(
                "Decision models cannot call tools directly; they return "
                "typed decisions instead. Call a chat completion model for "
                "tool execution."
            )
        adapter_mode = questions is None
        if adapter_mode:
            if state is not None:
                raise ValueError(
                    "Pass either `state` + `questions` or compiled Agent "
                    "`messages` + `generation_schema`, not both"
                )
            if messages is None or generation_schema is None:
                raise ValueError(
                    "Decision models require `state` and `questions`, or "
                    "Agent `messages` and `generation_schema`"
                )
            request_state, request_questions, output_paths = build_decision_request(
                messages=messages,
                system_prompt=system_prompt,
                generation_schema=generation_schema,
                provider=self.provider,
            )
            return request_state, request_questions, output_paths
        if messages is not None or generation_schema is not None:
            raise ValueError(
                "Pass either `state` + `questions` or compiled Agent "
                "`messages` + `generation_schema`, not both"
            )
        if system_prompt is not None:
            raise ValueError(
                "`system_prompt` is only accepted with compiled Agent inputs; "
                "include instructions inside `state` in direct mode"
            )
        if state is None:
            raise ValueError("Decision models require a `state`")
        return state, dict(questions), None

    def __call__(
        self,
        state: Any = None,
        questions: Mapping[str, DecisionQuestion] | None = None,
        *,
        messages: Any = None,
        system_prompt: str | None = None,
        prefilling: Any = None,
        stream: bool = False,
        generation_schema: Any = None,
        tool_catalog: Any = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> ModelResponse:
        request_state, request_questions, output_paths = self._resolve_request(
            state,
            questions,
            messages=messages,
            system_prompt=system_prompt,
            prefilling=prefilling,
            stream=stream,
            generation_schema=generation_schema,
            tool_catalog=tool_catalog,
        )
        materialized_state = _materialize_state_sync(request_state)
        return self._generate(
            state=materialized_state,
            questions=request_questions,
            extra_body=extra_body,
            extra_headers=extra_headers,
            output_paths=output_paths,
        )

    async def acall(
        self,
        state: Any = None,
        questions: Mapping[str, DecisionQuestion] | None = None,
        *,
        messages: Any = None,
        system_prompt: str | None = None,
        prefilling: Any = None,
        stream: bool = False,
        generation_schema: Any = None,
        tool_catalog: Any = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> ModelResponse:
        request_state, request_questions, output_paths = self._resolve_request(
            state,
            questions,
            messages=messages,
            system_prompt=system_prompt,
            prefilling=prefilling,
            stream=stream,
            generation_schema=generation_schema,
            tool_catalog=tool_catalog,
        )
        materialized_state = await _materialize_state_async(request_state)
        return await self._agenerate(
            state=materialized_state,
            questions=request_questions,
            extra_body=extra_body,
            extra_headers=extra_headers,
            output_paths=output_paths,
        )


__all__ = ["DecisionHTTPModel"]
