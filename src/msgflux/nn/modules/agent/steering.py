"""Run-scoped user input admission and final-response continuation."""

from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.chat_messages import ChatMessages
from msgflux.exceptions import TaskPauseRequestedError, _GuardInterrupt
from msgflux.nn.events import _SilentTurnEnd
from msgflux.runtime.agent_inbox.base import _USER_CONTENT_SOURCES
from msgflux.runtime.agent_run import get_agent_run
from msgflux.runtime.events import EventType, emit_event


class _SteeringContinuation(msgspec.Struct):
    messages: Any


class AgentSteeringMixin:
    def _process_model_response(self, message, model_response, **inputs):
        while True:
            result = self._process_model_response_step(
                message, model_response, **inputs
            )
            if not isinstance(result, _SteeringContinuation):
                return result
            inputs["messages"] = result.messages
            try:
                model_response = self._execute_model(**inputs)
            except _GuardInterrupt as error:
                model_response = self._guard_model_response(error.response)

    async def _aprocess_model_response(self, message, model_response, **inputs):
        while True:
            result = await self._aprocess_model_response_step(
                message, model_response, **inputs
            )
            if not isinstance(result, _SteeringContinuation):
                return result
            inputs["messages"] = result.messages
            try:
                model_response = await self._aexecute_model(**inputs)
            except _GuardInterrupt as error:
                model_response = self._guard_model_response(error.response)

    def _emit_intermediate_answer(self, response):
        if self._has_output_settlement_hooks():
            return
        emit_event(EventType.MESSAGE_START, {"buffered": False})
        emit_event(EventType.MESSAGE_END, {"content": response})

    def _attach_steering_stream_result(self, stream, result, prefix):
        if isinstance(result, _SilentTurnEnd):
            stream._silent_completion_reason = result.stop_reason
            return
        # The original stream already carries the public presentation envelope.
        # A linked response contributes its value, not a second nested envelope.
        if self.config.get("return_messages", False) and isinstance(result, dict):
            result = result["response"]
        stream._set_continuation(result, output_prefix=prefix)

    def _open_steering(self):
        inbox = self._get_effective_agent_inbox()
        if inbox is not None:
            inbox.open_user_messages()

    def _schedule_truncated_response_retry(
        self, messages, response_type, output, metadata, *, forced
    ):
        limit = self.config.get("truncated_response_retries", 0)
        if (
            not limit
            or forced
            or response_type != "text_generation"
            or not isinstance(output, str)
            or not isinstance(metadata, Mapping)
            or metadata.get("output_limit_reached") is not True
        ):
            return False
        run = get_agent_run()
        if run is None:
            return False
        used = run.get_extension("truncated_response_retries", 0)
        if used >= limit:
            return False
        nudge = (
            "Your previous response reached the output token limit. "
            "Continue from where it stopped without repeating the text already written."
        )
        if isinstance(messages, ChatMessages):
            messages.add_user(nudge)
        else:
            messages.append({"role": "user", "content": nudge})
        run.set_extension("truncated_response_retries", used + 1)
        run.set_extension(
            "truncated_response_prefix",
            run.get_extension("truncated_response_prefix", "") + output,
        )
        return True

    @staticmethod
    def _truncated_response_prefix():
        run = get_agent_run()
        return run.get_extension("truncated_response_prefix") if run else None

    @staticmethod
    def _compose_truncated_response(output):
        run = get_agent_run()
        if run is None or not isinstance(output, str):
            return output
        return run.extension_state.pop("truncated_response_prefix", "") + output

    def _seal_steering(self, messages, *, force=False):
        inbox = self._get_effective_agent_inbox()
        if inbox is None:
            return True
        return inbox.close_user_messages(
            only_if_empty=not force,
            consumed_ids=self._inbox_receipt_ids(messages),
        )

    def _pending_steering_ids(self, messages):
        inbox = self._get_effective_agent_inbox()
        consumed = self._inbox_receipt_ids(messages)
        return {
            notice.notification_id
            for notice in inbox.peek()
            if notice.source in _USER_CONTENT_SOURCES
            and notice.notification_id not in consumed
        }

    def _require_steering_delivery(self, pending, messages):
        if not pending.intersection(self._inbox_receipt_ids(messages)):
            raise TaskPauseRequestedError(
                message="Accepted steering is pending but could not be delivered. "
                "Resume after releasing its inbox claim or updating notification hooks."
            )

    def _drain_pending_controls(self, messages, runtime_vars):
        inbox = self._get_effective_agent_inbox()
        if inbox is None:
            return
        if not any(notice.source == "control" for notice in inbox.peek()):
            return
        # Completion is the final safe boundary for run-scoped controls. Deliver
        # them now so a late pause/interrupt stops this run instead of the next.
        self._drain_inbox_into_messages(messages, vars=runtime_vars)

    async def _adrain_pending_controls(self, messages, runtime_vars):
        inbox = self._get_effective_agent_inbox()
        if inbox is None:
            return
        if not any(notice.source == "control" for notice in inbox.peek()):
            return
        await self._adrain_inbox_into_messages(messages, vars=runtime_vars)

    def _ready_to_complete(self, messages, runtime_vars, *, force=False):
        if self._seal_steering(messages, force=force):
            if not force:
                self._drain_pending_controls(messages, runtime_vars)
            return True
        pending = self._pending_steering_ids(messages)
        self._drain_inbox_into_messages(messages, vars=runtime_vars)
        self._require_steering_delivery(pending, messages)
        # Persist both the preceding answer and the accepted input before asking
        # again. Existing receipt ACKs run only after this checkpoint succeeds.
        self._checkpoint_save(messages, runtime_vars)
        return False

    async def _aready_to_complete(self, messages, runtime_vars, *, force=False):
        if self._seal_steering(messages, force=force):
            if not force:
                await self._adrain_pending_controls(messages, runtime_vars)
            return True
        pending = self._pending_steering_ids(messages)
        await self._adrain_inbox_into_messages(messages, vars=runtime_vars)
        self._require_steering_delivery(pending, messages)
        await self._acheckpoint_save(messages, runtime_vars)
        return False
