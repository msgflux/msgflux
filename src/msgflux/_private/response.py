from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
from collections import deque
from concurrent.futures import Future
from contextlib import aclosing
from typing import Any, AsyncGenerator, Literal, Optional, Union

import msgspec

from msgflux._private.chat_items import new_item_id
from msgflux._private.chat_stream_accumulator import ChatStreamAccumulator
from msgflux.exceptions import AbortRequestedError
from msgflux.logger import init_logger

logger = init_logger(__name__)
_STREAM_CONSUMER_OWNERSHIP_LOCK = threading.RLock()
_JOURNAL_BATCH_SIZE = 64


class _StreamReader(msgspec.Struct, eq=False):
    loop: asyncio.AbstractEventLoop
    ready: asyncio.Event
    waiting: bool = False

    def wake(self) -> None:
        # Called under the same lock as the empty check and registration.
        if not self.waiting:
            return
        self.waiting = False
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None  # Worker thread without an event loop.
        if current is self.loop:
            self.ready.set()
        elif not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.ready.set)

    def prepare_wait(self) -> None:
        self.ready.clear()
        self.waiting = True


class _ChannelReader(_StreamReader, kw_only=True):
    pending: deque
    lock: threading.Lock

    async def get(self) -> Any:
        while True:
            with self.lock:
                if self.pending:
                    return self.pending.popleft()
                self.prepare_wait()
            await self.ready.wait()


class _JournalChannel(msgspec.Struct, eq=False):
    """Single-consumer cursor over one kind of reasoning delta."""

    kind: str
    offset: int = 0
    end: int = 0
    closed: bool = False
    reader: _ChannelReader | None = None
    stops: deque | None = None

    def stop(self) -> None:
        # Explicit None chunks delimit reads without adding public events.
        if self.stops is None:
            self.stops = deque()
        self.stops.append(self.end)

    def wake(self) -> None:
        if self.reader is not None:
            self.reader.wake()


class _TerminalMetadata(msgspec.Struct, frozen=True):
    response_type: str | None
    metadata: Any


class StreamFinalState(msgspec.Struct, frozen=True):
    status: Literal["completed", "failed", "interrupted"]
    response_type: str | None
    output: Any
    reasoning: str | None
    reasoning_summary: str | None
    metadata: Any
    error: BaseException | None
    items: list[dict[str, Any]]


class LMStreamEvent(msgspec.Struct, frozen=True, omit_defaults=True):
    """One provider-ordered event produced by a streaming language model."""

    type: Literal[
        "tool.start",
        "tool.update",
        "tool.end",
        "tools.updated",
        "output.delta",
        "output.pending",
        "output.classified",
        "commentary.delta",
        "reasoning.delta",
        "reasoning_summary.delta",
        "message.end",
        "message.start",
    ]
    data: Any
    message_id: str | None = None


class CoreResponse:
    def set_metadata(self, metadata: Any):
        self.metadata = metadata

    def set_response_type(self, response_type: str):
        if isinstance(response_type, str):
            self.response_type = response_type
        else:
            raise TypeError(
                f"`response_type` requires strgiven `{type(response_type)}`"
            )

    def get_tool_intents(self):
        """Return provider-neutral tool intents decoded by the Model."""
        get_intents = getattr(self.data, "get_intents", None)
        if not callable(get_intents):
            return ()
        return get_intents()

    def render_tool_outcomes(self, outcomes):
        """Render runtime outcomes for this response's provider protocol."""
        render = getattr(self.data, "render_outcomes", None)
        if not callable(render):
            raise TypeError("Model response cannot render tool outcomes")
        return render(outcomes)


class BaseResponse(CoreResponse):
    def __init__(self):
        self.data = None
        self.reasoning = None
        self.reasoning_summary = None
        self.commentary = []
        self.history_items = []
        self.events: list[LMStreamEvent] = []
        self.metadata = None
        self.response_type = None

    @property
    def has_reasoning(self) -> bool:
        return self.reasoning is not None

    @property
    def has_reasoning_summary(self) -> bool:
        return self.reasoning_summary is not None

    def add(self, data: Any):
        self.data = data

    def consume(self) -> Any:
        return self.data

    def consume_reasoning(self) -> Optional[str]:
        return self.reasoning

    def consume_reasoning_summary(self) -> Optional[str]:
        """Return a provider-generated reasoning summary, when available."""
        return self.reasoning_summary


class _StreamConsumerState:
    """Track active content/event readers across one linked response chain."""

    def __init__(self):
        self.active_consumers = 0
        self.cleanup_started = False

    def acquire(self) -> None:
        with _STREAM_CONSUMER_OWNERSHIP_LOCK:
            self.active_consumers += 1

    def release(self, *, cleanup: bool) -> bool:
        with _STREAM_CONSUMER_OWNERSHIP_LOCK:
            if self.active_consumers <= 0:
                raise RuntimeError("Stream consumer ownership count underflow.")
            self.active_consumers -= 1
            if cleanup and self.active_consumers == 0 and not self.cleanup_started:
                self.cleanup_started = True
                return True
        return False


class BaseStreamResponse(CoreResponse):
    def __init__(self, mode: Literal["sync", "async"] = "sync"):
        if mode not in {"sync", "async"}:
            raise ValueError("`mode` must be `sync` or `async`")
        self.mode = mode
        if mode == "async":
            self.first_chunk_event = asyncio.Event()
            self._response_type_event = asyncio.Event()
            self.reasoning_summary_event = asyncio.Event()
        else:
            self.first_chunk_event = threading.Event()
            self._response_type_event = threading.Event()
            self.reasoning_summary_event = threading.Event()
        self._data_parts = [None]
        self.reasoning = None
        self.reasoning_summary = None
        self.commentary = []
        self.has_reasoning = False
        self.has_reasoning_summary = False

        # Content queue
        self._queue = None
        self._pending_chunks = deque()
        # History snapshots and data reads can compact the same fragment list.
        self._queue_lock = threading.RLock()
        self.chat_accumulator = ChatStreamAccumulator(lock=self._queue_lock)
        self._content_closed = False

        self._reasoning_channel = _JournalChannel("reasoning.delta")
        self._summary_channel = _JournalChannel("reasoning_summary.delta")

        # Provider-ordered event journal. The response owns this bounded-lifetime
        # replay so independent runtime and direct consumers preserve relative
        # order without competing for one queue.
        self._events = []
        self._event_subscribers = []
        self._event_queue_lock = threading.Lock()
        self._events_closed = False

        self.metadata = None
        self.response_type = None
        self.error = None
        self._source_error = None
        self._finalizers = []
        self._pending_finalizer_awaitables = []
        self._consumer_finalizers = []
        self._consumer_metadata_only = True
        self._finalized = False
        self._consumer_finalized = False
        self._final_status = None
        self._continuation: BaseStreamResponse | None = None
        self._continuation_same_message = False
        self._live_message_id: str | None = None
        self._pending_message_id: str | None = None
        self._streams_unclassified_text = False
        self._execution_event_offset = 0
        self._is_continuation_member = False
        self._finalizer_lock = threading.Lock()
        self._consumer_ownership = _StreamConsumerState()

    def _fail_stream(self, error: Exception) -> None:
        self.set_error(error)
        self._close_stream_queues()

    def _close_stream_queues(self) -> None:
        self.finish_reasoning()
        self.finish_reasoning_summary()
        self._finish_content()
        self._finish_events()

    def _finish_content(self) -> None:
        with self._queue_lock:
            if self._content_closed:
                return
            self._content_closed = True
            self._pending_chunks.append(None)
            if self._queue is not None:
                self._queue.wake()

    def _finish_events(self) -> None:
        with self._queue_lock, self._event_queue_lock:
            if self._events_closed:
                return
            self._events_closed = True
            self._wake_journal_readers()
            self._event_subscribers.clear()

    def _add_event(self, event: LMStreamEvent) -> None:
        with self._event_queue_lock:
            if self._events_closed:
                raise RuntimeError("Cannot add an event to a closed stream.")
            self._events.append(event)
            self._wake_journal_readers()

    def _wake_journal_readers(self) -> None:
        for reader in self._event_subscribers:
            reader.wake()

    def _finish_channel(self, channel: _JournalChannel) -> None:
        # Writers hold the content lock from history update through journal
        # publication. Readers only need the journal lock.
        with self._queue_lock, self._event_queue_lock:
            if not channel.closed:
                channel.closed = True
                channel.wake()

    def finish_reasoning(self) -> None:
        """Close the reasoning stream without finalizing the content stream."""
        self._finish_channel(self._reasoning_channel)

    def finish_reasoning_summary(self) -> None:
        """Close the reasoning-summary stream independently from content."""
        self._finish_channel(self._summary_channel)
        if not self.reasoning_summary_event.is_set():
            self.reasoning_summary_event.set()

    @property
    def data(self) -> Any:
        """Materialize accumulated deltas only when a caller reads the output."""
        with self._queue_lock:
            parts = self._data_parts
            if len(parts) == 1:
                return parts[0]
            separator = b"" if isinstance(parts[0], bytes) else ""
            output = separator.join(parts)
            parts.clear()
            parts.append(output)
            return output

    @data.setter
    def data(self, value: Any) -> None:
        with self._queue_lock:
            self.chat_accumulator.detach_output()
            self._data_parts = [value]

    def _signal_response_type(self) -> None:
        if not self._response_type_event.is_set():
            self._response_type_event.set()
            # Classification can precede the next journal entry by seconds.
            with self._event_queue_lock:
                self._wake_journal_readers()

    def set_response_type(self, response_type: str):
        super().set_response_type(response_type)
        self._signal_response_type()

    def set_error(self, error: BaseException):
        self.error = error
        self._source_error = error
        if not self.first_chunk_event.is_set():
            self.first_chunk_event.set()
        self._signal_response_type()

    def add_finalizer(self, finalizer) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        context = contextvars.copy_context()
        callback = finalizer

        async def await_result(result):
            return await result

        def finalizer(state):
            result = callback(state)
            if inspect.isawaitable(result):
                if loop is None:
                    if inspect.iscoroutine(result):
                        result.close()
                    raise RuntimeError(
                        "Async stream finalizers require an event loop at registration"
                    )
                return context.run(
                    asyncio.run_coroutine_threadsafe, await_result(result), loop
                )
            return result

        final_state = None
        with self._finalizer_lock:
            if self._finalized:
                final_state = self._build_final_state()
            else:
                self._finalizers.append(finalizer)
        if final_state is not None:
            result = finalizer(final_state)
            if inspect.isawaitable(result) or isinstance(result, Future):
                with self._finalizer_lock:
                    self._pending_finalizer_awaitables.append(result)

    def _add_consumer_finalizer(
        self, finalizer, *, metadata_only: bool = False
    ) -> None:
        """Run a callback after an owner has drained all stream queues."""
        final_state = None
        with self._finalizer_lock:
            if self._consumer_finalized:
                final_state = self._build_final_state(metadata_only=metadata_only)
            else:
                # A mixed batch shares one full snapshot in registration order.
                if not metadata_only:
                    self._consumer_metadata_only = False
                self._consumer_finalizers.append(finalizer)
        if final_state is not None:
            finalizer(final_state)

    def _run_consumer_finalizers(self) -> None:
        with self._finalizer_lock:
            if self._consumer_finalized:
                return
            self._consumer_finalized = True
            if not self._consumer_finalizers:
                return
            finalizers = list(self._consumer_finalizers)
            self._consumer_finalizers.clear()
            final_state = self._build_final_state(
                metadata_only=self._consumer_metadata_only
            )

        for finalizer in finalizers:
            finalizer(final_state)

    def _is_finalized(self) -> bool:
        with self._finalizer_lock:
            return self._finalized

    def _set_continuation(
        self, result: Any, *, output_prefix: str | None = None
    ) -> None:
        """Link a subsequent stream or terminal result to this response."""
        if isinstance(result, BaseStreamResponse):
            continuation = result
        else:
            continuation = BaseStreamResponse(mode="async")
            continuation._settled_output = result
            if isinstance(result, (str, bytes)):
                # A joined terminal result already includes earlier text.
                delta = (
                    result.removeprefix(output_prefix)
                    if output_prefix is not None and isinstance(result, str)
                    else result
                )
                continuation.add(delta)
            continuation.finish()

        with _STREAM_CONSUMER_OWNERSHIP_LOCK:
            with self._finalizer_lock:
                if self._continuation is not None:
                    raise RuntimeError("A stream continuation is already attached.")
                if continuation is self or continuation._is_continuation_member:
                    raise ValueError(
                        "A stream continuation cannot be reused or cyclic."
                    )

                nodes = []
                pending = [continuation]
                while pending:
                    node = pending.pop()
                    if node is self or node in nodes:
                        raise ValueError(
                            "A stream continuation cannot be reused or cyclic."
                        )
                    nodes.append(node)
                    with node._finalizer_lock:
                        child = node._continuation
                    if child is not None:
                        pending.append(child)

                if any(
                    node._consumer_ownership.active_consumers
                    or node._consumer_ownership.cleanup_started
                    for node in nodes
                ):
                    raise RuntimeError(
                        "Cannot attach a continuation with active or cleaned-up "
                        "consumers."
                    )
                parent_state = self._consumer_ownership
                for node in nodes:
                    node._consumer_ownership = parent_state
                self._continuation_same_message = output_prefix is not None
                self._continuation = continuation
                continuation._is_continuation_member = True

    def _acquire_content_event_consumer(self) -> _StreamConsumerState:
        with _STREAM_CONSUMER_OWNERSHIP_LOCK:
            ownership = self._consumer_ownership
            ownership.acquire()
            return ownership

    async def _finish_content_event_consumer(
        self,
        ownership: _StreamConsumerState,
        *,
        completed: bool,
        primary_error: BaseException | None,
        await_finalizers: bool = True,
    ) -> None:
        finalizer_error = None
        if await_finalizers:
            try:
                await self._await_pending_finalizers(primary_error)
            except BaseException as error:
                finalizer_error = error

        should_cleanup = ownership.release(
            cleanup=not completed and self._get_continuation() is not None
        )
        cleanup_error = None
        if should_cleanup:
            try:
                await self._cleanup_unconsumed_continuation(
                    primary_error or finalizer_error
                )
            except BaseException as error:
                cleanup_error = error

        if finalizer_error is not None:
            raise finalizer_error
        if cleanup_error is not None:
            raise cleanup_error

    def _get_continuation(self) -> BaseStreamResponse | None:
        with self._finalizer_lock:
            return self._continuation

    def _adopt_continuation_state(self, continuation: BaseStreamResponse) -> None:
        self._settled_output = getattr(
            continuation, "_settled_output", continuation.data
        )
        self._final_status = continuation._final_status
        self._silent_completion_reason = getattr(
            continuation, "_silent_completion_reason", None
        )
        self.error = continuation.error

    async def _cleanup_unconsumed_continuation(
        self, primary_error: BaseException | None
    ) -> None:
        continuation = self._get_continuation()
        if continuation is None:
            return
        cleanup_errors = []
        if not continuation._is_finalized():
            interrupted_error = (
                primary_error
                if isinstance(primary_error, asyncio.CancelledError)
                else None
            )
            try:
                continuation.finish(error=interrupted_error, status="interrupted")
            except (asyncio.CancelledError, Exception) as cleanup_error:
                cleanup_errors.append(cleanup_error)
        for cleanup in (
            lambda: continuation._await_pending_finalizers(primary_error),
            continuation._run_consumer_finalizers,
            lambda: continuation._cleanup_unconsumed_continuation(primary_error),
        ):
            try:
                result = cleanup()
                if inspect.isawaitable(result):
                    await result
            except (asyncio.CancelledError, Exception) as cleanup_error:
                cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            if primary_error is None:
                raise cleanup_errors[0]
            for cleanup_error in cleanup_errors:
                primary_error.add_note(f"Continuation cleanup failed: {cleanup_error}")

    @staticmethod
    async def _close_consumer(iterator, primary_error: BaseException | None) -> None:
        try:
            await iterator.aclose()
        except asyncio.CancelledError as cleanup_error:
            if primary_error is None:
                raise
            primary_error.add_note(
                f"Continuation consumer close was cancelled: {cleanup_error}"
            )
        except Exception as cleanup_error:
            if primary_error is None:
                raise
            primary_error.add_note(
                f"Continuation consumer close failed: {cleanup_error}"
            )

    @staticmethod
    def _combine_finalizer_error(
        primary_error: BaseException | None,
        finalizer_error: Exception,
    ) -> BaseException:
        """Keep both ordinary failures while preserving cancellation identity."""
        if primary_error is None or primary_error is finalizer_error:
            return finalizer_error
        if isinstance(primary_error, (asyncio.CancelledError, AbortRequestedError)):
            return primary_error
        if isinstance(primary_error, Exception):
            return ExceptionGroup(
                "Stream and finalizer both failed",
                [primary_error, finalizer_error],
            )

        return primary_error

    def _settled_content(self, status: str) -> tuple[str | None, Any]:
        response_type = self.response_type
        output = self.data
        if (
            status == "completed"
            and self.error is None
            and response_type is None
            and (output is None or isinstance(output, str))
        ):
            response_type = "text_generation"
            if output is None:
                output = ""
        return response_type, output

    def _run_finish_finalizers(
        self,
        status: Literal["completed", "failed", "interrupted"],
    ) -> None:
        try:
            self._run_finalizers(status=status)
        except Exception as finalizer_error:
            combined_error = self._combine_finalizer_error(self.error, finalizer_error)
            self.set_error(combined_error)
            self._final_status = (
                "interrupted"
                if status == "interrupted"
                and isinstance(
                    self.error, (asyncio.CancelledError, AbortRequestedError)
                )
                else "failed"
            )
            if combined_error is finalizer_error:
                raise
            raise combined_error from finalizer_error

    def finish(
        self,
        *,
        error: BaseException | None = None,
        status: Literal["completed", "failed", "interrupted"] | None = None,
    ) -> None:
        if self._is_finalized():
            return
        if error is not None:
            self.set_error(error)
        if status is None:
            status = "failed" if self.error is not None else "completed"
        settled_response_type, settled_output = self._settled_content(status)
        empty_text_completion = (
            self.response_type is None and settled_response_type == "text_generation"
        )
        # Empty successful streams are text responses too. Pass that settled
        # state to finalizers, but do not publish it on the response until they
        # succeed. Untyped binary and structured payloads remain contract errors.
        try:
            self._run_finish_finalizers(status)
            if empty_text_completion:
                self.response_type = settled_response_type
                self.data = settled_output
        finally:
            try:
                self._close_stream_queues()
            finally:
                if not self.first_chunk_event.is_set():
                    self.first_chunk_event.set()
                if not self._response_type_event.is_set():
                    self._response_type_event.set()

    def _build_final_state(
        self,
        *,
        status: Literal["completed", "failed", "interrupted"] | None = None,
        metadata_only: bool = False,
    ) -> StreamFinalState | _TerminalMetadata:
        if metadata_only and self.response_type is not None:
            return _TerminalMetadata(self.response_type, self.metadata)
        resolved_status = status
        if resolved_status is None:
            resolved_status = self._final_status
        if resolved_status is None:
            resolved_status = "failed" if self.error is not None else "completed"
        final_response_type, final_output = self._settled_content(resolved_status)
        if metadata_only:
            return _TerminalMetadata(final_response_type, self.metadata)
        return StreamFinalState(
            status=resolved_status,
            response_type=final_response_type,
            output=final_output,
            reasoning=self.reasoning,
            reasoning_summary=self.reasoning_summary,
            metadata=self.metadata,
            error=self.error,
            items=self.chat_accumulator.snapshot(
                fallback_output=final_output,
                fallback_reasoning=self.reasoning,
            ),
        )

    def _run_finalizers(
        self,
        *,
        status: Literal["completed", "failed", "interrupted"],
    ) -> None:
        with self._finalizer_lock:
            if self._finalized:
                return
            self._finalized = True
            self._final_status = status
            if not self._finalizers:
                return
            finalizers = list(self._finalizers)
            self._finalizers.clear()
            final_state = self._build_final_state(status=status)

        for finalizer in finalizers:
            result = finalizer(final_state)
            if inspect.isawaitable(result) or isinstance(result, Future):
                with self._finalizer_lock:
                    self._pending_finalizer_awaitables.append(result)

    async def _await_pending_finalizers(
        self, primary_error: BaseException | None = None
    ) -> None:
        """Finish async callbacks emitted by a synchronous stream producer."""
        with self._finalizer_lock:
            pending = list(self._pending_finalizer_awaitables)
        if not pending:
            return

        waiter = asyncio.gather(
            *[
                asyncio.wrap_future(item) if isinstance(item, Future) else item
                for item in pending
            ]
        )
        task = asyncio.current_task()
        cancellation_count = task.cancelling() if task is not None else 0
        try:
            # Unlike shield(), wait() does not add a second exception logger
            # after consumer cancellation (Python 3.14). The gather keeps running,
            # and our observer below handles its eventual failure.
            await asyncio.wait((waiter,))
            waiter.result()
        except asyncio.CancelledError as cancellation_error:
            if task is not None and task.cancelling() > cancellation_count:
                # The wait leaves finalizers running after this consumer exits.
                # Retrieve a later failure so the owned gather does not report an
                # unhandled exception when there is no waiter left to observe it.
                waiter.add_done_callback(self._observe_finalizer_group)
                if primary_error is not None:
                    raise cancellation_error from primary_error
            elif primary_error is not None and primary_error is not cancellation_error:
                raise primary_error from cancellation_error
            raise
        except Exception as finalizer_error:
            if primary_error is None:
                raise
            combined_error = self._combine_finalizer_error(
                primary_error, finalizer_error
            )
            if combined_error is finalizer_error:
                raise
            raise combined_error from finalizer_error

    @staticmethod
    def _observe_finalizer_group(waiter: asyncio.Future) -> None:
        """Retrieve a finalizer failure after its consumer has been cancelled."""
        if waiter.cancelled():
            return
        error = waiter.exception()
        if error is not None:
            logger.error(
                "Stream finalizer failed after consumer cancellation",
                exc_info=(type(error), error, error.__traceback__),
            )

    def add(
        self, data: Any, *, accumulate_history: bool = True, _record_event: bool = True
    ):
        """Add data to the content stream queue in a thread-safe way."""
        with self._queue_lock:
            if self._content_closed:
                raise RuntimeError("Cannot add content chunk to a closed stream.")
            if not self.first_chunk_event.is_set():
                self.first_chunk_event.set()

            try:
                self.chat_accumulator.append_output(
                    self._data_parts, data, history=accumulate_history
                )
            except Exception as e:
                self._fail_stream(e)
                raise

            # Keep the content lock through publication so producers cannot
            # reorder the journal relative to the direct reader and history.
            self._pending_chunks.append(data)
            if _record_event:
                self._add_event(LMStreamEvent("output.delta", data))
            if self._queue is not None:
                self._queue.wake()

    def _add_unclassified_text(self, delta: str) -> None:
        if self._pending_message_id is None:
            self._pending_message_id = new_item_id()
        self._add_event(LMStreamEvent("output.pending", delta))
        self.first_chunk_event.set()

    def _publish_classified_text(self, chunks: list[str], content: str) -> None:
        if not chunks:
            return
        with self._queue_lock:
            if self._content_closed:
                raise RuntimeError("Cannot add content chunk to a closed stream.")
            if self._data_parts[0] is None:
                # Reuse the history string but preserve original chunk boundaries
                # for direct readers. Pending events already cover the journal.
                self._data_parts[0] = content
                self.first_chunk_event.set()
                self._pending_chunks.extend(chunks)
                if self._queue is not None:
                    self._queue.wake()
                return

        # A previous output needs the usual accumulation and type checks.
        for chunk in chunks:
            self.add(chunk, accumulate_history=False, _record_event=False)

    def _classify_streamed_text(self, chunks: list[str], *, commentary: bool) -> None:
        content = "".join(chunks)
        message_id = self._pending_message_id
        if commentary:
            self.chat_accumulator.add_tool_commentary(content, item_id=message_id)
            self.add_commentary(content, _record_event=False)
        else:
            if self.response_type is None:
                self.set_response_type("text_generation")
            self._publish_classified_text(chunks, content)
            self.chat_accumulator.add_item(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": content,
                    "item_id": message_id,
                }
            )
        self._add_event(
            LMStreamEvent(
                "output.classified",
                {
                    "content": content,
                    "phase": "commentary" if commentary else "final",
                    "message_id": message_id,
                },
            )
        )

    def add_reasoning(
        self,
        data: Any,
        *,
        history_kind: str = "text",
        item_id: str | None = None,
    ):
        """Add data to the reasoning stream queue in a thread-safe way."""
        with self._queue_lock:
            if self._reasoning_channel.closed:
                raise RuntimeError("Cannot add reasoning chunk to a closed stream.")
            if data is not None:
                if history_kind == "summary":
                    self.chat_accumulator.add_reasoning(
                        summary=str(data), item_id=item_id
                    )
                else:
                    self.chat_accumulator.add_reasoning(str(data), item_id=item_id)
            if data is not None and not self.has_reasoning:
                self.has_reasoning = True
            if not self.first_chunk_event.is_set():
                self.first_chunk_event.set()
            self._publish_channel(self._reasoning_channel, data, "reasoning")

    def add_commentary(self, data: str, *, _record_event: bool = True) -> None:
        """Publish a user-visible intermediate assistant message."""
        if not data:
            return
        with self._queue_lock:
            if self._events_closed:
                raise RuntimeError("Cannot add an event to a closed stream.")
            self.commentary.append(data)
            if not self.first_chunk_event.is_set():
                self.first_chunk_event.set()
            if _record_event:
                self._add_event(LMStreamEvent(type="commentary.delta", data=data))

    def _message_end_payload(
        self,
        output: Any,
        *,
        include_continuations: bool = False,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        stream = self
        message_id = self._live_message_id or message_id
        if include_continuations:
            while continuation := stream._get_continuation():
                if not stream._continuation_same_message:
                    message_id = continuation._live_message_id
                stream = continuation
        data = {"content": output}
        if message_id is not None:
            data["message_id"] = message_id
            data["phase"] = "final"
        return data

    def add_reasoning_summary(self, data: Any, *, item_id: str | None = None):
        """Add a summary delta without presenting it as chain-of-thought."""
        with self._queue_lock:
            if self._summary_channel.closed:
                raise RuntimeError(
                    "Cannot add reasoning-summary chunk to a closed stream."
                )
            if data is not None:
                self.chat_accumulator.add_reasoning(summary=str(data), item_id=item_id)
                self.has_reasoning_summary = True
                if not self.reasoning_summary_event.is_set():
                    self.reasoning_summary_event.set()
            if not self.first_chunk_event.is_set():
                self.first_chunk_event.set()
            self._publish_channel(self._summary_channel, data, "reasoning-summary")

    def _publish_channel(self, channel: _JournalChannel, data: Any, label: str) -> None:
        with self._event_queue_lock:
            if channel.closed or self._events_closed:
                raise RuntimeError(f"Cannot add {label} chunk to a closed stream.")
            if data is None:
                channel.stop()
            else:
                if channel.offset == channel.end and not channel.stops:
                    channel.offset = len(self._events)
                self._events.append(LMStreamEvent(channel.kind, data))
                channel.end = len(self._events)
                self._wake_journal_readers()
            channel.wake()

    async def _next_channel_chunk(
        self, channel: _JournalChannel, reader: _ChannelReader
    ):
        # Only consumers on the bound loop access pending. Producers append
        # to the journal and wake the reader under the same lock.
        while not reader.pending:
            with self._event_queue_lock:
                if channel.stops and channel.offset == channel.stops[0]:
                    channel.stops.popleft()
                    return None
                if channel.offset == channel.end:
                    if channel.closed:
                        return None
                    reader.prepare_wait()
                else:
                    end = channel.stops[0] if channel.stops else channel.end
                    if channel.offset + 1 == end:
                        # The end always follows a delta for this channel.
                        channel.offset = end
                        return self._events[end - 1].data
                    limit = min(end, channel.offset + _JOURNAL_BATCH_SIZE)
                    events = self._events[channel.offset : limit]
                    channel.offset = limit
                    for event in events:
                        if event.type == channel.kind:
                            reader.pending.append(event.data)
                    if reader.pending:
                        break
            if reader.waiting:
                await reader.ready.wait()
            else:
                await asyncio.sleep(0)
        return reader.pending.popleft()

    @staticmethod
    def _bind_channel(
        owner, attr: str, lock, pending: deque | None, method: str
    ) -> _ChannelReader:
        loop = asyncio.get_running_loop()
        reader = getattr(owner, attr)
        if reader is None:
            with lock:
                reader = getattr(owner, attr)
                if reader is None:
                    reader = _ChannelReader(
                        loop,
                        asyncio.Event(),
                        pending=deque() if pending is None else pending,
                        lock=lock,
                    )
                    setattr(owner, attr, reader)
        if reader.loop is not loop:
            raise RuntimeError(
                f"BaseStreamResponse.{method}() must run on the same event loop."
            )
        return reader

    async def next_chunk(self) -> Optional[Union[bytes, str]]:
        """Return the next content chunk, or None when the stream is complete."""
        queue = self._bind_channel(
            self, "_queue", self._queue_lock, self._pending_chunks, "consume"
        )
        chunk = await queue.get()
        if chunk is None:
            if self._source_error is not None:
                raise self._source_error
            return None
        return chunk

    async def consume(self) -> AsyncGenerator[Union[bytes, str], None]:
        """Async generator that yields content chunks until None is received."""
        ownership = self._acquire_content_event_consumer()
        primary_error = None
        completed = False
        try:
            while True:
                chunk = await self.next_chunk()
                if chunk is None:
                    break
                yield chunk
            await self._await_pending_finalizers()
            continuation = self._get_continuation()
            if continuation is not None or self._is_continuation_member:
                self._run_consumer_finalizers()
            if continuation is not None:
                child_stream = continuation.consume()
                child_error = None
                try:
                    async for chunk in child_stream:
                        yield chunk
                except BaseException as error:
                    child_error = error
                    self._adopt_continuation_state(continuation)
                    raise
                finally:
                    await self._close_consumer(child_stream, child_error)
                self._adopt_continuation_state(continuation)
            completed = True
        except BaseException as error:
            # GeneratorExit is normal async-generator cleanup. Let a pending
            # finalizer failure escape instead of being suppressed by aclose().
            primary_error = None if isinstance(error, GeneratorExit) else error
            raise
        finally:
            await self._finish_content_event_consumer(
                ownership, completed=completed, primary_error=primary_error
            )

    async def consume_reasoning(self) -> AsyncGenerator[str, None]:
        """Async generator that yields reasoning chunks until None is received."""
        channel = self._reasoning_channel
        reader = self._bind_channel(
            channel, "reader", self._event_queue_lock, None, "consume_reasoning"
        )
        while True:
            chunk = await self._next_channel_chunk(channel, reader)
            if chunk is None:
                if self._source_error is not None:
                    raise self._source_error
                break
            yield chunk
        await self._await_pending_finalizers()
        continuation = self._get_continuation()
        if continuation is not None:
            child_stream = continuation.consume_reasoning()
            child_error = None
            try:
                async for chunk in child_stream:
                    yield chunk
            except BaseException as error:
                child_error = error
                self._adopt_continuation_state(continuation)
                raise
            finally:
                await self._close_consumer(child_stream, child_error)
            self._adopt_continuation_state(continuation)

    async def consume_reasoning_summary(self) -> AsyncGenerator[str, None]:
        """Yield reasoning-summary chunks without conflating them with CoT."""
        channel = self._summary_channel
        reader = self._bind_channel(
            channel, "reader", self._event_queue_lock, None, "consume_reasoning_summary"
        )
        while True:
            chunk = await self._next_channel_chunk(channel, reader)
            if chunk is None:
                if self._source_error is not None:
                    raise self._source_error
                break
            yield chunk
        await self._await_pending_finalizers()
        continuation = self._get_continuation()
        if continuation is not None:
            child_stream = continuation.consume_reasoning_summary()
            child_error = None
            try:
                async for chunk in child_stream:
                    yield chunk
            except BaseException as error:
                child_error = error
                self._adopt_continuation_state(continuation)
                raise
            finally:
                await self._close_consumer(child_stream, child_error)
            self._adopt_continuation_state(continuation)

    async def _iter_event_journal(self, offset: int = 0, *, until_typed: bool = False):
        subscriber = None
        with self._event_queue_lock:
            if not self._events_closed:
                subscriber = _StreamReader(asyncio.get_running_loop(), asyncio.Event())
                self._event_subscribers.append(subscriber)
        try:
            while True:
                with self._event_queue_lock:
                    events = self._events[offset : offset + _JOURNAL_BATCH_SIZE]
                    if not events:
                        if (
                            subscriber is None
                            or self._events_closed
                            or (until_typed and self._response_type_event.is_set())
                        ):
                            return
                        subscriber.prepare_wait()
                if not events:
                    await subscriber.ready.wait()
                    continue
                for event in events:
                    yield event
                offset += len(events)
                # A hot journal can otherwise monopolize the loop and overflow
                # attached watchers before they get a chance to send any data.
                if len(events) == _JOURNAL_BATCH_SIZE:
                    await asyncio.sleep(0)
        finally:
            if subscriber is not None:
                with self._event_queue_lock:
                    if subscriber in self._event_subscribers:
                        self._event_subscribers.remove(subscriber)

    async def _consume_own_events(self, offset: int):
        primary_error = None
        try:
            async with aclosing(self._iter_event_journal(offset)) as journal:
                async for event in journal:
                    yield event
            if self._source_error is not None:
                raise self._source_error
        except BaseException as error:
            primary_error = None if isinstance(error, GeneratorExit) else error
            raise
        finally:
            await self._await_pending_finalizers(primary_error)
            if primary_error is None and (
                self._get_continuation() is not None or self._is_continuation_member
            ):
                self._run_consumer_finalizers()

    @staticmethod
    def _project_journal_event(event, pending, *, classify_live):
        if event.type == "output.pending":
            pending.append(event.data)
        elif event.type == "output.classified" and not classify_live:
            if event.data["phase"] == "commentary":
                yield LMStreamEvent("commentary.delta", event.data["content"])
            else:
                for chunk in pending:
                    yield LMStreamEvent("output.delta", chunk)
        else:
            yield event

    @staticmethod
    def _with_message_id(event, message_id):
        if event.type == "output.delta" and message_id is not None:
            return LMStreamEvent(event.type, event.data, message_id)
        return event

    def _joined_message_id(self, inherited):
        if self._continuation_same_message:
            return self._live_message_id or inherited
        return None

    def _continuation_boundaries(self, continuation, message_id):
        if self._continuation_same_message:
            return
        yield LMStreamEvent(
            type="message.end",
            data=self._message_end_payload(
                getattr(self, "_settled_output", self.data), message_id=message_id
            ),
        )
        if continuation._live_message_id is None:
            yield LMStreamEvent(type="message.start", data={"buffered": False})

    async def consume_events(
        self, *, _execution: bool = False, _message_id: str | None = None
    ) -> AsyncGenerator[LMStreamEvent, None]:
        """Yield language-model events in their original provider order."""
        ownership = self._acquire_content_event_consumer()
        continuation = None
        primary_error = None
        completed = False
        own_events = self._consume_own_events(
            self._execution_event_offset if _execution else 0
        )
        pending = []
        try:
            async for event in own_events:
                for projected in self._project_journal_event(
                    event, pending, classify_live=_execution and self._live_message_id
                ):
                    yield self._with_message_id(projected, _message_id)
            continuation = self._get_continuation()
            if continuation is not None:
                for boundary in self._continuation_boundaries(
                    continuation, _message_id
                ):
                    yield boundary
                child_events = continuation.consume_events(
                    _execution=_execution,
                    _message_id=self._joined_message_id(_message_id),
                )
                child_error = None
                try:
                    async for event in child_events:
                        yield event
                except BaseException as error:
                    child_error = error
                    self._adopt_continuation_state(continuation)
                    raise
                finally:
                    await self._close_consumer(child_events, child_error)
                self._adopt_continuation_state(continuation)
            completed = True
        except BaseException as error:
            primary_error = None if isinstance(error, GeneratorExit) else error
            raise
        finally:
            close_error = None
            try:
                await self._close_consumer(own_events, primary_error)
            except BaseException as error:
                close_error = error
            await self._finish_content_event_consumer(
                ownership,
                completed=completed,
                primary_error=primary_error or close_error,
                await_finalizers=False,
            )
            if close_error is not None:
                raise close_error
