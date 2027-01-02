from collections import OrderedDict
from typing import Any, Dict, List, Literal, Optional, Union

from msgflux._private.stream_text import StreamText, append_text
from msgflux.models.codecs.tool_transport import render_native_output, transport_adapter
from msgflux.tools.runtime import ToolIntent, ToolOutcome
from msgflux.utils.chat import ChatBlock
from msgflux.utils.msgspec import msgspec_dumps, msgspec_loads


class ToolCallAggregator:
    """Accumulate provider tool-call deltas and encode their continuation.

    The accumulator is created by the Model, so it owns the API-specific
    continuation format. Runtime consumers deal only with ToolIntent and
    ToolOutcome.
    """

    def __init__(
        self,
        reasoning: Optional[str] = None,
        *,
        api_mode: Literal["chat_completions", "responses"] = "chat_completions",
    ):
        if api_mode not in {"chat_completions", "responses"}:
            raise ValueError(f"Unsupported tool-call API mode: `{api_mode}`")
        self.reasoning = reasoning
        self.api_mode = api_mode
        self._tool_calls = OrderedDict()
        self._exposed = False
        self.native_calls = {}

    @property
    def tool_calls(self):
        """Publish strings once, then keep any retained call dictionaries live."""
        if not self._exposed:
            for call in self._tool_calls.values():
                arguments = call["arguments"]
                if isinstance(arguments, StreamText):
                    call["arguments"] = arguments.value()
            self._exposed = True
        return self._tool_calls

    @tool_calls.setter
    def tool_calls(self, calls):
        self._tool_calls = calls
        self._exposed = True

    def _process_stream_delta(
        self,
        history,
        index,
        call_id,
        name,
        arguments,
        *,
        provider=None,
        api_mode=None,
        provider_state=None,
    ):
        """Let the locked history own the only copy until publication."""
        value = history._append_tool_call(
            index, call_id, name, arguments, provider, api_mode, provider_state
        )
        if self._exposed:
            self.process(index, call_id, name, arguments)
        else:
            self._record(index, call_id, name, value)

    def _record(self, index, call_id, name, arguments):
        call = self._tool_calls.get(index)
        if call is None:
            self._tool_calls[index] = {
                "id": call_id or None,
                "name": name,
                "arguments": arguments,
            }
        else:
            if not call["id"] and call_id:
                call["id"] = call_id
            if not call["name"] and name:
                call["name"] = name
            call["arguments"] = arguments

    def process_native(self, index: int, item: dict, adapter, name: str):
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Native tool call requires a call_id")
        if call_id in self.native_calls:
            return
        arguments, metadata = adapter.decode(item, name)
        transport_adapter(metadata)
        self.process(index, call_id, name, msgspec_dumps(arguments))
        self.native_calls[call_id] = metadata
        item.setdefault("metadata", {})["tool_transport"] = metadata.copy()

    def process(self, call_index: int, tool_id: str, name: str, arguments: str):
        """Add tool call.

        In stream mode, the tool call arguments are generated each new chunk.

        Args:
            call_index: Call index in tool call sequence
            arguments: Tool call argument
            tool_id: Call id
            name: Tool name
        """
        current = self._tool_calls.get(call_index)
        if current is not None:
            previous = current["arguments"]
            arguments = (
                previous + arguments
                if self._exposed
                else append_text(previous, arguments)
            )
        self._record(call_index, tool_id, name, arguments)

    def finalize(
        self,
        call_index: int,
        tool_id: Optional[str],
        name: Optional[str],
        arguments: str,
    ) -> None:
        """Replace delta-built arguments with an authoritative final snapshot.

        Responses streams send the complete function-call item in
        ``response.output_item.done``. Replacing instead of appending keeps the
        final intent aligned with the provider snapshot without inventing or
        repairing JSON.
        """
        self._record(call_index, tool_id, name, arguments)

    def get_calls(self) -> List[tuple[str, str, Any]]:
        """Returns the function name and arguments in a dict format."""
        tool_callings = []
        for call in self.tool_calls.values():
            arguments = call["arguments"].strip()
            if arguments:
                arguments = msgspec_loads(arguments)
            tool_callings.append((call["id"], call["name"], arguments))
        return tool_callings

    def get_intents(self) -> tuple[ToolIntent, ...]:
        """Decode accumulated provider calls into canonical runtime intents."""
        return tuple(
            ToolIntent(id=call_id, name=name, arguments=arguments or {})
            for call_id, name, arguments in self.get_calls()
        )

    @staticmethod
    def _outcome_output(outcome: ToolOutcome) -> Any:
        if outcome.error is not None:
            if outcome.status == "interrupted":
                return {
                    "status": "interrupted",
                    "reason": "user_requested_stop",
                    "message": outcome.error.message,
                }
            return outcome.error.message
        return outcome.result

    def render_outcomes(
        self,
        outcomes: List[ToolOutcome] | tuple[ToolOutcome, ...],
    ) -> List[Dict[str, Any]]:
        """Encode canonical outcomes for the API that produced these calls."""
        by_id = {outcome.intent_id: outcome for outcome in outcomes}
        missing = [
            call["id"] for call in self.tool_calls.values() if call["id"] not in by_id
        ]
        if missing:
            formatted = ", ".join(f"`{call_id}`" for call_id in missing)
            raise ValueError(f"Missing tool outcomes for call ids: {formatted}")

        if self.api_mode == "responses":
            rendered = []
            for call in self.tool_calls.values():
                outcome = by_id[call["id"]]
                native = self.native_calls.get(call["id"])
                if native is not None:
                    rendered.append(
                        render_native_output(
                            call["id"],
                            outcome.result,
                            native,
                            error=outcome.error.message if outcome.error else None,
                        )
                    )
                    continue
                output = self._outcome_output(outcome)
                if not isinstance(output, str):
                    output = msgspec_dumps(output)
                item = {
                    "type": "function_call_output",
                    "call_id": call["id"],
                    "output": output,
                    **self._output_metadata(self._outcome_output(outcome)),
                }
                rendered.append(item)
            return rendered

        self.insert_results(
            {outcome.intent_id: self._outcome_output(outcome) for outcome in outcomes}
        )
        return self.get_messages()

    def insert_results(self, tool_results: Dict[str, Union[str, None]]):
        """Inserts the results of the called functions into the tool_calls dict.

        Args:
            tool_results:
                Dictionary where the key is the tool id and the value is the result.
        """
        for tool_id, result in tool_results.items():
            for call in self.tool_calls.values():
                if call["id"] == tool_id:
                    call["result"] = result
                    call["result_metadata"] = self._output_metadata(result)

    @staticmethod
    def _output_metadata(result):
        # Delay the storage module import until execution, avoiding model/runtime
        # initialization cycles. Never read storage or parse model-facing text.
        from msgflux.runtime.tool_results import (  # noqa: PLC0415
            get_tool_result_reference,
        )

        reference = get_tool_result_reference(result)
        return (
            {"metadata": {"tool_result_reference": reference.to_dict()}}
            if reference is not None
            else {}
        )

    def get_messages(self) -> List[Dict[str, Any]]:
        """Generates a list of messages to send to the model:
        1. The first message contains all the function call requests
           (with reasoning in <think> tags if present).
        2. Subsequent messages insert the results of the functions, one at a time.
        """
        # First message: function calls (reasoning embedded in content with <think>)
        tool_calls = [
            ChatBlock.tool_call(call["id"], call["name"], call["arguments"])
            for call in self.tool_calls.values()
        ]
        messages = [ChatBlock.assist_tool_calls(tool_calls, reasoning=self.reasoning)]

        # Adding the results of function calls as separate messages
        for call in self.tool_calls.values():
            if "result" in call:
                if not isinstance(call["result"], str):  # convert to str
                    call["result"] = msgspec_dumps(call["result"])
                item = ChatBlock.tool(call["id"], call["result"])
                item.update(call.get("result_metadata", {}))
                messages.append(item)

        return messages
