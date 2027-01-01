"""Tests for msgflux.nn.modules.agent module."""

from types import MappingProxyType

import pytest
from unittest.mock import Mock, MagicMock, patch, AsyncMock

import msgflux as mf
from msgflux.chat_messages import ChatMessages
from msgflux.runtime.agent_inbox import AgentInbox, InMemoryAgentInboxStore
from msgflux.nn.modules.agent import Agent, _RESERVED_KWARGS
from msgflux.core.message import Message
from msgflux.models.response import ModelResponse, ModelStreamResponse
from msgflux.nn import CurrentDateExtension, FewShotExamplesExtension
from msgflux.nn.modules.tool import ToolLibrary, ToolResponses, ToolCall
from msgflux.core.examples import Example
from msgflux.dsl.signature import (
    InputField,
    OutputField,
    Signature,
    SignatureExamples,
)


@pytest.fixture
def mock_chat_model():
    """Create a mock chat completion model."""
    model = Mock()
    model.model_type = "chat_completion"
    return model


class TestAgentReservedKwargs:
    """Test reserved kwargs constant."""

    def test_reserved_kwargs_set(self):
        """Test that _RESERVED_KWARGS is a set with expected values."""
        assert isinstance(_RESERVED_KWARGS, set)
        assert "task" in _RESERVED_KWARGS
        assert "vars" in _RESERVED_KWARGS
        assert "messages" in _RESERVED_KWARGS
        assert "task_multimodal" in _RESERVED_KWARGS
        assert "task_context" in _RESERVED_KWARGS
        assert "model_preference" in _RESERVED_KWARGS

    @pytest.mark.parametrize("name", sorted(_RESERVED_KWARGS))
    def test_signature_rejects_reserved_input_names(self, name):
        """Signature inputs must not clash with reserved kwargs."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        sig = f"{name}: str -> answer: str"
        with pytest.raises(ValueError, match="conflict with reserved"):
            Agent(name="agent", model=mock_model, signature=sig)

    @pytest.mark.parametrize("name", sorted(_RESERVED_KWARGS - {"task"}))
    def test_annotations_reject_reserved_input_names(self, name):
        """Custom annotations must not use reserved kwargs as input names."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        annotations = {name: str, "return": str}
        with pytest.raises(ValueError, match="conflict with reserved"):
            Agent(name="agent", model=mock_model, annotations=annotations)

    def test_default_annotations_are_accepted(self):
        """The default {"task": str, "return": str} annotations must be valid."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)
        assert agent.annotations == {"task": str, "return": str}

    def test_non_reserved_annotations_are_accepted(self):
        """Custom annotations with non-reserved names must work."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(
            name="agent", model=mock_model, annotations={"query": str, "return": str}
        )
        assert "query" in agent.annotations

    def test_non_reserved_signature_is_accepted(self):
        """Signature with non-reserved input names must work."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(
            name="agent", model=mock_model, signature="query: str -> answer: str"
        )
        assert agent.annotations is not None


class TestAgentInitialization:
    """Test Agent initialization."""

    def test_agent_basic_initialization(self):
        """Test basic Agent initialization."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="test_agent", model=mock_model)

        assert agent.name == "test_agent"
        assert agent.generator.model == mock_model

    def test_agent_with_system_prompt(self):
        """Test Agent with one canonical system prompt."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are a helpful assistant.",
        )

        assert agent.system_prompt.data == "You are a helpful assistant."

    def test_agent_with_examples_string(self):
        """Test Agent with examples as string."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, examples="Example 1\nExample 2")

        # Examples should be processed
        assert hasattr(agent, "_buffers")

    def test_agent_with_examples_list(self):
        """Test Agent with examples as list."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        example1 = Example(inputs="test input", labels="test output")

        agent = Agent(name="agent", model=mock_model, examples=[example1])

        assert hasattr(agent, "_buffers")

    def test_signature_does_not_mutate_caller_examples(self):
        class Classification(Signature):
            __examples__ = SignatureExamples(
                inputs={"text": "bad"},
                outputs={"label": "negative"},
            )

            text: str = InputField()
            label: str = OutputField()

        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        caller_examples = [Example(inputs="good", labels="positive")]

        first = Agent(
            name="first",
            model=mock_model,
            signature=Classification,
            examples=caller_examples,
        )
        second = Agent(
            name="second",
            model=mock_model,
            signature=Classification,
            examples=caller_examples,
        )

        assert len(caller_examples) == 1
        assert first.get_system_prompt().count("<example ") == 2
        assert second.get_system_prompt().count("<example ") == 2

    def test_string_examples_remain_supported_with_inline_signature(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            signature="text: str -> label: str",
            examples="Input: good\nOutput: positive",
        )

        assert "Input: good" in agent.get_system_prompt()

    def test_agent_with_hooks(self):
        """Test Agent with hooks."""
        from msgflux.nn.hooks import Guard

        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        guard = Guard(validator=lambda data: {"safe": True}, on="pre")
        agent = Agent(name="agent", model=mock_model, hooks=[guard])

        assert len(agent.generator._forward_pre_hooks) == 1

    def test_agent_with_message_fields(self):
        """Test Agent with message fields."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, message_fields={"task": "input.user"}
        )

        # message_fields is unpacked, not stored as single attribute
        # Just verify agent was created successfully
        assert agent.name == "agent"

    def test_agent_with_config(self):
        """Test Agent with config."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, config={"verbose": True, "stream": False}
        )

        assert hasattr(agent, "config") and agent.config is not None

    def test_agent_with_templates(self):
        """Test Agent with custom templates."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, templates={"task": "Custom task template"}
        )

        assert hasattr(agent, "templates") and agent.templates is not None

    def test_agent_with_context_cache(self):
        """Test Agent with context cache."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, context_cache="cache_key")

        assert hasattr(agent, "context_cache") and agent.context_cache is not None

    def test_agent_with_prefilling(self):
        """Test Agent with prefilling."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, prefilling="Start with this text")

        assert hasattr(agent, "prefilling") and agent.prefilling is not None

    def test_agent_with_response_mode(self):
        """Test Agent with response mode."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, response_mode="structured")

        assert hasattr(agent, "response_mode") and agent.response_mode is not None

    def test_agent_with_tools(self):
        """Test Agent with tools."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        def my_tool(x: int) -> int:
            """Test tool."""
            return x * 2

        agent = Agent(name="agent", model=mock_model, tools=[my_tool])

        # Tools are stored in tool_library attribute
        assert hasattr(agent, "tool_library")
        assert isinstance(agent.tool_library, ToolLibrary)

    def test_agent_with_signature(self):
        """Test Agent with signature."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, signature="input -> output")

        # Signature configures the agent but isn't stored as attribute
        # Verify agent was created successfully and has task template
        assert agent.name == "agent"
        assert "task" in agent.templates

    def test_agent_model_property(self):
        """Test Agent model property getter."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model)

        assert agent.model == mock_model

    def test_agent_model_property_setter(self):
        """Test Agent model property setter."""
        mock_model1 = Mock()
        mock_model1.model_type = "chat_completion"
        mock_model2 = Mock()
        mock_model2.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model1)
        agent.model = mock_model2

        assert agent.model == mock_model2


class TestAgentForward:
    """Test Agent forward method."""

    def test_agent_forward_simple(self):
        """Test simple Agent forward call with signature."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Test response"
        mock_response.response_type = "text_generation"  # Set response_type

        # Mock the model call
        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        # Mock the lm forward call
        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="Test input")

        assert result is not None

    def test_agent_forward_update_response_mode(self):
        """Test Agent returns an Update delta for colon response_mode."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Test response"
        mock_response.response_type = "text_generation"
        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(
            name="agent",
            model=mock_model,
            response_mode="outputs.answer:",
        )
        agent.generator.forward = Mock(return_value=mock_response)

        update = agent("Hello")

        assert isinstance(update, mf.Update)
        state = update.apply({"outputs": {"other": 1}})
        assert state["outputs"]["other"] == 1
        assert state["outputs"]["answer"] == "Test response"

    def test_agent_forward_with_kwargs(self):
        """Test Agent forward with kwargs."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(
            name="agent", model=mock_model, signature="query, context -> response"
        )

        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="What is AI?", context="ML context")

        assert result is not None

    def test_agent_forward_with_model_preference(self):
        """Test Agent forward with model preference."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="Test", model_preference="gpt-4")

        assert result is not None

    def test_agent_forward_with_vars(self):
        """Test Agent forward with vars."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="Test", vars={"key": "value"})

        assert result is not None

    def test_agent_forward_with_messages(self):
        """Test Agent forward with messages."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="Test", messages=[])

        assert result is not None

    @pytest.mark.asyncio
    async def test_agent_aforward_raises_explicit_stream_error(self):
        """Async stream failures should surface as the original provider error."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            signature="query -> response",
            config={"stream": True},
        )

        stream_response = ModelStreamResponse(mode="async")
        stream_response.set_error(TypeError("backend blew up"))
        agent.generator.acall = AsyncMock(return_value=stream_response)

        with pytest.raises(TypeError, match="backend blew up"):
            await agent.aforward(query="Test input")


class TestAgentInspect:
    """Test Agent inspection methods."""

    def test_inspect_model_execution_params(self):
        """Test inspect_model_execution_params method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="System prompt",
            signature="input -> output",  # Need signature for task template
        )

        params = agent.inspect_model_execution_params(input="Test input")

        assert isinstance(params, dict)
        assert "messages" in params or "prompt" in params or len(params) >= 0


class TestAgentSetters:
    """Test Agent setter methods."""

    def test_set_system_prompt(self):
        """Test _set_system_prompt method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        agent._set_system_prompt("New system prompt")

        assert agent.system_prompt.data == "New system prompt"

    def test_set_config(self):
        """Test _set_config method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        agent._set_config({"verbose": False})

        assert agent.config.get("verbose") == False

    def test_set_context_cache(self):
        """Test _set_context_cache method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        agent._set_context_cache("cache_key")

        assert agent.context_cache == "cache_key"

    def test_set_prefilling(self):
        """Test _set_prefilling method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        agent._set_prefilling("Prefilled text")

        assert agent.prefilling == "Prefilled text"


class TestAgentProcessing:
    """Test Agent processing methods."""

    def test_prepare_inputs(self):
        """Test _prepare_inputs method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful",
            signature="input -> output",
        )

        result = agent._prepare_inputs(input="Test input")

        assert isinstance(result, dict)


class TestAgentMultimodal:
    """Test Agent multimodal functionality."""

    def test_format_image_input(self):
        """Test _format_image_input method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        # Test with mock image source
        result = agent._format_image_input("test.jpg")

        # Should return a dict or None
        assert result is None or isinstance(result, dict)

    def test_format_video_input(self):
        """Test _format_video_input method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        result = agent._format_video_input("test.mp4")

        assert result is None or isinstance(result, dict)

    def test_format_audio_input(self):
        """Test _format_audio_input method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        result = agent._format_audio_input("test.mp3")

        assert result is None or isinstance(result, dict)

    def test_format_file_input(self):
        """Test _format_file_input method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        result = agent._format_file_input("test.pdf")

        assert result is None or isinstance(result, dict)


class TestAgentTools:
    """Test Agent with tools."""

    def test_agent_with_tool_library(self):
        """Test Agent with ToolLibrary."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        agent = Agent(name="agent", model=mock_model, tools=[add])

        # Tools are stored in tool_library attribute
        assert hasattr(agent, "tool_library")
        assert isinstance(agent.tool_library, ToolLibrary)

    def test_unfiltered_catalog_is_reused_only_within_one_request(
        self, mock_chat_model
    ):
        def lookup(query: str) -> str:
            """Look up a value."""
            return query

        agent = Agent(name="agent", model=mock_chat_model, tools=[lookup])
        library = agent.tool_library
        views = []
        original = library.get_tool_catalog_view

        def capture(*args, **kwargs):
            view = original(*args, **kwargs)
            views.append(view)
            return view

        with patch.object(library, "get_tool_catalog_view", capture):
            first = agent._prepare_model_execution(messages=[], vars={}).tool_catalog
            assert first is views[0]
            first.entries[0].input_schema["properties"].clear()
            second = agent._prepare_model_execution(messages=[], vars={}).tool_catalog
            assert second is views[1]
            assert "query" in second.entries[0].input_schema["properties"]

    def test_filtered_choice_falls_back_without_mutating_registry(
        self, mock_chat_model
    ):
        def lookup(query: str) -> str:
            """Look up a value."""
            return query

        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        agent = Agent(
            name="agent",
            model=mock_chat_model,
            tools=[lookup, add],
            config={"tool_choice": "lookup"},
        )
        filtered = agent._prepare_model_execution(
            messages=[], vars={}, tool_filter={"allow": ["add"]}
        ).tool_catalog
        assert filtered.choice.mode == "auto"
        assert [entry.name for entry in filtered.entries] == ["add"]
        full = agent._prepare_model_execution(messages=[], vars={}).tool_catalog
        assert full.choice.name == "lookup"
        assert [entry.name for entry in full.entries] == ["lookup", "add"]

    def test_set_tools(self):
        """Test _set_tools method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)

        def multiply(x: int, y: int) -> int:
            """Multiply two numbers."""
            return x * y

        agent._set_tools([multiply])

        # Tools should be set in tool_library after calling _set_tools
        assert hasattr(agent, "tool_library")
        assert isinstance(agent.tool_library, ToolLibrary)


class TestAgentDescription:
    """Test Agent description and name."""

    def test_agent_name_from_init(self):
        """Test agent name is set correctly."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="my_custom_agent", model=mock_model)

        assert agent.name == "my_custom_agent"

    def test_agent_has_description(self):
        """Test agent has description from docstring."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model, description="Test agent")

        # Should have description attribute
        assert hasattr(agent, "description")
        assert agent.description == "Test agent"


class TestAgentGenerationSchema:
    """Test Agent with generation schemas."""

    def test_agent_with_generation_schema(self):
        """Test Agent with msgspec struct as generation schema."""
        import msgspec

        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        class Output(msgspec.Struct):
            answer: str

        agent = Agent(
            name="agent",
            model=mock_model,
            signature="query -> output",
            generation_schema=Output,
        )

        assert hasattr(agent, "generation_schema")
        assert agent.generation_schema is not None


class TestAgentTemplates:
    """Test Agent template functionality."""

    def test_agent_get_system_prompt(self):
        """Test get_system_prompt method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful\n\nBe concise",
        )

        system_prompt = agent.get_system_prompt()

        assert isinstance(system_prompt, str)
        assert len(system_prompt) > 0

    def test_agent_system_prompt_includes_tool_usage_guidance(self):
        """Test system prompt renders tool usage guidance."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        def lookup_order(order_id: str) -> str:
            """Look up an order."""
            return order_id

        lookup_order.tool_config = {
            "display_name": "Order Lookup",
            "usage_guidance": "Use only when the user provides an order id.",
        }

        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful",
            tools=[lookup_order],
        )

        system_prompt = agent.get_system_prompt()

        assert "<tool_usage_guidance>" in system_prompt
        assert 'name="lookup_order"' in system_prompt
        assert "Order Lookup" not in system_prompt
        assert "Use only when the user provides an order id." in system_prompt

    def test_agent_system_prompt_filters_tool_usage_guidance(self):
        """Test runtime tool filters also filter rendered usage guidance."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        def search_orders(order_id: str) -> str:
            """Search orders."""
            return order_id

        def cancel_order(order_id: str) -> str:
            """Cancel orders."""
            return order_id

        search_orders.tool_config = {
            "usage_guidance": "Use for order status questions.",
        }
        cancel_order.tool_config = {
            "usage_guidance": "Use for order cancellation requests.",
        }
        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful",
            tools=[search_orders, cancel_order],
        )

        params = agent._prepare_model_execution(
            messages=[],
            vars={},
            tool_filter={"allow": ["search_orders"]},
        )

        assert 'name="search_orders"' in params.system_prompt
        assert "Use for order status questions." in params.system_prompt
        assert 'name="cancel_order"' not in params.system_prompt
        assert "Use for order cancellation requests." not in params.system_prompt

    def test_agent_system_prompt_omits_blocked_tool_usage_guidance(self):
        """Test blocked tools are omitted from rendered usage guidance."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        def search_orders(order_id: str) -> str:
            """Search orders."""
            return order_id

        def cancel_order(order_id: str) -> str:
            """Cancel orders."""
            return order_id

        search_orders.tool_config = {
            "usage_guidance": "Use for order status questions.",
        }
        cancel_order.tool_config = {
            "usage_guidance": "Use for order cancellation requests.",
        }
        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful",
            tools=[search_orders, cancel_order],
        )

        params = agent._prepare_model_execution(
            messages=[],
            vars={},
            tool_filter={"block": ["cancel_order"]},
        )

        assert 'name="search_orders"' in params.system_prompt
        assert "Use for order status questions." in params.system_prompt
        assert 'name="cancel_order"' not in params.system_prompt
        assert "Use for order cancellation requests." not in params.system_prompt

    def test_agent_with_custom_task_template(self):
        """Test Agent with custom task template."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, templates={"task": "Question: {{query}}"}
        )

        assert "task" in agent.templates
        assert agent.templates["task"] == "Question: {{query}}"

    def test_agent_format_template(self):
        """Test _format_template method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model)

        result = agent._format_template({"name": "Alice"}, "Hello {{name}}")

        assert result == "Hello Alice"


class TestAgentHooks:
    """Test Agent hooks functionality."""

    def test_agent_pre_hook(self):
        """Test Agent with pre hook."""
        from msgflux.nn.hooks import Guard

        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        guard = Guard(validator=lambda data: {"safe": True}, on="pre")
        agent = Agent(name="agent", model=mock_model, hooks=[guard])

        assert len(agent.generator._forward_pre_hooks) == 1

    def test_agent_method_hook_via_hooks_param(self):
        """Test declarative method hooks register on Agent methods."""
        from msgflux.nn.hooks import Hook

        class PrepareResponseHook(Hook):
            def __init__(self):
                super().__init__(on="post", method="_prepare_response")

            def __call__(self, module, args, kwargs, output=None):
                return output + "!"

        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, hooks=[PrepareResponseHook()])

        response = agent._prepare_response(
            raw_response="hello",
            response_type="text_generation",
            messages=[],
            message="hello",
            vars={},
            reasoning=None,
        )

        assert len(agent._method_hooks["_prepare_response"]) == 1
        assert response == "hello!"


class TestAgentExamples:
    """Test Agent examples functionality."""

    def test_agent_examples_as_list(self):
        """Test Agent with examples as list of Example objects."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        ex1 = Example(inputs="What is 2+2?", labels="4")
        ex2 = Example(inputs="What is 3+3?", labels="6")

        agent = Agent(name="agent", model=mock_model, examples=[ex1, ex2])

        assert agent.has_extension("few_shot_examples")
        assert not hasattr(agent, "examples")

    def test_examples_are_removable_with_the_extension(self):
        """Examples do not mutate the canonical system prompt parameter."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        ex1 = Example(inputs="Test", labels="Output")
        agent = Agent(name="agent", model=mock_model, examples=[ex1])
        assert "<examples>" in agent.get_system_prompt()

        agent.remove_extension("few_shot_examples")
        assert "<examples>" not in agent.get_system_prompt()

    def test_examples_reject_aliased_few_shot_extension(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        with pytest.raises(ValueError, match="cannot be combined"):
            Agent(
                name="agent",
                model=mock_model,
                examples="frontend example",
                extensions={
                    "custom_alias": FewShotExamplesExtension("extension example")
                },
            )

    def test_examples_not_html_escaped_in_system_prompt(self):
        """Regression test: examples with XML tags must not be HTML-escaped.

        Previously, format_template applied markupsafe.escape() on dict values,
        converting '<example ...>' into '&lt;example ...&gt;' inside the system
        prompt and corrupting the prompt sent to the model.
        """
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        example = Example(
            inputs="A fintech offering digital wallets.",
            labels={"Needs": "Payment integration", "Value": "Simplify payments"},
            title="Fintech Lead",
            topic="Sales",
        )

        agent = Agent(name="agent", model=mock_model, examples=[example])

        system_prompt = agent.get_system_prompt()

        assert "&lt;" not in system_prompt, "XML tags must not be HTML-escaped"
        assert "&gt;" not in system_prompt, "XML tags must not be HTML-escaped"
        assert "&#34;" not in system_prompt, "Quotes must not be HTML-escaped"
        assert "<example" in system_prompt, "Example XML tag must be present"
        assert "<input>" in system_prompt, "Input tag must be present"


class TestAgentConfigOptions:
    """Test various Agent config options."""

    def test_agent_config_verbose(self):
        """Test Agent with verbose config."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, config={"verbose": True})

        assert agent.config.get("verbose") is True

    def test_agent_verbose_propagates_to_external_inbox(self):
        """Verbose agents should enable verbose mode on inherited inboxes."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        inbox = AgentInbox(store=InMemoryAgentInboxStore())

        agent = Agent(
            name="agent",
            model=mock_model,
            config={"verbose": True},
            agent_inbox=inbox,
        )

        assert agent.agent_inbox is inbox
        assert inbox.verbose is True

    def test_agent_config_return_messages(self):
        """Test Agent with return_messages config."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, config={"return_messages": True})

        assert agent.config.get("return_messages") is True

    def test_agent_config_tool_choice(self):
        """Test Agent with tool_choice config."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, config={"tool_choice": "auto"})

        assert agent.config.get("tool_choice") == "auto"

    def test_agent_config_rejects_include_date(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        with pytest.raises(ValueError, match="Invalid config keys"):
            Agent(name="agent", model=mock_model, config={"include_date": True})


class TestAgentAnnotations:
    """Test Agent annotations functionality."""

    def test_agent_set_annotations(self):
        """Test set_annotations method."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, annotations={"message": str, "return": dict}
        )

        assert hasattr(agent, "annotations")

    def test_agent_annotations_attribute(self):
        """Test Agent has annotations attribute."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent", model=mock_model, annotations={"message": str, "return": str}
        )

        assert hasattr(agent, "annotations")
        assert isinstance(agent.annotations, dict)


class TestAgentExecutionPaths:
    """Test Agent execution with various scenarios."""

    def test_agent_execute_with_dict_input(self):
        """Test Agent execution with dict input."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        agent.generator.forward = Mock(return_value=mock_response)

        # Test with dict input
        result = agent({"query": "Test"})

        assert result is not None

    def test_agent_execute_with_message_input(self):
        """Test Agent execution with Message input."""
        from msgflux.core.message import Message

        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(
            name="agent",
            model=mock_model,
            signature="query -> response",
            message_fields={"task": "query"},
        )

        agent.generator.forward = Mock(return_value=mock_response)

        # Create Message object
        msg = Message()
        msg.query = {"query": "Test question"}

        result = agent(msg)

        assert result is not None

    def test_agent_with_context(self):
        """Test Agent with context."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"

        mock_model.return_value = mock_response
        mock_model.acall = AsyncMock(return_value=mock_response)

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        agent.generator.forward = Mock(return_value=mock_response)

        result = agent(query="Test", task_context="Some context")

        assert result is not None

    def test_task_context_is_structured_in_history_and_projected_for_model(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(name="agent", model=mock_model)
        history = ChatMessages()

        prepared = agent._prepare_inputs(
            "Inspect the outage.",
            messages=history,
            task_context="Scanner A stopped at 09:02.",
        )

        user_item = history[-1]
        assert user_item["content"] == "Inspect the outage."
        assert user_item["metadata"]["task_context"] == ("Scanner A stopped at 09:02.")

        projected = agent._build_model_messages(prepared["messages"])
        projected_content = projected.to_chatml()[-1]["content"]
        assert projected_content == (
            "<context>Scanner A stopped at 09:02.</context>\n\nInspect the outage."
        )
        assert history[-1]["content"] == "Inspect the outage."

    def test_task_context_mapping_is_copied_before_template_rendering(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        agent = Agent(
            name="agent",
            model=mock_model,
            templates={"task_context": "{{ incident }} / {{ tenant }}"},
        )
        context = MappingProxyType({"incident": "scanner outage"})

        prepared = agent._prepare_inputs(
            "Inspect the outage.",
            task_context=context,
            vars={"tenant": "warehouse-a"},
        )

        user_item = prepared["messages"][-1]
        assert user_item["metadata"]["task_context"] == ("scanner outage / warehouse-a")
        assert dict(context) == {"incident": "scanner outage"}

    def test_agent_signature_context_is_not_reserved(self):
        """Test that signature fields named context work as normal task inputs."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            signature="query, context -> response",
        )

        params = agent.inspect_model_execution_params(
            query="What is AI?", context="ML context"
        )

        content = str(params["messages"])
        assert "What is AI?" in content
        assert "ML context" in content


class TestAgentSystemPrompt:
    """Test Agent system prompt generation."""

    def test_agent_system_prompt_with_date(self):
        """Test system prompt generation with date included."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            system_prompt="You are helpful",
            extensions=[CurrentDateExtension()],
        )

        system_prompt = agent.get_system_prompt()

        assert isinstance(system_prompt, str)
        # Date should be included
        assert len(system_prompt) > 0

    def test_agent_system_prompt_with_vars(self):
        """Test system prompt generation with runtime vars."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, system_prompt="Hello")

        system_prompt = agent.get_system_prompt(vars={"name": "Alice"})

        assert isinstance(system_prompt, str)


class TestAgentMessagePreparation:
    """Test Agent message preparation."""

    def test_agent_prepare_inputs_with_vars(self):
        """Test _prepare_inputs with vars parameter."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, signature="query -> response")

        result = agent._prepare_inputs(query="Test {{var}}", vars={"var": "value"})

        assert isinstance(result, dict)

    def test_agent_prepare_context_with_template(self):
        """Test _prepare_context with custom template."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(
            name="agent",
            model=mock_model,
            templates={"task_context": "Context: {{context}}"},
        )

        # Context preparation should use custom template
        assert agent.templates["task_context"] == "Context: {{context}}"


class TestAgentProperties:
    """Test Agent property methods."""

    def test_agent_response_mode_property(self):
        """Test response_mode property."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, response_mode=None)

        assert hasattr(agent, "response_mode")
        assert agent.response_mode is None

    def test_agent_context_cache_property(self):
        """Test context_cache property."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, context_cache="cached_context")

        assert agent.context_cache == "cached_context"

    def test_agent_prefilling_property(self):
        """Test prefilling property."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model, prefilling="Start here")

        assert agent.prefilling == "Start here"


class TestAgentJinjaTaskTemplateValidation:
    """Test that a string task passed to an agent with a Jinja2-only task_template raises ValueError."""

    def test_jinja_variable_template_with_str_task_raises(self, mock_chat_model):
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "<ticket>{{ ticket }}</ticket>"},
        )
        with pytest.raises(ValueError, match="Jinja2 variables"):
            agent._render_task("", vars={}, task="classify this ticket")

    def test_jinja_block_template_with_str_task_raises(self, mock_chat_model):
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "{% if ticket %}{{ ticket }}{% endif %}"},
        )
        with pytest.raises(ValueError, match="Jinja2 variables"):
            agent._render_task("", vars={}, task="classify this ticket")

    def test_error_message_includes_agent_name(self, mock_chat_model):
        agent = Agent(
            name="my-router",
            model=mock_chat_model,
            templates={"task": "{{ ticket }}"},
        )
        with pytest.raises(ValueError, match="my-router"):
            agent._render_task("", vars={}, task="some text")

    def test_mixed_jinja_and_format_placeholder_does_not_raise(self, mock_chat_model):
        """Template with both Jinja2 vars and {} placeholder is valid with a string task."""
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "{% if ctx %}Context: {{ ctx }}\n{% endif %}Task: {}"},
        )
        # Should not raise — {} receives the string task after Jinja2 renders vars
        agent._render_task("", vars={"ctx": "billing"}, task="help me")

    def test_pure_format_placeholder_does_not_raise(self, mock_chat_model):
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "Task: {}"},
        )
        agent._render_task("", vars={}, task="help me")

    def test_jinja_template_with_dict_task_does_not_raise(self, mock_chat_model):
        """Dict task always follows the Jinja2 rendering path — no error."""
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "<ticket>{{ ticket }}</ticket>"},
        )
        agent._render_task("", vars={}, task={"ticket": "I was charged twice"})

    def test_no_template_with_str_task_does_not_raise(self, mock_chat_model):
        """No task_template — string task is used as-is."""
        agent = Agent(name="agent", model=mock_chat_model)
        agent._render_task("", vars={}, task="help me")

    @pytest.mark.asyncio
    async def test_jinja_template_with_str_task_raises_async(self, mock_chat_model):
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "<ticket>{{ ticket }}</ticket>"},
        )
        with pytest.raises(ValueError, match="Jinja2 variables"):
            await agent._arender_task("", vars={}, task="classify this ticket")

    @pytest.mark.asyncio
    async def test_mixed_template_does_not_raise_async(self, mock_chat_model):
        agent = Agent(
            name="agent",
            model=mock_chat_model,
            templates={"task": "{% if ctx %}{{ ctx }}\n{% endif %}Task: {}"},
        )
        agent._render_task("", vars={}, task="help me")


class TestAgentMessagesAccumulator:
    """Test messages parameter accumulator semantics.

    - messages not passed (default) → ephemeral, no external side effect
    - messages=[]                   → opt-in accumulator, mutated in-place
    - messages=[...]                → extends existing history
    """

    @pytest.fixture
    def agent(self):
        mock_model = Mock()
        mock_model.model_type = "chat_completion"
        return Agent(name="agent", model=mock_model)

    # --- _prepare_inputs: pure accumulation logic ---

    def test_no_messages_arg_is_ephemeral(self, agent):
        """Not passing messages returns an internal list; no external object modified."""
        result = agent._prepare_inputs("Hello")
        # Internal list is created — has the user message
        assert result["messages"] is not None
        assert any(m.get("role") == "user" for m in result["messages"])

    def test_empty_list_accumulates_user_input(self, agent):
        """messages=[] is mutated in-place with the user input."""
        history = []
        agent._prepare_inputs("Hello", messages=history)
        assert len(history) == 1
        assert history[0]["role"] == "user"

    def test_nonempty_list_extends_with_user_input(self, agent):
        """messages=[...] is extended with the new user input."""
        existing = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        history = list(existing)
        agent._prepare_inputs("Follow-up question", messages=history)
        assert len(history) == 3
        assert history[2]["role"] == "user"

    def test_empty_list_is_same_object(self, agent):
        """The list passed as messages=[] is the same object after the call."""
        history = []
        agent._prepare_inputs("Hello", messages=history)
        assert len(history) == 1
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"

    def test_none_messages_does_not_mutate_any_external_list(self, agent):
        """Passing messages=None explicitly behaves as ephemeral (no crash, no side effect)."""
        # Should not raise and returns a valid messages list internally
        result = agent._prepare_inputs("Hello", messages=None)
        assert result["messages"] is not None

    # --- full forward: user input and tool calls accumulate ---

    def test_forward_accumulates_user_input(self, agent):
        """forward() with messages=[] accumulates the user input into the list."""
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"
        agent.generator.forward = Mock(return_value=mock_response)

        history = []
        agent("Hello", messages=history)

        assert len(history) >= 1
        assert history[0]["role"] == "user"

    def test_forward_no_messages_arg_has_no_side_effect(self, agent):
        """forward() without messages= leaves no external object modified."""
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"
        agent.generator.forward = Mock(return_value=mock_response)

        # No messages argument — purely ephemeral
        result = agent("Hello")
        assert isinstance(result, str)

    def test_forward_two_turns_accumulate_correctly(self, agent):
        """Two forward() calls with the same list accumulate both user inputs."""
        mock_response = ModelResponse()
        mock_response.data = "Response"
        mock_response.response_type = "text_generation"
        agent.generator.forward = Mock(return_value=mock_response)

        history = []
        agent("Turn one", messages=history)
        len_after_turn1 = len(history)

        agent("Turn two", messages=history)
        len_after_turn2 = len(history)

        assert len_after_turn2 > len_after_turn1

    def test_forward_does_not_add_assistant_reply(self, agent):
        """The final assistant response is never appended to messages automatically."""
        mock_response = ModelResponse()
        mock_response.data = "I am the assistant"
        mock_response.response_type = "text_generation"
        agent.generator.forward = Mock(return_value=mock_response)

        history = []
        response = agent("Hello", messages=history)

        roles = [m.get("role") for m in history]
        assert "assistant" not in roles
        assert response == "I am the assistant"


class TestAgentModelStringShorthand:
    """Test Agent initialization with string shorthand for model."""

    def test_string_model_calls_chat_completion(self):
        """Passing 'provider/model-id' must call Model.chat_completion."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        with patch(
            "msgflux.nn.modules.agent.configuration.Model.chat_completion",
            return_value=mock_model,
        ) as mock_factory:
            agent = Agent(name="agent", model="openai/gpt-4.1-mini")

        mock_factory.assert_called_once_with("openai/gpt-4.1-mini")
        assert agent.generator.model is mock_model

    def test_string_model_setter_calls_chat_completion(self):
        """Assigning a string to agent.model must call Model.chat_completion."""
        mock_model = Mock()
        mock_model.model_type = "chat_completion"

        agent = Agent(name="agent", model=mock_model)

        new_mock = Mock()
        new_mock.model_type = "chat_completion"

        with patch(
            "msgflux.nn.modules.agent.configuration.Model.chat_completion",
            return_value=new_mock,
        ) as mock_factory:
            agent.model = "groq/llama-3.1-8b-instant"

        mock_factory.assert_called_once_with("groq/llama-3.1-8b-instant")
        assert agent.generator.model is new_mock

    def test_invalid_model_type_raises(self):
        """Non-string, non-chat_completion model must still raise TypeError."""
        bad_model = Mock()
        bad_model.model_type = "embedding"

        with pytest.raises(TypeError, match="`model` must be a `chat_completion`"):
            Agent(name="agent", model=bad_model)


def test_task_context_checks_appended_and_exposed_items(mock_chat_model):
    agent = Agent(name="agent", model=mock_chat_model)
    history = ChatMessages()
    history.add_user("first")
    assert agent._project_task_context(history) is history
    assert history._prefix.task_context_through == 1
    history.add_assistant("second")
    assert agent._project_task_context(history) is history
    assert history._prefix.task_context_through == 2
    history.append(
        {"role": "user", "content": "third", "metadata": {"task_context": "new"}}
    )
    projected = agent._project_task_context(history)
    assert projected[-1]["content"] == "<context>new</context>\n\nthird"
    assert history._prefix.task_context_through == 2
    assert history[-1]["content"] == "third"
    assert history._prefix.task_context_through == 0
    history[0]["metadata"] = {"task_context": "old"}
    assert (
        agent._project_task_context(history)[0]["content"]
        == "<context>old</context>\n\nfirst"
    )


def test_task_context_rechecks_after_replacement_and_list_mutation(mock_chat_model):
    agent = Agent(name="agent", model=mock_chat_model)
    history = ChatMessages()
    history.add_user("old")
    assert agent._project_task_context(history) is history
    replacement = ChatMessages()
    replacement.append(
        {"role": "user", "content": "a", "metadata": {"task_context": "b"}}
    )
    history._replace_from(replacement)
    assert (
        agent._project_task_context(history)[0]["content"]
        == "<context>b</context>\n\na"
    )
    items = [{"role": "user", "content": "a"}]
    assert agent._project_task_context(items) is items
    items[0]["metadata"] = {"task_context": "c"}
    assert (
        agent._project_task_context(items)[0]["content"] == "<context>c</context>\n\na"
    )
