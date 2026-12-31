import asyncio
import contextvars
import copy
import functools
import inspect
import weakref
from collections import OrderedDict, namedtuple
from concurrent.futures import Future
from contextlib import nullcontext, suppress
from types import MethodType
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import msgspec
from jinja2 import Template

try:
    from code2mermaid import code_to_mermaid
    from mermaid import Mermaid
except ImportError:
    code_to_mermaid = None
    Mermaid = None
from msgtrace.sdk import MsgTraceAttributes
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from msgflux._private.executor import Executor
from msgflux.core.dotdict import dotdict
from msgflux.core.message import Message
from msgflux.core.update import Update, validate_path
from msgflux.data.parsers.parser import Parser
from msgflux.data.retrievers.retriever import Retriever
from msgflux.envs import envs
from msgflux.exceptions import (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.models.gateway import ModelGateway
from msgflux.models.model import Model
from msgflux.models.response import (
    ModelResponse,
    ModelStreamResponse,
    _stream_response_from_result,
)
from msgflux.nn.events import _SilentTurnEnd
from msgflux.nn.hooks import Hook, RemovableHandle
from msgflux.nn.hooks.events import RunEndContext
from msgflux.nn.parameter import Parameter
from msgflux.runtime.abort import await_with_abort
from msgflux.runtime.context import execution_context, get_execution_context
from msgflux.runtime.events import (
    EventType,
    ExecutionEvent,
    _AsyncEventChannel,
    _capture_events,
    _hub_event_sink,
    _is_capturing_events,
    _is_event_stream_root,
    _track_event_task,
    emit_event,
    event_source,
)
from msgflux.telemetry import Spans
from msgflux.telemetry.context import aactive_span, active_span
from msgflux.utils.convert import convert_camel_snake_to_title
from msgflux.utils.errors import exception_message
from msgflux.utils.mermaid import plot_mermaid
from msgflux.utils.msgspec import StructFactory
from msgflux.utils.templates import _normalize_rendered, format_template
from msgflux.utils.validation import is_builtin_type, is_subclass_of

__all__ = [
    "Module",
    "register_module_buffer_registration_hook",
    "register_module_forward_hook",
    "register_module_forward_pre_hook",
    "register_module_module_registration_hook",
    "register_module_parameter_registration_hook",
]

MSGFLUX_DESERIALIZABLE_CLS: Dict[str, Type] = {
    "model": Model,
    "model_gateway": ModelGateway,
    "parser": Parser,
    "retriever": Retriever,
}


def _deserialize_msgflux_value(data: Dict[str, Any]) -> Any:
    """Rebuild a serialized msgflux buffer without mutating ``data``."""
    msgflux_type = data["msgflux_type"]
    if msgflux_type == "generation_schema":
        return StructFactory.from_schema(data["state"])
    if msgflux_type == "model_gateway":
        return ModelGateway.from_serialized(data)

    return MSGFLUX_DESERIALIZABLE_CLS[msgflux_type].from_serialized(
        data["provider"], data[f"{msgflux_type}_type"], data["state"]
    )


_MAX_SYSTEM_TEMPLATE_CHARS = 8192

T = TypeVar("T", bound="Module")


def _run_exception_event(error: BaseException) -> str:
    if isinstance(error, TaskPauseRequestedError):
        return EventType.RUN_PAUSED
    if isinstance(
        error,
        (AbortRequestedError, TaskInterruptRequestedError, asyncio.CancelledError),
    ):
        return EventType.RUN_INTERRUPTED
    return EventType.RUN_ERROR


class _IncompatibleKeys(
    namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"]),
):
    def __repr__(self):
        if not self.missing_keys and not self.unexpected_keys:
            return "<All keys matched successfully>"
        return super().__repr__()

    __str__ = __repr__


def _addindent(s_, num_spaces: int):
    s = s_.split("\n")
    # don't do anything for single-line stuff
    if len(s) == 1:
        return s_
    first = s.pop(0)
    s = [(num_spaces * " ") + line for line in s]
    s = "\n".join(s)
    s = first + "\n" + s
    return s


def get_callable_name(callable: Callable) -> str:  # noqa: A002
    if isinstance(callable, Module):
        return callable.get_module_name()
    elif inspect.isfunction(callable):
        return callable.__name__
    else:
        return callable.__class__.__name__


r"""This tracks hooks common to all modules that are executed immediately before
.registering the buffer/module/parameter"""
_global_buffer_registration_hooks: Dict[int, Callable] = OrderedDict()
_global_module_registration_hooks: Dict[int, Callable] = OrderedDict()
_global_parameter_registration_hooks: Dict[int, Callable] = OrderedDict()


class _WrappedHook:
    def __init__(self, hook: Callable, module: Optional["Module"] = None):
        self.hook: Callable = hook
        functools.update_wrapper(self, hook)

        self.with_module: bool = False

        if module is not None:
            self.module: weakref.ReferenceType[Module] = weakref.ref(module)
            self.with_module = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.with_module:
            module = self.module()
            if module is None:
                raise RuntimeError("You are trying to call the hook of a dead Module!")
            return self.hook(module, *args, **kwargs)
        return self.hook(*args, **kwargs)

    def __getstate__(self) -> Dict:
        result = {"hook": self.hook, "with_module": self.with_module}
        if self.with_module:
            result["module"] = self.module()

        return result

    def __setstate__(self, state: Dict):
        self.hook = state["hook"]
        self.with_module = state["with_module"]

        if self.with_module:
            if state["module"] is None:
                raise RuntimeError(
                    "You are trying to revive the hook of a dead Module!"
                )
            self.module = weakref.ref(state["module"])


r"""This tracks hooks common to all modules that are executed before/after
calling forward. This is global state used for debugging/profiling
purposes"""
_global_forward_pre_hooks: Dict[int, Callable] = OrderedDict()
_global_forward_hooks: Dict[int, Callable] = OrderedDict()
_global_forward_hooks_always_called: Dict[int, bool] = OrderedDict()
_global_forward_hooks_with_kwargs: Dict[int, bool] = OrderedDict()


def register_module_buffer_registration_hook(
    hook: Callable[..., None],
) -> RemovableHandle:
    """Register a buffer registration hook common to all modules.

    !!! warning

        This adds global state to the `nn.Module` module

    The hook will be called every time `register_buffer` is invoked.
    It should have the following signature:

        hook(module, name, buffer) -> None or new buffer

    The hook can modify the input or return a single modified value in the hook.

    Returns:
        msgflux.nn.utils.hooks.RemovableHandle: A handle that can be used
        to remove the added hook by calling ``handle.remove()``
    """
    handle = RemovableHandle(_global_buffer_registration_hooks)
    _global_buffer_registration_hooks[handle.id] = hook
    return handle


def register_module_module_registration_hook(
    hook: Callable[..., None],
) -> RemovableHandle:
    """Register a module registration hook common to all modules.

    !!! warning

        This adds global state to the `nn.Module` module

    The hook will be called every time `register_module` is invoked.
    It should have the following signature::

        hook(module, name, submodule) -> None or new submodule

    The hook can modify the input or return a single modified value in the hook.

    Returns:
        msgflux.nn.utils.hooks.RemovableHandle: A handle that can be used
        to remove the added hook by calling ``handle.remove()``
    """
    handle = RemovableHandle(_global_module_registration_hooks)
    _global_module_registration_hooks[handle.id] = hook
    return handle


def register_module_parameter_registration_hook(
    hook: Callable[..., None],
) -> RemovableHandle:
    """Register a parameter registration hook common to all modules.

    !!! warning

        This adds global state to the `nn.Module` module

    The hook will be called every time :func:`register_parameter` is invoked.
    It should have the following signature::

        hook(module, name, param) -> None or new parameter

    The hook can modify the input or return a single modified value in the hook.

    Returns:
        msgflux.nn.utils.hooks.RemovableHandle: A handle that can be used to remove
        the added hook by calling ``handle.remove()``.
    """
    handle = RemovableHandle(_global_parameter_registration_hooks)
    _global_parameter_registration_hooks[handle.id] = hook
    return handle


def register_module_forward_pre_hook(hook: Callable[..., None]) -> RemovableHandle:
    """Register a forward pre-hook common to all modules.

    !!! warning

        This adds global state to the `nn.module` module
        and it is only intended for debugging/profiling purposes.

    The hook will be called every time before :func:`forward` is invoked.
    It should have the following signature::

        hook(module, input) -> None or modified input

    The input contains only the positional arguments given to the module.
    Keyword arguments won't be passed to the hooks and only to the ``forward``.
    The hook can modify the input. User can either return a tuple or a
    single modified value in the hook. We will wrap the value into a tuple
    if a single value is returned(unless that value is already a tuple).

    This hook has precedence over the specific module hooks registered with
    ``register_forward_pre_hook``.

    Returns:
        :class:`msgflux.nn.utils.hooks.RemovableHandle`:
            a handle that can be used to remove the added hook by calling
            ``handle.remove()``
    """
    handle = RemovableHandle(_global_forward_pre_hooks)
    _global_forward_pre_hooks[handle.id] = hook
    return handle


def register_module_forward_hook(
    hook: Callable[..., None],
    *,
    with_kwargs: bool = False,
    always_call: bool = False,
) -> RemovableHandle:
    """Register a global forward hook for all the modules.

    !!! warning

        This adds global state to the `nn.module` module
        and it is only intended for debugging/profiling purposes.

    The hook will be called every time after :func:`forward` has computed an output.
    It should have the following signature::

        hook(module, input, output) -> None or modified output

    The input contains only the positional arguments given to the module.
    Keyword arguments won't be passed to the hooks and only to the ``forward``.
    The hook can modify the output. It can modify the input inplace but
    it will not have effect on forward since this is called after
    :func:`forward` is called.

    Args:
        hook:
            The user defined hook to be registered.
        always_call:
            If ``True`` the ``hook`` will be run regardless of
            whether an exception is raised while calling the Module.
            Default: ``False``
    Returns:
        :class:`msgflux.nn.utils.hooks.RemovableHandle`:
            a handle that can be used to remove the added hook by calling
            ``handle.remove()``

    This hook will be executed before specific module hooks registered with
    ``register_forward_hook``.
    """
    handle = RemovableHandle(
        _global_forward_hooks, extra_dict=_global_forward_hooks_always_called
    )
    _global_forward_hooks[handle.id] = hook
    if with_kwargs:
        _global_forward_hooks_with_kwargs[handle.id] = True
    if always_call:
        _global_forward_hooks_always_called[handle.id] = True
    return handle


def _forward_unimplemented(self, *inputs: Any) -> None:
    """Define the computation performed at every call.

    Should be overridden by all subclasses.

    !!! note

        Although the recipe for forward pass needs to be defined within
        this function, one should call the :class:`Module` instance afterwards
        instead of this since the former takes care of running the
        registered hooks while the latter silently ignores them.
    """
    raise NotImplementedError(
        f"Module [{type(self).__name__}] is missing the required `forward` function"
    )


async def _aforward_unimplemented(self, *inputs: Any) -> None:
    """Define the async computation performed at every acall.

    Should be overridden by all subclasses that want async support.

    !!! note

        Although the recipe for async forward pass needs to be defined within
        this function, one should call the :class:`Module` instance's acall
        method afterwards instead of this since the former takes care of running
        the registered hooks while the latter silently ignores them.
    """
    raise NotImplementedError(
        f"Module [{type(self).__name__}] is missing the required `aforward` function"
    )


class Module:
    training: bool
    _version: int = 1
    """This allows better BC support for :meth:`load_state_dict`. In
    :meth:`state_dict`, the version number will be saved as in the attribute
    `_metadata` of the returned state dict, and thus pickled. `_metadata` is a
    dictionary with keys that follow the naming convention of state dict. See
    ``_load_from_state_dict`` on how to use this information in loading.

    If new parameters/buffers are added/removed from a module, this number shall
    be bumped, and the module's `_load_from_state_dict` method can compare the
    version number and do appropriate changes if the state dict is from before
    the change."""
    _parameters: Dict[str, Optional[Parameter]] = OrderedDict()
    _buffers: Dict[str, Optional[Any]] = OrderedDict()
    _modules: Dict[str, Optional["Module"]] = OrderedDict()
    _forward_hooks: Dict[int, Callable]
    _forward_hooks_with_kwargs: Dict[int, bool]
    _forward_hooks_always_called: Dict[int, bool]
    _forward_pre_hooks: Dict[int, Callable]
    _forward_pre_hooks_with_kwargs: Dict[int, bool]
    _method_pre_hooks: Dict[str, Dict[int, Callable]]
    _method_hooks: Dict[str, Dict[int, Callable]]
    _lifecycle_hooks: Dict[str, Dict[int, "Hook"]]
    _load_state_dict_post_hooks: Dict[int, Callable]
    _load_state_dict_pre_hooks: Dict[int, Callable]
    _state_dict_hooks: Dict[int, Callable]
    _state_dict_pre_hooks: Dict[int, Callable]
    call_super_init: bool = False

    def __init__(self, *args, **kwargs) -> None:
        if self.call_super_init is False and bool(kwargs):
            raise TypeError(
                f"{type(self).__name__}.__init__() got an unexpected "
                f"keyword argument `{next(iter(kwargs))}`"
            )

        if self.call_super_init is False and bool(args):
            raise TypeError(
                f"{type(self).__name__}.__init__() takes 1 positional "
                f"argument but {len(args) + 1} were"
            )

        """
        Calls super().__setattr__('a', a) instead of the typical self.a = a
        to avoid Module.__setattr__ overhead. Module's __setattr__ has special
        handling for parameters, submodules, and buffers but simply calls into
        super().__setattr__ for all other attributes.
        """
        super().__setattr__("training", True)
        super().__setattr__("_parameters", {})
        super().__setattr__("_buffers", {})
        super().__setattr__("_non_persistent_buffers_set", set())  # ?
        super().__setattr__("_forward_pre_hooks", OrderedDict())
        super().__setattr__("_forward_hooks", OrderedDict())
        super().__setattr__("_forward_hooks_always_called", OrderedDict())
        super().__setattr__("_method_pre_hooks", {})
        super().__setattr__("_method_hooks", {})
        super().__setattr__("_lifecycle_hooks", {})
        super().__setattr__("_state_dict_hooks", OrderedDict())
        super().__setattr__("_state_dict_pre_hooks", OrderedDict())
        super().__setattr__("_load_state_dict_pre_hooks", OrderedDict())
        super().__setattr__("_load_state_dict_post_hooks", OrderedDict())
        super().__setattr__("_modules", {})

        if self.call_super_init:
            super().__init__(*args, **kwargs)

    forward: Callable[..., Any] = _forward_unimplemented
    aforward: Callable[..., Any] = _aforward_unimplemented

    # msgflux funcs

    def _get_mermaid(
        self,
        title: Optional[str] = None,
        orientation: Optional[str] = "TD",
        *,
        remove_self: Optional[bool] = True,
    ) -> str:
        if code_to_mermaid is None:
            raise ImportError(
                "`mermaid` client is not available. "
                "Install with `pip install msgflux[plot]`."
            )
        mermaid = code_to_mermaid(
            inspect.getsource(self.forward),
            remove_self=remove_self,
            title=title,
            orientation=orientation,
        )
        return mermaid

    def plot(
        self,
        title: Optional[str] = None,
        orientation: Optional[str] = "TD",
        *,
        remove_self: Optional[bool] = True,
    ) -> "Mermaid":
        """Generates and renders a Mermaid diagram of the `forward` method.

        This method extracts the source code of the `forward` method and converts
        it into a Mermaid diagram for visualization. Optionally, it can clean up
        the code by removing references to `self` to produce a cleaner diagram.

        Args:
            title:
                Title to display at the top of the Mermaid diagram.
            orientation:
                Diagram orientation. Options include "TD" (top-down),
                "LR" (left-right), etc.
            remove_self:
                Whether to remove references to `self` from the code before
                generating the diagram. Useful for cleaner output.

        Returns:
            The rendered Mermaid diagram.
        """
        mermaid = self._get_mermaid(title, orientation, remove_self)
        return plot_mermaid(mermaid)

    def _get_content_from_or_input(self, path: str, message: Message) -> Any:
        """Returns the first valid content from OR input."""
        content = None
        for single_path in path:
            content = message.get(single_path)
            if content is not None:
                break
        return content

    def _get_content_from_message(self, path: str, message: Message):
        content = None
        if isinstance(message, dotdict):
            if isinstance(path, tuple):  # OR inputs
                content = self._get_content_from_or_input(path, message)
            else:
                content = message.get(path)
        return content

    def _extract_message_values(
        self, paths: Union[str, List[str], Dict[str, str]], message: Message
    ) -> Optional[Union[str, Dict[str, Any], List[Any], None]]:
        """Process inputs based on their type (str, tuple, dict, list)
        by extracting content from the message.
        """
        if isinstance(paths, (str, tuple)):  # tuple = OR inputs
            return self._get_content_from_message(paths, message)
        elif isinstance(paths, dict):
            return dotdict(
                {
                    key: self._get_content_from_message(path, message)
                    for key, path in paths.items()
                }
            )
        elif isinstance(paths, list):
            return [
                self._get_content_from_message(path, message)
                for path in paths
                if self._get_content_from_message(path, message) is not None
            ]
        return None

    def _format_task_template(self, content: Union[str, Dict[str, Any]]) -> str:
        return self._format_template(content, self.templates.get("task"))

    def _format_response_template(self, content: str) -> str:
        return self._format_template(content, self.templates.get("response"))

    def _format_template(
        self, content: Union[str, Dict[str, Any]], raw_template: str
    ) -> str:
        if type(content) is not dict or type(raw_template) is not str:
            return format_template(content, raw_template)
        state = super().__getattribute__("__dict__")
        parameters = state.get("_parameters")
        prompt = parameters and parameters.get("system_prompt")
        if type(prompt) is not Parameter or prompt.data is not raw_template:
            return format_template(content, raw_template)
        if len(raw_template) > _MAX_SYSTEM_TEMPLATE_CHARS:
            state.pop("_compiled_system_template", None)
            return format_template(content, raw_template)

        cached = state.get("_compiled_system_template")
        if cached is None or cached[0] is not raw_template:
            # Publish the pair together. Concurrent renders use a local
            # reference and a fresh Jinja context for each call.
            cached = (raw_template, Template(raw_template))
            state["_compiled_system_template"] = cached
        return _normalize_rendered(cached[1].render(content))

    def set_name(self, name: str):
        if isinstance(name, str):
            if name != "":
                self.register_buffer("name", name)
            else:
                raise ValueError("`name` requires a string not empty")
        else:
            raise TypeError(f"`name` need be a `str` given {type(name)}")

    def set_annotations(self, annotations: Dict[str, type]):
        if isinstance(annotations, dict):
            super().__setattr__("annotations", annotations)
        else:
            raise TypeError(f"`annotations` need be a `dict` given {type(annotations)}")

    def _set_response_mode(self, response_mode: Optional[str]):
        if response_mode is None:
            self.register_buffer("response_mode", None)
        elif isinstance(response_mode, str):
            if response_mode in ("", ":"):
                raise ValueError("`response_mode` requires a non-empty string or None")
            if response_mode.endswith(":"):
                validate_path(response_mode[:-1])
            self.register_buffer("response_mode", response_mode)
        else:
            raise TypeError(
                f"`response_mode` requires a string or None, got `{type(response_mode)}`"  # noqa: E501
            )

    def _set_prompt(self, prompt: Optional[str] = None):
        if isinstance(prompt, str) or prompt is None:
            self.register_buffer("prompt", prompt)
        else:
            raise TypeError(f"`prompt` need be a str or None given `{type(prompt)}`")

    def _set_execution_kwargs(self, execution_kwargs: Optional[Dict[str, Any]] = None):
        if isinstance(execution_kwargs, dict) or execution_kwargs is None:
            if isinstance(execution_kwargs, dict):
                execution_kwargs = dotdict(execution_kwargs)
            self.register_buffer("execution_kwargs", execution_kwargs)
        else:
            raise TypeError(
                "`execution_kwargs` need be a dict or None "
                f"given `{type(execution_kwargs)}`"
            )

    def _extract_raw_response(
        self, model_response: Union[ModelResponse, ModelStreamResponse]
    ) -> Any:
        if isinstance(model_response, ModelResponse):
            return model_response.consume()
        elif isinstance(model_response, ModelStreamResponse):
            return model_response
        else:
            raise ValueError(f"Unsupported `model_response={type(model_response)}`")

    def _prepare_response(self, raw_response: Any, message: Any) -> Any:
        if not isinstance(raw_response, ModelStreamResponse) and (
            hasattr(self, "templates") and self.templates.get("response") is not None
        ):
            response = self._format_response_template(raw_response)
        else:
            response = raw_response
        return self._define_response_mode(response, message)

    def _define_response_mode(self, response: Any, message: Any) -> Any:
        if self.response_mode is None:
            return response
        elif self.response_mode.endswith(":"):
            return Update().set(self.response_mode[:-1], response)
        elif isinstance(message, dotdict):
            message.set(self.response_mode, response)
            return None
        else:
            raise ValueError("For non-dotdict objects, `response_mode` must be None")

    def _set_task(
        self, task: Optional[Union[str, Dict[str, str], Tuple[str, ...]]] = None
    ):
        if isinstance(task, (str, dict, tuple)) or task is None:
            if isinstance(task, str) and task == "":
                raise ValueError(f"`task` requires a string not empty given `{task}`")
            if isinstance(task, (dict, tuple)) and not task:
                raise ValueError(
                    f"`task` requires a dict or tuple not empty given `{task}`"
                )
            self.register_buffer("task", task)
        else:
            raise TypeError(
                f"`task` requires a string, dict or None, given `{type(task)}`"
            )

    def _set_task_multimodal(
        self, task_multimodal: Optional[Dict[str, List[str]]] = None
    ):
        if isinstance(task_multimodal, dict) or task_multimodal is None:
            if not task_multimodal and task_multimodal is not None:
                raise ValueError(
                    "`task_multimodal` requires a dict not empty"
                    f"given `{task_multimodal}`"
                )
            self.register_buffer("task_multimodal", task_multimodal)
        else:
            raise TypeError(
                f"`task_multimodal` requires a dict given `{type(task_multimodal)}`"
            )

    def _set_model_preference(self, model_preference: Optional[str] = None):
        if isinstance(model_preference, str) or model_preference is None:
            self.register_buffer("model_preference", model_preference)
        else:
            raise TypeError(
                "`model_preference` need be a string or None, "
                f"given `{type(model_preference)}`"
            )

    def _set_hooks(
        self,
        hooks: Optional[List["Hook"]] = None,
        processors: Optional[Dict[str, Callable]] = None,
    ):
        """Register hooks on their declared targets.

        Each hook declares its own ``target`` attribute (submodule name).
        If ``target`` is ``None``, the hook registers on ``self``.

        Args:
            hooks: List of Hook instances to register.
            processors: Optional dict mapping processor keys to callables.
                Keys are matched via ``hook.processor_key``.
        """
        if hooks is None:
            return
        for i, hook in enumerate(hooks):
            if not isinstance(hook, Hook):
                raise TypeError(
                    f"Hook at index {i} must be a Hook instance, given `{type(hook)}`"
                )
            # Resolve target via hook.target
            if hook.target is not None:
                resolved_target = getattr(self, hook.target)
            else:
                resolved_target = self
            if not isinstance(resolved_target, Module):
                raise TypeError(
                    f"Hook target `{hook.target}` must resolve to a Module, "
                    f"given `{type(resolved_target)}`"
                )
            # Auto-assign processor via hook.processor_key
            if processors and hook.processor_key:
                processor = processors.get(hook.processor_key)
                if processor is not None and getattr(hook, "processor", None) is None:
                    hook.processor = processor
            hook.register(resolved_target)

    def _set_message_fields(self, message_fields: Optional[Dict[str, Any]] = None):
        """Set message field mappings.

        Args:
            message_fields: Dictionary mapping field names to their values.
                Valid keys: "task", "task_multimodal", "model_preference"

        Raises:
            TypeError: If message_fields is not a dict or None
            ValueError: If invalid keys are provided
        """
        # Define valid keys for base Module class
        valid_keys = {"task", "task_multimodal", "model_preference"}

        if message_fields is None:
            # Set all fields to None
            self._set_task(None)
            self._set_task_multimodal(None)
            self._set_model_preference(None)
            return

        if not isinstance(message_fields, dict):
            raise TypeError(
                f"`message_fields` must be a dict or None, given "
                f"`{type(message_fields)}`"
            )

        # Validate keys
        invalid_keys = set(message_fields.keys()) - valid_keys
        if invalid_keys:
            raise ValueError(
                f"Invalid message_fields keys: {invalid_keys}. "
                f"Valid keys are: {valid_keys}"
            )

        # Set each field using its setter, defaulting to None if not provided
        self._set_task(message_fields.get("task"))
        self._set_task_multimodal(message_fields.get("task_multimodal"))
        self._set_model_preference(message_fields.get("model_preference"))

    def _set_templates(self, templates: Optional[Dict[str, str]] = None):
        """Set Jinja templates for different workflow stages.

        Args:
            templates: Dictionary mapping template types to Jinja template strings.
                Valid keys: "task", "response", "task_context"

        Raises:
            TypeError: If templates is not a dict or None
            ValueError: If invalid keys are provided

        Note:
            The "task_context" template applies only to task context, not to
            context_cache.
        """
        # Define valid keys
        valid_keys = {"task", "response", "task_context"}

        if templates is None:
            self.templates = {}
            return

        if not isinstance(templates, dict):
            raise TypeError(
                f"`templates` must be a dict or None, given `{type(templates)}`"
            )

        # Validate keys
        invalid_keys = set(templates.keys()) - valid_keys
        if invalid_keys:
            raise ValueError(
                f"Invalid templates keys: {invalid_keys}. Valid keys are: {valid_keys}"
            )

        # Validate that all values are strings or None
        for key, template in templates.items():
            if not isinstance(template, str) and template is not None:
                raise TypeError(
                    f"Template '{key}' must be a string or None, "
                    f"given `{type(template)}`"
                )

        # Store templates
        self.templates = templates.copy()

    def get_model_preference_from_message(self, message: Message) -> Optional[str]:
        if isinstance(message, dotdict) and isinstance(self.model_preference, str):
            return message.get(self.model_preference)
        else:
            return None

    def set_description(self, description: Optional[str] = None):
        if isinstance(description, str) or description is None:
            if isinstance(description, str):
                description = inspect.cleandoc(description)
            self.register_buffer("description", description)
        else:
            raise ValueError("`description` requires a string not empty")

    def get_module_name(self):
        module_name = getattr(self, "name", None)
        if module_name is None:
            module_name = self._get_name()
        return module_name

    def get_module_description(self):
        module_description = getattr(self, "description", None)
        if module_description is None:
            module_description = self.__class__.__doc__
        return module_description

    def get_module_annotations(self):
        module_annotations = getattr(self, "annotations", None)
        if module_annotations is None:
            module_annotations = self.__class__.__annotations__
        return module_annotations

    # msgflux END

    def register_buffer(self, name: str, data: Any) -> None:
        """Add a buffer to the module.

        This is typically used to register data that should not be considered a
        module parameter but is part of the module's state. Buffers are persistent
        and will be saved alongside parameters in the module's state.

        Buffers can be accessed as attributes using the given name.

        Args:
            name:
                Name of the buffer. The buffer can be accessed
                from this module using the given name.
            data:
                Data to be registered as a buffer.

        !!! example
            ```python
            class MyAgent(Agent):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("context", {"domain": "finance"})
            ```
        """
        if "_buffers" not in self.__dict__:
            raise AttributeError("cannot assign buffer before Module.__init__() call")
        elif not isinstance(name, str):
            raise TypeError(f"buffer name should be a string. Got {type(name)}")
        elif "." in name:
            raise KeyError("buffer name can't contain '.'")
        elif name == "":
            raise KeyError("buffer name can't be empty string")
        else:
            for hook in _global_buffer_registration_hooks.values():
                output = hook(self, name, data)
                if output is not None:
                    data = output

            self._buffers[name] = data
            self._non_persistent_buffers_set.discard(name)

    def register_parameter(self, name: str, param: Parameter) -> None:
        """Add a parameter to the module.

        The parameter can be accessed as an attribute using given name.

        Args:
            name (str): name of the parameter. The parameter can be accessed
                from this module using the given name
            param (Parameter or None): parameter to be added to the module. If
                ``None``, then operations that run on parameters, such as :attr:`cuda`,
                are ignored. If ``None``, the parameter is **not** included in the
                module's :attr:`state_dict`.
        """
        if "_parameters" not in self.__dict__:
            raise AttributeError(
                "cannot assign parameter before Module.__init__() call"
            )

        elif not isinstance(name, str):
            raise TypeError(f"parameter name should be a string. Got {type(name)}")
        elif "." in name:
            raise KeyError("parameter name can't contain '.'")
        elif name == "":
            raise KeyError("parameter name can't be empty string")
        elif name in self.__dict__ and name not in self._parameters:
            raise KeyError(f"attribute '{name}' already exists")
        elif param is None:
            self._parameters[name] = None
        elif not isinstance(param, Parameter):
            raise TypeError(
                f"cannot assign `{type(param)}` object to parameter `{name}` "
                "(msgflux.nn.Parameter required)"
            )
        else:
            for hook in _global_parameter_registration_hooks.values():
                output = hook(self, name, param)
                if output is not None:
                    param = output
            self._parameters[name] = param

    def add_module(self, name: str, module: "Module") -> None:
        """Add a child module to the current module.

        The module can be accessed as an attribute using the given name.

        Args:
            name (str): name of the child module. The child module can be
                accessed from this module using the given name
            module (Module): child module to be added to the module.
        """
        if not isinstance(module, Module) and module is not None:
            raise TypeError(f"{type(module)} is not a Module subclass")
        elif not isinstance(name, str):
            raise TypeError(f"module name should be a string. Got {type(name)}")
        elif name in self.__dict__ and name not in self._modules:
            raise KeyError(f"attribute `{name}` already exists")
        elif "." in name:
            raise KeyError(f"module name can't contain '.', got: {name}")
        elif name == "":
            raise KeyError("module name can't be empty string ")
        for hook in _global_module_registration_hooks.values():
            output = hook(self, name, module)
            if output is not None:
                module = output
        self._modules[name] = module

    def register_module(self, name: str, module: "Module") -> None:
        """Alias for :func:`add_module`."""
        self.add_module(name, module)

    def get_submodule(self, target: str) -> "Module":
        """Return the submodule given by ``target``
        if it exists, otherwise throw an error.

        For example, let's say you have an ``nn.Module`` ``A`` that
        looks like this:

        .. code-block:: text

            A(
                (net_b): Module(
                    (net_c): Module(
                        (conv): Conv2d(16, 33, kernel_size=(3, 3), stride=(2, 2))
                    )
                    (linear): Linear(in_features=100, out_features=200, bias=True)
                )
            )

        (The diagram shows an ``nn.Module`` ``A``. ``A`` which has a nested
        submodule ``net_b``, which itself has two submodules ``net_c``
        and ``linear``. ``net_c`` then has a submodule ``conv``.)

        To check whether or not we have the ``linear`` submodule, we
        would call ``get_submodule("net_b.linear")``. To check whether
        we have the ``conv`` submodule, we would call
        ``get_submodule("net_b.net_c.conv")``.

        The runtime of ``get_submodule`` is bounded by the degree
        of module nesting in ``target``. A query against
        ``named_modules`` achieves the same result, but it is O(N) in
        the number of transitive modules. So, for a simple check to see
        if some submodule exists, ``get_submodule`` should always be
        used.

        Args:
            target: The fully-qualified string name of the submodule
                to look for. (See above example for how to specify a
                fully-qualified string.)

        Returns:
            msgflux.nn.Module: The submodule referenced by ``target``

        Raises:
            AttributeError: If the target string references an invalid
                path or resolves to something that is not an
                ``nn.Module``
        """
        if target == "":
            return self

        atoms: List[str] = target.split(".")
        mod: Module = self

        for item in atoms:
            if not hasattr(mod, item):
                raise AttributeError(
                    mod._get_name() + " has no attribute `" + item + "`"
                )

            mod = getattr(mod, item)

            if not isinstance(mod, Module):
                raise AttributeError("`" + item + "` is not an nn.Module")

        return mod

    def set_submodule(self, target: str, module: "Module") -> None:
        """Set the submodule given by ``target`` if it exists, otherwise throw an error.

        For example, let's say you have an ``nn.Module`` ``A`` that
        looks like this:

        .. code-block:: text

            A(
                (net_b): Module(
                    (net_c): Module(
                        (conv): Conv2d(16, 33, kernel_size=(3, 3), stride=(2, 2))
                    )
                    (linear): Linear(in_features=100, out_features=200, bias=True)
                )
            )

        (The diagram shows an ``nn.Module`` ``A``. ``A`` has a nested
        submodule ``net_b``, which itself has two submodules ``net_c``
        and ``linear``. ``net_c`` then has a submodule ``conv``.)

        To overide the ``Conv2d`` with a new submodule ``Linear``, you
        would call
        ``set_submodule("net_b.net_c.conv", nn.Linear(33, 16))``.

        Args:
            target: The fully-qualified string name of the submodule
                to look for. (See above example for how to specify a
                fully-qualified string.)
            module: The module to set the submodule to.

        Raises:
            ValueError: If the target string is empty
            AttributeError: If the target string references an invalid
                path or resolves to something that is not an
                ``nn.Module``
        """
        if target == "":
            raise ValueError("Cannot set the submodule without a target name!")

        atoms: List[str] = target.split(".")
        name = atoms.pop(-1)
        mod: Module = self

        for item in atoms:
            if not hasattr(mod, item):
                raise AttributeError(
                    mod._get_name() + " has no attribute `" + item + "`"
                )

            mod = getattr(mod, item)

            # Use isinstance instead of type here to also handle subclass of nn.Module
            if not isinstance(mod, Module):
                raise AttributeError("`" + item + "` is not an nn.Module")

        setattr(mod, name, module)

    def get_parameter(self, target: str) -> "Parameter":
        """Return the parameter given by ``target``if
        it exists, otherwise throw an error.

        See the docstring for ``get_submodule`` for a more detailed
        explanation of this method's functionality as well as how to
        correctly specify ``target``.

        Args:
            target: The fully-qualified string name of the Parameter
                to look for. (See ``get_submodule`` for how to specify a
                fully-qualified string.)

        Returns:
            msgflux.nn.Parameter: The Parameter referenced by ``target``

        Raises:
            AttributeError: If the target string references an invalid
                path or resolves to something that is not an
                ``nn.Parameter``
        """
        module_path, _, param_name = target.rpartition(".")

        mod: Module = self.get_submodule(module_path)

        if not hasattr(mod, param_name):
            raise AttributeError(
                mod._get_name() + " has no attribute `" + param_name + "`"
            )

        param: Parameter = getattr(mod, param_name)

        if not isinstance(param, Parameter):
            raise AttributeError("`" + param_name + "` is not an nn.Parameter")

        return param

    def get_buffer(self, target: str) -> Any:
        """Return the buffer given by ``target`` if it exists, otherwise throw an error.

        See the docstring for ``get_submodule`` for a more detailed
        explanation of this method's functionality as well as how to
        correctly specify ``target``.

        Args:
            target: The fully-qualified string name of the buffer
                to look for. (See ``get_submodule`` for how to specify a
                fully-qualified string.)

        Returns:
            Any: The buffer referenced by ``target``

        Raises:
            AttributeError: If the target string references an invalid
                path or resolves to something that is not a
                buffer
        """
        module_path, _, buffer_name = target.rpartition(".")

        mod: Module = self.get_submodule(module_path)

        if not hasattr(mod, buffer_name):
            raise AttributeError(
                mod._get_name() + " has no attribute `" + buffer_name + "`"
            )

        buffer: Any = getattr(mod, buffer_name)

        if buffer_name not in mod._buffers:
            raise AttributeError("`" + buffer_name + "` is not a buffer")

        return buffer

    def register_forward_pre_hook(
        self,
        hook: Callable[
            [T, Tuple[Any, ...], Dict[str, Any]],
            Optional[Tuple[Any, Dict[str, Any]]],
        ],
        *,
        prepend: bool = False,
    ) -> RemovableHandle:
        r"""Register a forward pre-hook on the module.

        The hook will be called every time before :func:`forward` is invoked.


        If ``with_kwargs`` is false or not specified, the input contains only
        the positional arguments given to the module. Keyword arguments won't be
        passed to the hooks and only to the ``forward``. The hook can modify the
        input. User can either return a tuple or a single modified value in the
        hook. We will wrap the value into a tuple if a single value is returned
        (unless that value is already a tuple). The hook should have the
        following signature::

            hook(module, args) -> None or modified input

        If ``with_kwargs`` is true, the forward pre-hook will be passed the
        kwargs given to the forward function. And if the hook modifies the
        input, both the args and kwargs should be returned. The hook should have
        the following signature::

            hook(module, args, kwargs) -> None or a tuple of modified input and kwargs

        Args:
            hook (Callable): The user defined hook to be registered.
            prepend (bool): If true, the provided ``hook`` will be fired before
                all existing ``forward_pre`` hooks on this
                :class:`msgflux.nn.modules.Module`. Otherwise, the provided
                ``hook`` will be fired after all existing ``forward_pre`` hooks
                on this :class:`msgflux.nn.modules.Module`. Note that global
                ``forward_pre`` hooks registered with
                :func:`register_module_forward_pre_hook` will fire before all
                hooks registered by this method.
                Default: ``False``

        Returns:
            :class:`msgflux.utils.hooks.RemovableHandle`:
                a handle that can be used to remove the added hook by calling
                ``handle.remove()``
        """
        handle = RemovableHandle(self._forward_pre_hooks)
        self._forward_pre_hooks[handle.id] = hook
        if prepend:
            self._forward_pre_hooks.move_to_end(handle.id, last=False)
        return handle

    def _get_method_hook_bucket(
        self,
        registry: Dict[str, Dict[int, Callable]],
        method_name: str,
    ) -> OrderedDict:
        if not isinstance(method_name, str) or method_name == "":
            raise ValueError("`method_name` must be a non-empty string")
        if method_name in {"forward", "aforward"}:
            raise ValueError(
                f"`{method_name}` is reserved. Use forward hook registration APIs "
                "for module execution."
            )
        if method_name.startswith("__") and method_name.endswith("__"):
            raise ValueError("Magic methods are not supported for method hooks")

        try:
            method = super().__getattribute__(method_name)
        except AttributeError as exc:
            raise AttributeError(
                f"`{type(self).__name__}` object has no method `{method_name}`"
            ) from exc

        if isinstance(method, Module):
            raise TypeError(
                f"`{method_name}` resolves to a submodule. Register hooks on that "
                "submodule directly instead."
            )
        if not callable(method):
            raise TypeError(f"`{method_name}` is not callable")

        bucket = registry.get(method_name)
        if bucket is None:
            bucket = OrderedDict()
            registry[method_name] = bucket
        return bucket

    def register_method_pre_hook(
        self,
        method_name: str,
        hook: Callable[
            [T, Tuple[Any, ...], Dict[str, Any]],
            Optional[Tuple[Any, Dict[str, Any]]],
        ],
        *,
        prepend: bool = False,
    ) -> RemovableHandle:
        """Register a pre-hook for an arbitrary method on this module.

        The hook will be called every time the named method is invoked through
        attribute access on this module instance. The hook receives the same
        arguments as a forward pre-hook: ``hook(module, args, kwargs)`` and may
        return ``(args, kwargs)`` to modify the call.
        """
        bucket = self._get_method_hook_bucket(self._method_pre_hooks, method_name)
        handle = RemovableHandle(bucket)
        bucket[handle.id] = hook
        if prepend:
            bucket.move_to_end(handle.id, last=False)
        return handle

    def register_method_hook(
        self,
        method_name: str,
        hook: Callable[[T, tuple[Any, ...], dict[str, Any], Any], Optional[Any]],
        *,
        prepend: bool = False,
    ) -> RemovableHandle:
        """Register a post-hook for an arbitrary method on this module.

        The hook will be called every time the named method returns. The hook
        receives ``hook(module, args, kwargs, output)`` and may return a
        replacement output.
        """
        bucket = self._get_method_hook_bucket(self._method_hooks, method_name)
        handle = RemovableHandle(bucket)
        bucket[handle.id] = hook
        if prepend:
            bucket.move_to_end(handle.id, last=False)
        return handle

    def register_lifecycle_hook(
        self,
        event: str,
        hook: "Hook",
        *,
        prepend: bool = False,
    ) -> RemovableHandle:
        """Register a hook on a stable module lifecycle event."""
        if not isinstance(event, str) or not event.strip():
            raise ValueError("`event` must be a non-empty string")
        if not isinstance(hook, Hook) or not hook.is_lifecycle:
            raise TypeError("`hook` must be a lifecycle Hook")
        if hook.event != event:
            raise ValueError(
                f"Hook declares event `{hook.event}`, cannot register for `{event}`"
            )

        bucket = self._lifecycle_hooks.get(event)
        if bucket is None:
            bucket = OrderedDict()
            self._lifecycle_hooks[event] = bucket
        handle = RemovableHandle(bucket)
        bucket[handle.id] = hook
        if prepend:
            bucket.move_to_end(handle.id, last=False)
        return handle

    def _run_lifecycle_hooks(
        self,
        event: str,
        payload: Any,
        *,
        stop_when: Callable[[Any], bool] | None = None,
    ) -> Any:
        """Run lifecycle hooks in registration order.

        A non-``None`` result replaces the payload seen by later handlers.
        When ``stop_when`` accepts the current payload, remaining handlers for
        this event invocation are skipped.
        """
        current = payload
        for hook in tuple(self._lifecycle_hooks.get(event, {}).values()):
            abort_signal = self._get_lifecycle_abort_signal(current)
            if abort_signal is not None:
                abort_signal.raise_if_aborted()
            result = hook.handle(current)
            if result is not None:
                current = result
            if abort_signal is not None:
                abort_signal.raise_if_aborted()
            if stop_when is not None and stop_when(current):
                break
        return current

    async def _arun_lifecycle_hooks(
        self,
        event: str,
        payload: Any,
        *,
        stop_when: Callable[[Any], bool] | None = None,
    ) -> Any:
        """Async counterpart to :meth:`_run_lifecycle_hooks`."""
        current = payload
        for hook in tuple(self._lifecycle_hooks.get(event, {}).values()):
            abort_signal = self._get_lifecycle_abort_signal(current)
            result = await await_with_abort(hook.ahandle(current), abort_signal)
            if result is not None:
                current = result
            if stop_when is not None and stop_when(current):
                break
        return current

    @staticmethod
    def _get_lifecycle_abort_signal(payload: Any):
        """Resolve cancellation from a typed payload or the ambient execution."""
        if isinstance(payload, RunEndContext):
            return None
        scope = getattr(payload, "scope", None)
        if scope is None and hasattr(payload, "kwargs"):
            scope = getattr(payload, "kwargs", {}).get("scope")
        if scope is not None and getattr(scope, "abort_signal", None) is not None:
            return scope.abort_signal
        return get_execution_context().get("abort_signal")

    def has_lifecycle_hooks(self, event: str) -> bool:
        """Return whether at least one handler is registered for ``event``."""
        return bool(self._lifecycle_hooks.get(event))

    def _has_terminal_output_hooks(self) -> bool:
        return self.has_lifecycle_hooks("before_run_end") or self.has_lifecycle_hooks(
            "after_run_end"
        )

    def _has_output_settlement_hooks(self) -> bool:
        return self._has_terminal_output_hooks() or self.has_lifecycle_hooks(
            "transform_output"
        )

    def register_forward_hook(
        self,
        hook: Union[
            Callable[[T, tuple[Any, ...], Any], Optional[Any]],
            Callable[[T, tuple[Any, ...], dict[str, Any], Any], Optional[Any]],
        ],
        *,
        prepend: bool = False,
        always_call: bool = False,
    ) -> RemovableHandle:
        """Register a forward hook on the module.

        The hook will be called every time after :func:`forward`
        has computed an output. The hook receives both positional
        arguments (`args`), keyword arguments (`kwargs`), and the
        output of the forward call. The hook can modify `args`,
        `kwargs`, and the output. It should have the following signature::

            hook(module, args, kwargs, output) -> None, modified_output,
            or (modified_args, modified_kwargs, modified_output)

        Args:
            hook (Callable): The user defined hook to be registered.
            prepend (bool): If ``True``, the provided ``hook`` will be fired
                before all existing ``forward`` hooks on this
                :class:`msgflux.nn.modules.Module`. Otherwise, the provided
                ``hook`` will be fired after all existing ``forward`` hooks on
                this :class:`msgflux.nn.modules.Module`. Note that global
                ``forward`` hooks registered with
                :func:`register_module_forward_hook` will fire before all hooks
                registered by this method.
                Default: ``False``
            always_call (bool): If ``True`` the ``hook`` will be run regardless of
                whether an exception is raised while calling the Module.
                Default: ``False``

        Returns:
            :class:`msgflux.utils.hooks.RemovableHandle`:
                a handle that can be used to remove the added hook by calling
                ``handle.remove()``
        """
        handle = RemovableHandle(
            self._forward_hooks,
            extra_dict=[self._forward_hooks_always_called],
        )
        self._forward_hooks[handle.id] = hook
        if always_call:
            self._forward_hooks_always_called[handle.id] = True
        if prepend:
            self._forward_hooks.move_to_end(handle.id, last=False)
        return handle

    def _event_source_identity(self) -> tuple[str, str]:
        return (
            str(self.get_module_name()),
            str(getattr(self, "_event_source_type", "module")),
        )

    def _should_emit_nested_run_events(self) -> bool:
        return bool(
            _is_capturing_events()
            and getattr(self, "_emit_nested_run_events", False)
            and not _is_event_stream_root(self)
        )

    @staticmethod
    def _emit_nested_run_completion(result: Any, *, scope: Any = None) -> None:
        if isinstance(result, _SilentTurnEnd):
            emit_event(EventType.TURN_END, scope=scope)
            emit_event(
                EventType.RUN_END,
                {"outcome": "completed", "stop_reason": result.stop_reason},
                scope=scope,
            )
            return
        emit_event(
            EventType.MESSAGE_START,
            {"buffered": False},
            scope=scope,
        )
        emit_event(
            EventType.MESSAGE_END,
            {"content": result},
            scope=scope,
        )
        emit_event(EventType.TURN_END, scope=scope)
        emit_event(
            EventType.RUN_END,
            {"outcome": "completed"},
            scope=scope,
        )

    def _call_impl(self, *args, **kwargs):
        root_hub_run = bool(
            not _is_capturing_events()
            and getattr(self, "_emit_nested_run_events", False)
        )
        scope = kwargs.get("scope")
        if root_hub_run:
            prepared = self._prepare_event_stream_kwargs(dict(kwargs))
            scope = prepared.get("scope")
            if kwargs.get("scope") is not None:
                kwargs = prepared
        source_name, source_type = self._event_source_identity()
        capture = (
            _capture_events(_hub_event_sink(root_module=self))
            if root_hub_run
            else nullcontext()
        )
        root_context = execution_context(scope=scope) if root_hub_run else nullcontext()
        with root_context, capture, event_source(source_name, source_type):
            run_boundary = root_hub_run or self._should_emit_nested_run_events()
            if run_boundary:
                emit_event(EventType.RUN_START, scope=scope)
                emit_event(EventType.TURN_START, scope=scope)
            try:
                result = self._call_impl_with_hooks(*args, **kwargs)
            except BaseException as exc:
                if run_boundary:
                    emit_event(
                        _run_exception_event(exc),
                        {"error": exception_message(exc)},
                        scope=scope,
                    )
                raise
            if run_boundary:
                if self._stream_response_from_result(result) is not None:
                    self._start_detached_event_finalizer(result, scope=scope)
                else:
                    self._emit_nested_run_completion(result, scope=scope)
            else:
                release, _context = self._take_detached_event_context(result)
                if release is not None:
                    release()
            if isinstance(result, _SilentTurnEnd) and (
                run_boundary or not _is_event_stream_root(self)
            ):
                return None
            return result

    async def _afinalize_detached_event_result(
        self,
        result: ModelStreamResponse,
        *,
        scope: Any = None,
        _release: Any = None,
    ) -> Any:
        try:
            return await self._afinalize_event_result(result)
        except BaseException as exc:
            emit_event(
                _run_exception_event(exc),
                {"error": exception_message(exc)},
                scope=scope,
            )
            raise
        finally:
            if _release is not None:
                _release()

    @staticmethod
    def _install_event_finalization_future(result: Any) -> Future | None:
        stream = _stream_response_from_result(result)
        if stream is None:
            return None
        future = Future()
        stream._msgflux_event_finalization_future = future
        return future

    @staticmethod
    def _settle_event_finalization_future(
        future: Future | None,
        *,
        error: BaseException | None = None,
        output: Any = None,
    ) -> None:
        if future is None or future.done():
            return
        if isinstance(error, asyncio.CancelledError):
            future.cancel()
        elif error is not None:
            future.set_exception(error)
        else:
            future.set_result(output)

    @staticmethod
    def _event_finalizer_done(scheduler_future, settled, release) -> None:
        if scheduler_future.cancelled():
            output = None
            error = asyncio.CancelledError()
        else:
            try:
                output = scheduler_future.result()
                error = None
            except BaseException as exc:
                output = None
                error = exc
        try:
            if release is not None:
                release()
        except BaseException as exc:
            error = exc
        if error is not None:
            Module._settle_event_finalization_future(settled, error=error)
        else:
            Module._settle_event_finalization_future(settled, output=output)

    @staticmethod
    def _take_detached_event_context(result: Any):
        stream = _stream_response_from_result(result)
        if stream is None:
            return None, None
        return stream.__dict__.pop("_msgflux_detached_event_context", (None, None))

    def _start_detached_event_finalizer(
        self,
        result: ModelStreamResponse,
        *,
        scope: Any = None,
    ) -> None:
        settled = self._install_event_finalization_future(result)
        release, context = self._take_detached_event_context(result)
        if context is None:
            context = contextvars.copy_context()

        def finalize() -> Any:
            return asyncio.run(
                self._afinalize_detached_event_result(
                    result,
                    scope=scope,
                    _release=release,
                )
            )

        try:
            future = Executor.get_instance().submit(context.run, finalize)
        except BaseException as exc:
            error = exc
            if release is not None:
                try:
                    release()
                except BaseException as release_error:
                    error = release_error
            self._settle_event_finalization_future(settled, error=error)
            raise

        future.add_done_callback(
            lambda done: self._event_finalizer_done(done, settled, release)
        )

    def _call_impl_with_hooks(self, *args, **kwargs):
        if not (self._forward_hooks or self._forward_pre_hooks):
            result = self._call(*args, **kwargs)
            if isinstance(result, _SilentTurnEnd):
                return result
            return self._transform_module_output(result)

        for hook in self._forward_pre_hooks.values():
            hook_result = hook(self, args, kwargs)
            if hook_result is not None:
                if isinstance(hook_result, tuple) and len(hook_result) == 2:
                    args, kwargs = hook_result
                else:
                    raise RuntimeError(
                        "forward pre-hook must return None or a tuple of (args, kwargs)"
                    )

        result = self._call(*args, **kwargs)
        silent_result = result if isinstance(result, _SilentTurnEnd) else None
        if silent_result is not None:
            result = None

        for hook in self._forward_hooks.values():
            hook_result = hook(self, args, kwargs, result)
            if hook_result is not None:
                result = hook_result

        if silent_result is not None:
            return silent_result
        return self._transform_module_output(result)

    def _transform_module_output(self, output: Any) -> Any:
        """Apply presentation-only output hooks to a settled result."""
        if self._stream_response_from_result(output) is not None:
            return output
        return self._run_lifecycle_hooks("transform_output", output)

    def _call_method_impl(
        self,
        method_name: str,
        method: Callable[..., Any],
        *args,
        **kwargs,
    ) -> Any:
        pre_hooks = self._method_pre_hooks.get(method_name)
        post_hooks = self._method_hooks.get(method_name)

        if not (pre_hooks or post_hooks):
            return method(*args, **kwargs)

        if pre_hooks:
            for hook in pre_hooks.values():
                hook_result = hook(self, args, kwargs)
                if hook_result is not None:
                    if isinstance(hook_result, tuple) and len(hook_result) == 2:
                        args, kwargs = hook_result
                    else:
                        raise RuntimeError(
                            "method pre-hook must return None or a tuple of "
                            "(args, kwargs)"
                        )

        result = method(*args, **kwargs)

        if post_hooks:
            for hook in post_hooks.values():
                hook_result = hook(self, args, kwargs, result)
                if hook_result is not None:
                    result = hook_result

        return result

    def _execute_with_span(
        self, module_name_title: str, module_type: str, *args, **kwargs
    ):
        """Execute forward with module span context.

        This method can be overridden by subclasses to customize span creation
        without rewriting the entire _call method.

        Args:
            module_name_title: Module name in title format
            module_type: Module type (agent, tool, etc.)
            *args: Arguments to pass to forward
            **kwargs: Keyword arguments to pass to forward

        Returns:
            Module output from forward method
        """
        with active_span(Spans.init_module(module_name_title)) as span:
            try:
                MsgTraceAttributes.set_module_name(module_name_title)
                MsgTraceAttributes.set_module_type(module_type)
                result = self.forward(*args, **kwargs)
                span.set_status(Status(StatusCode.OK))
                return result
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    def _call(self, *args, **kwargs):
        module_name = self.get_module_name()
        module_name_title = convert_camel_snake_to_title(module_name)
        module_type = self._get_name().lower()  # Agent, Transcriber, etc.

        encoded_state_dict = None
        if envs.telemetry_capture_state_dict:
            state_dict = self.state_dict()
            encoded_state_dict = msgspec.json.encode(state_dict)

        # Trace capture
        current_span = trace.get_current_span()
        # If there is no active span or it is not recording, this is the root module
        if current_span is None or not current_span.is_recording():
            with active_span(Spans.init_flow(module_name_title)) as span:
                try:
                    MsgTraceAttributes.set_module_name(module_name_title)
                    MsgTraceAttributes.set_module_type(module_type)
                    if envs.telemetry_capture_state_dict and encoded_state_dict:
                        MsgTraceAttributes.set_custom(
                            "module.state_dict", encoded_state_dict
                        )
                    module_output = self.forward(*args, **kwargs)
                    span.set_status(Status(StatusCode.OK))
                    return module_output
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise
        else:
            return self._execute_with_span(
                module_name_title, module_type, *args, **kwargs
            )

    @staticmethod
    async def _adispatch_hook(hook, *args):
        """Dispatch a hook call asynchronously."""
        if hasattr(hook, "acall"):
            return await hook.acall(*args)
        elif inspect.iscoroutinefunction(hook):
            return await hook(*args)
        else:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, functools.partial(hook, *args))

    def _start_async_detached_event_finalizer(self, result, *, scope):
        settled = self._install_event_finalization_future(result)
        release, context = self._take_detached_event_context(result)
        finalize_coro = self._afinalize_detached_event_result(
            result,
            scope=scope,
            _release=release,
        )
        try:
            task = asyncio.create_task(finalize_coro, context=context)
        except BaseException as exc:
            finalize_coro.close()
            error = exc
            if release is not None:
                try:
                    release()
                except BaseException as release_error:
                    error = release_error
            self._settle_event_finalization_future(settled, error=error)
            raise

        task.add_done_callback(
            lambda done: self._event_finalizer_done(done, settled, release)
        )
        _track_event_task(task)

    async def _acall_impl(self, *args, **kwargs):
        root_hub_run = bool(
            not _is_capturing_events()
            and getattr(self, "_emit_nested_run_events", False)
        )
        scope = kwargs.get("scope")
        if root_hub_run:
            prepared = self._prepare_event_stream_kwargs(dict(kwargs))
            scope = prepared.get("scope")
            if kwargs.get("scope") is not None:
                kwargs = prepared
        source_name, source_type = self._event_source_identity()
        capture = (
            _capture_events(_hub_event_sink(root_module=self))
            if root_hub_run
            else nullcontext()
        )
        root_context = execution_context(scope=scope) if root_hub_run else nullcontext()
        with root_context, capture, event_source(source_name, source_type):
            run_boundary = root_hub_run or self._should_emit_nested_run_events()
            if run_boundary:
                emit_event(EventType.RUN_START, scope=scope)
                emit_event(EventType.TURN_START, scope=scope)
            try:
                result = await self._acall_impl_with_hooks(*args, **kwargs)
            except BaseException as exc:
                if run_boundary:
                    emit_event(
                        _run_exception_event(exc),
                        {"error": exception_message(exc)},
                        scope=scope,
                    )
                raise
            if run_boundary:
                if self._stream_response_from_result(result) is not None:
                    self._start_async_detached_event_finalizer(result, scope=scope)
                else:
                    self._emit_nested_run_completion(result, scope=scope)
            else:
                release, _context = self._take_detached_event_context(result)
                if release is not None:
                    release()
            if isinstance(result, _SilentTurnEnd) and (
                run_boundary or not _is_event_stream_root(self)
            ):
                return None
            return result

    async def _acall_impl_with_hooks(self, *args, **kwargs):
        if not (self._forward_hooks or self._forward_pre_hooks):
            result = await self._acall(*args, **kwargs)
            if isinstance(result, _SilentTurnEnd):
                return result
            return await self._atransform_module_output(result)

        # Execute forward pre-hooks (sync or async)
        for hook in self._forward_pre_hooks.values():
            hook_result = await self._adispatch_hook(hook, self, args, kwargs)

            if hook_result is not None:
                if isinstance(hook_result, tuple) and len(hook_result) == 2:
                    args, kwargs = hook_result
                else:
                    raise RuntimeError(
                        "forward pre-hook must return None or a tuple of (args, kwargs)"
                    )

        result = await self._acall(*args, **kwargs)
        silent_result = result if isinstance(result, _SilentTurnEnd) else None
        if silent_result is not None:
            result = None

        # Execute forward hooks (sync or async)
        for hook in self._forward_hooks.values():
            hook_result = await self._adispatch_hook(hook, self, args, kwargs, result)

            if hook_result is not None:
                result = hook_result

        if silent_result is not None:
            return silent_result
        return await self._atransform_module_output(result)

    async def _atransform_module_output(self, output: Any) -> Any:
        """Async counterpart to :meth:`_transform_module_output`."""
        if self._stream_response_from_result(output) is not None:
            return output
        return await self._arun_lifecycle_hooks("transform_output", output)

    async def _acall_method_impl(
        self,
        method_name: str,
        method: Callable[..., Any],
        *args,
        **kwargs,
    ) -> Any:
        pre_hooks = self._method_pre_hooks.get(method_name)
        post_hooks = self._method_hooks.get(method_name)

        if not (pre_hooks or post_hooks):
            return await method(*args, **kwargs)

        if pre_hooks:
            for hook in pre_hooks.values():
                hook_result = await self._adispatch_hook(hook, self, args, kwargs)
                if hook_result is not None:
                    if isinstance(hook_result, tuple) and len(hook_result) == 2:
                        args, kwargs = hook_result
                    else:
                        raise RuntimeError(
                            "method pre-hook must return None or a tuple of "
                            "(args, kwargs)"
                        )

        result = await method(*args, **kwargs)

        if post_hooks:
            for hook in post_hooks.values():
                hook_result = await self._adispatch_hook(
                    hook, self, args, kwargs, result
                )
                if hook_result is not None:
                    result = hook_result

        return result

    async def _aexecute_with_span(
        self, module_name_title: str, module_type: str, *args, **kwargs
    ):
        """Execute aforward with module span context asynchronously.

        This method can be overridden by subclasses to customize span creation
        without rewriting the entire _acall method.

        Args:
            module_name_title: Module name in title format
            module_type: Module type (agent, tool, etc.)
            *args: Arguments to pass to aforward
            **kwargs: Keyword arguments to pass to aforward

        Returns:
            Module output from aforward method
        """
        async with aactive_span(Spans.ainit_module(module_name_title)) as span:
            try:
                MsgTraceAttributes.set_module_name(module_name_title)
                MsgTraceAttributes.set_module_type(module_type)
                result = await self.aforward(*args, **kwargs)
                span.set_status(Status(StatusCode.OK))
                return result
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    async def _acall(self, *args, **kwargs):
        module_name = self.get_module_name()
        module_name_title = convert_camel_snake_to_title(module_name)
        module_type = self._get_name().lower()  # Agent, Transcriber, etc.

        encoded_state_dict = None
        if envs.telemetry_capture_state_dict:
            state_dict = self.state_dict()
            encoded_state_dict = msgspec.json.encode(state_dict)

        # Trace capture
        current_span = trace.get_current_span()
        # If there is no active span or it is not recording, this is the root module
        if current_span is None or not current_span.is_recording():
            async with aactive_span(Spans.ainit_flow(module_name_title)) as span:
                try:
                    MsgTraceAttributes.set_module_name(module_name_title)
                    MsgTraceAttributes.set_module_type(module_type)
                    if envs.telemetry_capture_state_dict and encoded_state_dict:
                        MsgTraceAttributes.set_custom(
                            "module.state_dict", encoded_state_dict
                        )
                    module_output = await self.aforward(*args, **kwargs)
                    span.set_status(Status(StatusCode.OK))
                    return module_output
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise
        else:
            return await self._aexecute_with_span(
                module_name_title, module_type, *args, **kwargs
            )

    __call__: Callable[..., Any] = _call_impl

    async def acall(self, *args, **kwargs):
        """Async interface using aforward.

        If aforward is not implemented, falls back to running __call__ in executor.
        """
        # Check if aforward is implemented by comparing with the unimplemented version
        if type(self).aforward is _aforward_unimplemented:
            loop = asyncio.get_event_loop()
            executor = Executor.get_instance()
            return await loop.run_in_executor(
                executor, lambda: self.__call__(*args, **kwargs)
            )
        else:
            # Use native async implementation
            return await self._acall_impl(*args, **kwargs)

    def _prepare_event_stream_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare execution kwargs for an event-stream-owned call."""
        return kwargs

    def _event_stream_execution_context(self, _kwargs: Dict[str, Any]):
        """Return optional module-specific context kept through stream finalization."""
        return nullcontext()

    @staticmethod
    def _stream_response_from_result(result: Any) -> ModelStreamResponse | None:
        """Find a model stream wrapped by a presentation response envelope."""
        return _stream_response_from_result(result)

    @staticmethod
    def _incremental_output_transformer(module: Any):
        extensions = getattr(module, "extensions", None)
        if extensions is None:
            return None
        factories = []
        for extension in extensions.values():
            visible = getattr(module, "_extension_is_visible", lambda _name: True)
            if not visible(extension.name):
                continue
            factory = getattr(extension, "create_output_transformer", None)
            if callable(factory):
                factories.append(factory)
        if len(factories) != 1:
            return None
        if len(module._lifecycle_hooks.get("transform_output", {})) != 1:
            return None
        return factories[0]()

    @staticmethod
    async def _aconsume_event_response(
        response: ModelStreamResponse,
        *,
        emit_content: bool = True,
        output_transformer: Any = None,
    ) -> None:
        event_stream = response.consume_events(_execution=True)
        primary_error = None
        try:
            async for event in event_stream:
                Module._emit_stream_event(
                    event,
                    emit_content=emit_content,
                    output_transformer=output_transformer,
                )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            await Module._afinalize_event_consumer(
                response, event_stream, primary_error
            )

    @staticmethod
    def _emit_stream_event(event, *, emit_content, output_transformer) -> None:
        if event.type == "output.delta" and emit_content:
            delta = event.data
            if output_transformer is not None and isinstance(delta, str):
                delta = output_transformer.feed(delta)
            if delta:
                data = {"delta": delta}
                if event.message_id is not None:
                    data["message_id"] = event.message_id
                emit_event(EventType.MESSAGE_DELTA, data)
        elif event.type in {"tool.start", "tool.update", "tool.end", "tools.updated"}:
            emit_event(event.type, event.data)
        elif event.type == "output.classified":
            if event.data["phase"] == "commentary":
                emit_event(EventType.MESSAGE_END, event.data)
        elif event.type in {
            "reasoning.delta",
            "commentary.delta",
            "reasoning_summary.delta",
        }:
            emit_event(event.type, {"delta": event.data})
        elif (
            event.type in {"message.end", "message.start"}
            and emit_content
            and output_transformer is None
        ):
            boundary_type = (
                EventType.MESSAGE_END
                if event.type == "message.end"
                else EventType.MESSAGE_START
            )
            emit_event(boundary_type, event.data)

    @staticmethod
    async def _afinalize_event_consumer(response, event_stream, primary_error) -> None:
        try:
            try:
                await Module._aclose_event_stream(response, event_stream, primary_error)
            finally:
                if not response._is_finalized():
                    # Keep the consumer's primary failure on the response so a
                    # direct content consumer observes it instead of a normal
                    # end-of-stream (and so finalizer failures group with it).
                    response.finish(error=primary_error, status="interrupted")
                    await response._await_pending_finalizers(primary_error)
        finally:
            response._run_consumer_finalizers()

    @staticmethod
    async def _aclose_event_stream(response, event_stream, primary_error) -> None:
        try:
            await event_stream.aclose()
        except Exception as finalizer_error:
            if primary_error is None:
                raise
            combined_error = response._combine_finalizer_error(
                primary_error, finalizer_error
            )
            if combined_error is finalizer_error:
                raise
            raise combined_error from finalizer_error

    async def _afinalize_event_result(self, result: Any) -> Any:
        if isinstance(result, _SilentTurnEnd):
            self._emit_nested_run_completion(result)
            return None
        stream_response = self._stream_response_from_result(result)
        terminal_transform = self._has_terminal_output_hooks()
        output_transformer = (
            self._incremental_output_transformer(self)
            if stream_response is not None and not terminal_transform
            else None
        )
        buffered = stream_response is not None and (
            terminal_transform
            or (
                self.has_lifecycle_hooks("transform_output")
                and output_transformer is None
            )
        )
        if stream_response is None or stream_response._live_message_id is None:
            emit_event(EventType.MESSAGE_START, {"buffered": buffered})
        if stream_response is not None:
            await self._aconsume_event_response(
                stream_response,
                emit_content=not buffered,
                output_transformer=output_transformer,
            )
            if output_transformer is not None:
                tail = output_transformer.finish()
                if tail:
                    emit_event(EventType.MESSAGE_DELTA, {"delta": tail})
            output = getattr(stream_response, "_settled_output", stream_response.data)
            output = await self._atransform_module_output(output)
            if result is not stream_response and isinstance(result, dict):
                # Preserve the caller's stream handle. A direct Agent call can
                # share this envelope with the detached event finalizer, and
                # replacing its ``response`` would race against token consumers.
                presented = copy.copy(result)
                presented["response"] = output
                output = presented
        else:
            output = result
        emit_event(
            EventType.MESSAGE_END,
            stream_response._message_end_payload(output, include_continuations=True)
            if stream_response is not None
            else {"content": output},
        )
        silent_reason = getattr(stream_response, "_silent_completion_reason", None)
        if silent_reason is not None:
            self._emit_nested_run_completion(_SilentTurnEnd(silent_reason))
            return None
        emit_event(EventType.TURN_END)
        outcome = (
            stream_response._final_status
            if stream_response is not None
            else "completed"
        )
        emit_event(EventType.RUN_END, {"outcome": outcome})
        return output

    async def stream_events(
        self,
        *args,
        event_buffer_limit: int | None = None,
        **kwargs,
    ) -> AsyncGenerator[ExecutionEvent, None]:
        """Run the module and asynchronously yield execution events."""
        channel = _AsyncEventChannel(
            root_module=self, event_buffer_limit=event_buffer_limit
        )
        error: BaseException | None = None
        stream_kwargs = self._prepare_event_stream_kwargs(dict(kwargs))
        scope = stream_kwargs.get("scope")
        source_name, source_type = self._event_source_identity()

        async def run() -> None:
            nonlocal error
            try:
                with (
                    _capture_events(channel.sink),
                    execution_context(scope=scope),
                    event_source(source_name, source_type),
                    self._event_stream_execution_context(stream_kwargs),
                ):
                    emit_event(EventType.RUN_START)
                    emit_event(EventType.TURN_START)
                    result = await self.acall(*args, **stream_kwargs)
                    await self._afinalize_event_result(result)
            except BaseException as exc:
                error = exc
                with (
                    _capture_events(channel.sink),
                    event_source(source_name, source_type),
                ):
                    emit_event(
                        _run_exception_event(exc),
                        {"error": exception_message(exc)},
                        scope=scope,
                    )
            finally:
                channel.close()

        task = asyncio.create_task(run())
        try:
            while True:
                event = await channel.get()
                if event is None:
                    break
                yield event
            await task
        finally:
            if not task.done():
                if scope is not None and scope.abort_signal is not None:
                    scope.abort_signal.abort("event stream consumer closed")
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if error is not None:
            raise error

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_compiled_system_template", None)
        return state

    def __setstate__(self, state: Dict[str, Any]):
        self.__dict__.update(state)

        # Support loading old checkpoints that don't have the following attrs:
        if "_forward_pre_hooks" not in self.__dict__:
            self._forward_pre_hooks = OrderedDict()
        if "_forward_hooks_always_called" not in self.__dict__:
            self._forward_hooks_always_called = OrderedDict()
        if "_method_pre_hooks" not in self.__dict__:
            self._method_pre_hooks = {}
        if "_method_hooks" not in self.__dict__:
            self._method_hooks = {}
        self.__dict__.setdefault("_lifecycle_hooks", {})
        if "_state_dict_hooks" not in self.__dict__:
            self._state_dict_hooks = OrderedDict()
        if "_state_dict_pre_hooks" not in self.__dict__:
            self._state_dict_pre_hooks = OrderedDict()
        if "_load_state_dict_pre_hooks" not in self.__dict__:
            self._load_state_dict_pre_hooks = OrderedDict()
        if "_load_state_dict_post_hooks" not in self.__dict__:
            self._load_state_dict_post_hooks = OrderedDict()
        if "_non_persistent_buffers_set" not in self.__dict__:
            self._non_persistent_buffers_set = set()

    def _wrap_bound_hooked_method(self, name: str, method: Callable[..., Any]) -> Any:
        target = method.__func__

        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_method_wrapper(this, *args, **kwargs):
                return await this._acall_method_impl(name, method, *args, **kwargs)

            return MethodType(async_method_wrapper, self)

        @functools.wraps(target)
        def method_wrapper(this, *args, **kwargs):
            return this._call_method_impl(name, method, *args, **kwargs)

        return MethodType(method_wrapper, self)

    def _wrap_callable_hooked_method(self, name: str, attr: Callable[..., Any]) -> Any:
        if inspect.iscoroutinefunction(attr):

            @functools.wraps(attr)
            async def async_wrapper(*args, **kwargs):
                return await self._acall_method_impl(name, attr, *args, **kwargs)

            return async_wrapper

        @functools.wraps(attr)
        def wrapper(*args, **kwargs):
            return self._call_method_impl(name, attr, *args, **kwargs)

        return wrapper

    def __getattribute__(self, name: str) -> Union[Any, "Module"]:
        if name.startswith("_"):
            attr = super().__getattribute__(name)
            if not callable(attr):
                return attr
            state = super().__getattribute__("__dict__")
        else:
            # Registered values take priority over class attributes. Registries
            # may be absent while constructing or restoring a module.
            state = super().__getattribute__("__dict__")
            for key in ("_parameters", "_buffers", "_modules"):
                registry = state.get(key)
                if registry is not None and name in registry:
                    return registry[name]
            attr = super().__getattribute__(name)
            if not callable(attr):
                return attr

        # Resolve a wrapper only for an active hook on this particular method.
        pre_hooks = state.get("_method_pre_hooks")
        post_hooks = state.get("_method_hooks")
        if not (
            (pre_hooks and pre_hooks.get(name)) or (post_hooks and post_hooks.get(name))
        ):
            return attr
        if isinstance(attr, Module):
            return attr
        if inspect.ismethod(attr):
            return self._wrap_bound_hooked_method(name, attr)
        return self._wrap_callable_hooked_method(name, attr)

    def __getattr__(self, name: str) -> Union[Any, "Module"]:
        # This is now only called when attribute truly doesn't exist
        # (after __getattribute__ doesn't find it)
        raise AttributeError(
            f"`{type(self).__name__}` object has no attribute `{name}`"
        )

    def __setattr__(self, name: str, value: Union[Any, "Module"]) -> None:  # noqa: C901
        def remove_from(*dicts_or_sets):
            for d in dicts_or_sets:
                if name in d:
                    if isinstance(d, dict):
                        del d[name]
                    else:
                        d.discard(name)

        params = self.__dict__.get("_parameters")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError(
                    "cannot assign parameters before Module.__init__() call"
                )
            remove_from(
                self.__dict__,
                self._buffers,
                self._modules,
                self._non_persistent_buffers_set,
            )
            self.register_parameter(name, value)
        elif params is not None and name in params:
            if value is not None:
                raise TypeError(
                    f"cannot assign '{type(value)}' as parameter '{name}' "
                    "(msgflux.nn.Parameter or None expected)"
                )
            self.register_parameter(name, value)
        else:
            modules = self.__dict__.get("_modules")
            if isinstance(value, Module):
                if modules is None:
                    raise AttributeError(
                        "cannot assign module before Module.__init__() call"
                    )
                remove_from(
                    self.__dict__,
                    self._parameters,
                    self._buffers,
                    self._non_persistent_buffers_set,
                )
                for hook in _global_module_registration_hooks.values():
                    output = hook(self, name, value)
                    if output is not None:
                        value = output
                modules[name] = value
            elif modules is not None and name in modules:
                if value is not None:
                    raise TypeError(
                        f"cannot assign `{type(value)}` as child module `{name}` "
                        "(msgflux.nn.Module or None expected)"
                    )
                for hook in _global_module_registration_hooks.values():
                    output = hook(self, name, value)
                    if output is not None:
                        value = output
                modules[name] = value
            else:
                super().__setattr__(name, value)

    def __delattr__(self, name: str):
        if name in self._parameters:
            del self._parameters[name]
        elif name in self._buffers:
            del self._buffers[name]
            self._non_persistent_buffers_set.discard(name)
        elif name in self._modules:
            del self._modules[name]
        else:
            super().__delattr__(name)

    def _register_state_dict_hook(self, hook: Callable):
        """Register a post-hook for the :meth:`~msgflux.nn.Module.state_dict` method.

        It should have the following signature::
            hook(module, state_dict, prefix, local_metadata) -> None or state_dict

        The registered hooks can modify the ``state_dict`` inplace or return a new one.
        If a new ``state_dict`` is returned, it will only be respected if it is the root
        module that :meth:`~nn.Module.state_dict` is called from.
        """
        if getattr(hook, "_from_public_api", False):
            raise RuntimeError(
                "Cannot register the same function as the state dict post"
                "hook that was previously registered via "
                "register_state_dict_post_hook"
            )
        handle = RemovableHandle(self._state_dict_hooks)
        self._state_dict_hooks[handle.id] = hook
        return handle

    def register_state_dict_post_hook(self, hook: Callable):
        """Register a post-hook for the :meth:`~msgflux.nn.Module.state_dict` method.

        It should have the following signature::
            hook(module, state_dict, prefix, local_metadata) -> None

        The registered hooks can modify the ``state_dict`` inplace.
        """
        hook._from_public_api = True
        handle = RemovableHandle(self._state_dict_hooks)
        self._state_dict_hooks[handle.id] = hook
        return handle

    def register_state_dict_pre_hook(self, hook: Callable):
        """Register a pre-hook for the :meth:`~msgflux.nn.Module.state_dict`
        method.

        It should have the following signature::
            hook(module, prefix, keep_vars) -> None

        The registered hooks can be used to perform pre-processing
        before the ``state_dict`` call is made.
        """
        handle = RemovableHandle(self._state_dict_pre_hooks)
        self._state_dict_pre_hooks[handle.id] = hook
        return handle

    def _get_serializable_value(self, obj: object):
        """Get serializable value from an object."""
        if is_builtin_type(obj):
            return obj
        elif is_subclass_of(obj, msgspec.Struct):
            return msgspec.json.schema(obj)
        elif hasattr(obj, "serialize"):
            return obj.serialize()
        else:
            return None  # Fallback

    def _save_to_state_dict(self, destination: str, prefix: str):
        """Save parameters and buffers to state dict."""
        # Save parameters (only the data string)
        for name, param in self._parameters.items():
            if param is not None:
                destination[prefix + name] = param.data

        # Save buffers (handle different data types)
        for name, buf in self._buffers.items():
            destination[prefix + name] = self._get_serializable_value(buf)

    def state_dict(
        self, destination: Optional[Dict[str, Any]] = None, prefix: Optional[str] = ""
    ):
        """Returns a dictionary containing module's state.

        Args:
            destination:
                If provided, the state will be updated into
                the given dict. Default: None
            prefix:
                Prefix added to parameter and buffer names.
                Default: ""
        """
        if destination is None:
            destination = {}

        # Save current module's state
        self._save_to_state_dict(destination, prefix)

        # Save states from child modules
        for name, module in self._modules.items():
            if module is not None:
                module.state_dict(destination=destination, prefix=prefix + name + ".")

        return destination

    def _register_load_state_dict_pre_hook(
        self, hook: Callable, *, with_module: Optional[bool] = False
    ):
        """See :meth:`~msgflux.nn.Module.register_load_state_dict_pre_hook` for details.

        A subtle difference is that if ``with_module`` is set to ``False``, then the
        hook will not take the ``module`` as the first argument whereas
        :meth:`~msgflux.nn.Module.register_load_state_dict_pre_hook` always takes the
        ``module`` as the first argument.

        Args:
            hook (Callable): Callable hook that will be invoked before
                loading the state dict.
            with_module (bool, optional): Whether or not to pass the module
                instance to the hook as the first parameter.
        """
        handle = RemovableHandle(self._load_state_dict_pre_hooks)
        self._load_state_dict_pre_hooks[handle.id] = _WrappedHook(
            hook, self if with_module else None
        )
        return handle

    def register_load_state_dict_pre_hook(self, hook: Callable):
        """Register a pre-hook to be run before module's
        :meth:`~nn.Module.load_state_dict` is called.

        It should have the following signature::
            hook(module, state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs) -> None  # noqa: B950

        Args:
            hook:
                Callable hook that will be invoked before
                loading the state dict.
        """
        return self._register_load_state_dict_pre_hook(hook, with_module=True)

    def register_load_state_dict_post_hook(self, hook: Callable):
        """Register a post-hook to be run after module's
        :meth:`~nn.Module.load_state_dict` is called.

        It should have the following signature::
            hook(module, incompatible_keys) -> None

        The ``module`` argument is the current module that this hook is registered
        on, and the ``incompatible_keys`` argument is a ``NamedTuple`` consisting
        of attributes ``missing_keys`` and ``unexpected_keys``. ``missing_keys``
        is a ``list`` of ``str`` containing the missing keys and
        ``unexpected_keys`` is a ``list`` of ``str`` containing the unexpected keys.

        The given incompatible_keys can be modified inplace if needed.

        Note that the checks performed when calling :func:`load_state_dict` with
        ``strict=True`` are affected by modifications the hook makes to
        ``missing_keys`` or ``unexpected_keys``, as expected. Additions to either
        set of keys will result in an error being thrown when ``strict=True``, and
        clearing out both missing and unexpected keys will avoid an error.

        Returns:
            :class:`msgflux.utils.hooks.RemovableHandle`:
                a handle that can be used to remove the added hook by calling
                ``handle.remove()``
        """
        handle = RemovableHandle(self._load_state_dict_post_hooks)
        self._load_state_dict_post_hooks[handle.id] = hook
        return handle

    def _load_from_state_dict(  # noqa: C901
        self, state_dict: Dict[str, Any], prefix: Optional[str] = ""
    ) -> None:
        """Loads the module state from a state dict.

        Args:
            state_dict: Dictionary containing the state
            prefix: Prefix used for parameter/buffer names
        """
        # Load parameters
        for name, param in self._parameters.items():
            if param is not None:
                key = prefix + name
                if key in state_dict:
                    self._parameters[name].copy_to_data(state_dict[key])

        # Load buffers
        for name, _ in self._buffers.items():
            key = prefix + name
            if key in state_dict:
                data = state_dict[key]
                # Check if it is a msgflux serializable class
                if isinstance(data, dict) and "msgflux_type" in data:
                    msgflux_type = data["msgflux_type"]
                    if (
                        msgflux_type in MSGFLUX_DESERIALIZABLE_CLS
                        or msgflux_type == "generation_schema"
                    ):
                        # TODO not recreate if same type
                        self._buffers[name] = _deserialize_msgflux_value(data)
                else:  # Otherwise, load the value directly
                    self._buffers[name] = data

        # Load submodules recursively
        for name, module in self._modules.items():
            if module is not None:
                module_prefix = prefix + name + "."
                module_dict = {
                    k.replace(module_prefix, ""): v
                    for k, v in state_dict.items()
                    if k.startswith(module_prefix)
                }
                if module_dict:
                    module._load_from_state_dict(module_dict)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Loads the state of the module and its submodules.

        Args:
            state_dict: Dictionary containing the complete state
        """
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"`state_dict` to be dict, given {type(state_dict).__name__}"
            )

        self._load_from_state_dict(state_dict)

    def _named_members(  # ok?
        self,
        get_members_fn,
        prefix: Optional[str] = "",
        *,
        recurse: Optional[bool] = True,
        remove_duplicate: Optional[bool] = True,
    ):
        """Help yield various names + members of modules."""
        memo = set()
        modules = (
            self.named_modules(prefix=prefix, remove_duplicate=remove_duplicate)
            if recurse
            else [(prefix, self)]
        )
        for module_prefix, module in modules:
            members = get_members_fn(module)
            for k, v in members:
                if v is None or v in memo:
                    continue
                if remove_duplicate:
                    memo.add(v)
                name = module_prefix + ("." if module_prefix else "") + k
                yield name, v

    def parameters(self, *, recurse: Optional[bool] = True) -> Iterator[Parameter]:
        """Return an iterator over module parameters.

        This is typically passed to an optimizer.

        Args:
            recurse: If True, then yields parameters of this module
                and all submodules. Otherwise, yields only parameters that
                are direct members of this module.

        Returns:
            Parameter: module parameter

        !!! example
            ```python
            for param in model.parameters():
                print(param.data, param.spec)
            ```
        """
        for _name, param in self.named_parameters(recurse=recurse):
            yield param

    def named_parameters(
        self, prefix: str = "", *, recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, Parameter]]:
        """Return an iterator over module parameters, yielding both the name of the
            parameter as well as the parameter itself.

        Args:
            prefix (str): prefix to prepend to all parameter names.
            recurse (bool): if True, then yields parameters of this module
                and all submodules. Otherwise, yields only parameters that
                are direct members of this module.
            remove_duplicate (bool, optional): whether to remove the duplicated
                parameters in the result. Defaults to True.

        Yields:
            (str, Parameter): Tuple containing the name and parameter

        !!! example
            ```python
            for name, param in model.named_parameters():
                print(name, param.data)
            ```
        """
        gen = self._named_members(
            lambda module: module._parameters.items(),
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )
        yield from gen

    def buffers(self, *, recurse: Optional[bool] = True) -> Iterator[Any]:
        """Return an iterator over module buffers.

        Args:
            recurse (bool): if True, then yields buffers of this module
                and all submodules. Otherwise, yields only buffers that
                are direct members of this module.

        Yields:
            Any: module buffer

        !!! example
            ```python
            for buf in model.buffers():
                print(type(buf), buf)
            ```
        """
        for _, buf in self.named_buffers(recurse=recurse):
            yield buf

    def named_buffers(
        self,
        prefix: Optional[str] = "",
        *,
        recurse: Optional[bool] = True,
        remove_duplicate: Optional[bool] = True,
    ) -> Iterator[Tuple[str, Any]]:
        """Return an iterator over module buffers, yielding both the name of the
            buffer as well as the buffer itself.

        Args:
            prefix:
                Prefix to prepend to all buffer names.
            recurse:
                If True, then yields buffers of this module
                and all submodules. Otherwise, yields only buffers that
                are direct members of this module. Defaults to True.
            remove_duplicate:
                Whether to remove the duplicated buffers in the result.
                Defaults to True.

        Yields:
            Tuple containing the name and buffer

        !!! example
            ```python
            for name, buf in model.named_buffers():
                print(name, type(buf))
            ```
        """
        gen = self._named_members(
            lambda module: module._buffers.items(),
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )
        yield from gen

    def children(self) -> Iterator["Module"]:
        """Return an iterator over immediate children modules.

        Yields:
            Module: a child module
        """
        for _, module in self.named_children():
            yield module

    def named_children(self) -> Iterator[Tuple[str, "Module"]]:
        """Return an iterator over immediate children modules, yielding
            both the name of the module as well as the module itself.

        Yields:
            (str, Module): Tuple containing a name and child module

        Example::

            >>> # xdoctest: +SKIP("undefined vars")
            >>> for name, module in model.named_children():
            >>>     if name in ['conv4', 'conv5']:
            >>>         print(module)

        """
        memo = set()
        for name, module in self._modules.items():
            if module is not None and module not in memo:
                memo.add(module)
                yield name, module

    def modules(self) -> Iterator["Module"]:
        """Return an iterator over all modules in the network.

        Yields:
            Module: a module in the network

        Note:
            Duplicate modules are returned only once. In the following
            example, ``lm`` will be returned only once.

        !!! example
            ```python
            lm = LM("gpt-4o-mini")
            pipeline = Sequential(lm, lm)
            for idx, m in enumerate(pipeline.modules()):
                print(idx, '->', m)
            ```
        """
        for _, module in self.named_modules():
            yield module

    def named_modules(
        self,
        memo: Optional[Set["Module"]] = None,
        prefix: Optional[str] = "",
        *,
        remove_duplicate: Optional[bool] = True,
    ) -> Iterator[Tuple[str, "Module"]]:
        """Return an iterator over all modules in the network, yielding
        both the name of the module as well as the module itself.

        Args:
            memo:
                A memo to store the set of modules already added to the result.
            prefix:
                A prefix that will be added to the name of the module.
            remove_duplicate:
                Whether to remove the duplicated module instances in the result
                or not.

        Yields:
            Tuple of name and module

        Note:
            Duplicate modules are returned only once. In the following
            example, ``l`` will be returned only once.
        """
        if memo is None:
            memo = set()
        if self not in memo:
            if remove_duplicate:
                memo.add(self)
            yield prefix, self
            for name, module in self._modules.items():
                if module is None:
                    continue
                submodule_prefix = prefix + ("." if prefix else "") + name
                yield from module.named_modules(
                    memo, submodule_prefix, remove_duplicate=remove_duplicate
                )

    def train(self: T, *, mode: Optional[bool] = True) -> T:
        """Set the module in training mode.

        This has an effect only on certain modules. See the documentation of
        particular modules for details of their behaviors in training/evaluation
        mode.

        Args:
            mode:
                Whether to set training mode (``True``) or evaluation
                mode (``False``). Default: ``True``.

        Returns:
            Self.
        """
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        for module in self.children():
            module.train(mode=mode)
        return self

    def eval(self: T) -> T:
        """Set the module in evaluation mode.

        This has an effect only on certain modules. See the documentation of
        particular modules for details of their behaviors in training/evaluation
        mode, i.e. whether they are affected.

        This is equivalent with :meth:`self.train(False) <msgflux.nn.Module.train>`.

        See :ref:`locally-disable-grad-doc` for a comparison between
        `.eval()` and several similar mechanisms that may be confused with it.

        Returns:
            Self.
        """
        return self.train(mode=False)

    def requires_grad_(self: T, *, requires_pgrad: Optional[bool] = True) -> T:
        """Change if autograd should record operations on parameters in this module.

        This method sets the parameters' :attr:`requires_grad` attributes
        in-place.

        This method is helpful for freezing part of the module for finetuning
        or training parts of a model individually (e.g., GAN training).

        See :ref:`locally-disable-grad-doc` for a comparison between
        `.requires_grad_()` and several similar mechanisms that may be confused with it.

        Args:
            requires_grad:
                Whether autograd should record operations on
                parameters in this module.

        Returns:
            Module: self
        """
        for p in self.parameters():
            p.requires_grad_(requires_grad=requires_pgrad)
        return self

    def zero_pgrad(self, *, set_to_none: Optional[bool] = True) -> None:
        """Reset gradients of all model parameters.

        Args:
            set_to_none (bool): if True, sets the gradients to None instead
                of zeroing them out. Defaults to True.
        """
        for p in self.parameters():
            if p.pgrad is not None:
                if set_to_none:
                    p.pgrad = None
                else:
                    if p.pgrad.grad_fn is not None:
                        p.pgrad.detach_()
                    else:
                        p.pgrad.requires_grad_(False)
                    p.pgrad.zero_()

    def _get_name(self):
        return self.__class__.__name__

    def extra_repr(self) -> str:
        """Return the extra representation of the module.

        To print customized extra information, you should re-implement
        this method in your own modules. Both single-line and multi-line
        strings are acceptable.
        """
        return ""

    def __repr__(self):
        # We treat the extra repr like the sub-module, one item per line
        extra_lines = []
        extra_repr = self.extra_repr()
        # empty string will be split into list ['']
        if extra_repr:
            extra_lines = extra_repr.split("\n")
        child_lines = []
        for key, module in self._modules.items():
            mod_str = repr(module)
            mod_str = _addindent(mod_str, 2)
            child_lines.append("(" + key + "): " + mod_str)
        lines = extra_lines + child_lines

        main_str = self._get_name() + "("
        if lines:
            # simple one-liner info, which most builtin Modules will use
            if len(extra_lines) == 1 and not child_lines:
                main_str += extra_lines[0]
            else:
                main_str += "\n  " + "\n  ".join(lines) + "\n"

        main_str += ")"
        return main_str

    def __dir__(self):
        module_attrs = dir(self.__class__)
        attrs = list(self.__dict__.keys())
        parameters = list(self._parameters.keys())
        modules = list(self._modules.keys())
        buffers = list(self._buffers.keys())
        keys = module_attrs + attrs + parameters + modules + buffers

        # Eliminate attrs that are not legal Python variable names
        keys = [key for key in keys if not key[0].isdigit()]

        return sorted(keys)
