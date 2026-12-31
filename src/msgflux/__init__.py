from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from msgspec_ext import load_dotenv

    from msgflux.chat_messages import ChatMessages
    from msgflux.core.dotdict import dotdict
    from msgflux.core.examples import Example
    from msgflux.core.message import Message
    from msgflux.core.registry import Registry
    from msgflux.core.update import Update
    from msgflux.data.parsers import Parser
    from msgflux.data.retrievers import Retriever
    from msgflux.data.stores import (
        CheckpointStore,
        InMemoryCheckpointStore,
        SQLiteCheckpointStore,
        Store,
    )
    from msgflux.data.types import Audio, File, Image, Video
    from msgflux.dsl.inline import Inline
    from msgflux.dsl.signature import InputField, OutputField, Signature
    from msgflux.envs import set_envs
    from msgflux.exceptions import TaskError
    from msgflux.models import Model
    from msgflux.models.decision.primitives import Box, Choice, Locate, Noul, Score
    from msgflux.models.extraction.primitives import (
        Boolean,
        Compute,
        Date,
        DateTime,
        Duration,
        Enum,
        Estimate,
        Forecast,
        List,
        Number,
        Object,
        Text,
        Time,
    )
    from msgflux.models.gateway import ModelGateway
    from msgflux.nn.extensions import (
        AgentExtension,
        AgentExtensionHandle,
        CurrentDateExtension,
        SkillsExtension,
        ToolUsageGuidanceExtension,
    )
    from msgflux.runtime import (
        AbortSignal,
        AgentControlMessage,
        AgentInbox,
        AgentInboxClosedError,
        AgentInboxStore,
        AgentNotification,
        AgentSkill,
        AgentSkillManager,
        AgentWorkspace,
        EventType,
        ExecutionEvent,
        ExecutionScope,
        InMemoryAgentInboxStore,
        SkillsConfig,
        SQLiteAgentInboxStore,
        ThreadSnapshot,
        ThreadWatcher,
        ToolNotificationHandle,
        default_skill_paths,
        execution_context,
        get_execution_scope,
        parse_skill_file,
    )
    from msgflux.telemetry import Spans
    from msgflux.tools import Hidden, ToolLibraryHandle
    from msgflux.tools.config import tool_config
    from msgflux.utils.chat import ChatBlock, ChatML
    from msgflux.utils.console import cprint
    from msgflux.utils.inspect import get_fn_name
    from msgflux.utils.msgspec import load, msgspec_dumps, save

__all__ = [
    "Audio",
    "AgentSkill",
    "AgentSkillManager",
    "AgentExtension",
    "AgentExtensionHandle",
    "CurrentDateExtension",
    "AgentInbox",
    "AgentInboxClosedError",
    "AgentInboxStore",
    "AgentControlMessage",
    "AgentNotification",
    "AbortSignal",
    "Box",
    "Boolean",
    "Compute",
    "Date",
    "DateTime",
    "Duration",
    "Enum",
    "Estimate",
    "Forecast",
    "List",
    "Number",
    "Object",
    "Text",
    "Time",
    "ChatMessages",
    "ChatBlock",
    "ChatML",
    "CheckpointStore",
    "Choice",
    "Example",
    "ExecutionScope",
    "AgentWorkspace",
    "ExecutionEvent",
    "EventType",
    "File",
    "Image",
    "Hidden",
    "InMemoryCheckpointStore",
    "InMemoryAgentInboxStore",
    "Inline",
    "InputField",
    "Locate",
    "Message",
    "Model",
    "ModelGateway",
    "Noul",
    "OutputField",
    "Parser",
    "Registry",
    "Retriever",
    "Score",
    "SQLiteCheckpointStore",
    "SQLiteAgentInboxStore",
    "ThreadSnapshot",
    "ThreadWatcher",
    "Signature",
    "Spans",
    "SkillsConfig",
    "SkillsExtension",
    "ToolUsageGuidanceExtension",
    "Store",
    "TaskError",
    "ToolNotificationHandle",
    "ToolLibraryHandle",
    "Update",
    "Video",
    "cprint",
    "default_skill_paths",
    "dotdict",
    "execution_context",
    "get_fn_name",
    "get_execution_scope",
    "load",
    "load_dotenv",
    "msgspec_dumps",
    "parse_skill_file",
    "save",
    "set_envs",
    "tool_config",
]

_LAZY_IMPORTS = {
    "AgentExtension": ("msgflux.nn.extensions", "AgentExtension"),
    "AgentExtensionHandle": ("msgflux.nn.extensions", "AgentExtensionHandle"),
    "CurrentDateExtension": ("msgflux.nn.extensions", "CurrentDateExtension"),
    "Audio": ("msgflux.data.types", "Audio"),
    "AgentSkill": ("msgflux.runtime", "AgentSkill"),
    "AgentSkillManager": ("msgflux.runtime", "AgentSkillManager"),
    "AgentInbox": ("msgflux.runtime", "AgentInbox"),
    "AgentInboxClosedError": ("msgflux.runtime", "AgentInboxClosedError"),
    "AgentInboxStore": ("msgflux.runtime", "AgentInboxStore"),
    "AgentControlMessage": ("msgflux.runtime", "AgentControlMessage"),
    "AgentNotification": ("msgflux.runtime", "AgentNotification"),
    "AbortSignal": ("msgflux.runtime", "AbortSignal"),
    "ChatMessages": ("msgflux.chat_messages", "ChatMessages"),
    "ChatBlock": ("msgflux.utils.chat", "ChatBlock"),
    "ChatML": ("msgflux.utils.chat", "ChatML"),
    "CheckpointStore": ("msgflux.data.stores", "CheckpointStore"),
    "Box": ("msgflux.models.decision.primitives", "Box"),
    "Choice": ("msgflux.models.decision.primitives", "Choice"),
    "Locate": ("msgflux.models.decision.primitives", "Locate"),
    "Noul": ("msgflux.models.decision.primitives", "Noul"),
    "Score": ("msgflux.models.decision.primitives", "Score"),
    "Boolean": ("msgflux.models.extraction.primitives", "Boolean"),
    "Compute": ("msgflux.models.extraction.primitives", "Compute"),
    "Date": ("msgflux.models.extraction.primitives", "Date"),
    "DateTime": ("msgflux.models.extraction.primitives", "DateTime"),
    "Duration": ("msgflux.models.extraction.primitives", "Duration"),
    "Enum": ("msgflux.models.extraction.primitives", "Enum"),
    "Estimate": ("msgflux.models.extraction.primitives", "Estimate"),
    "Forecast": ("msgflux.models.extraction.primitives", "Forecast"),
    "List": ("msgflux.models.extraction.primitives", "List"),
    "Number": ("msgflux.models.extraction.primitives", "Number"),
    "Object": ("msgflux.models.extraction.primitives", "Object"),
    "Text": ("msgflux.models.extraction.primitives", "Text"),
    "Time": ("msgflux.models.extraction.primitives", "Time"),
    "Example": ("msgflux.core.examples", "Example"),
    "ExecutionScope": ("msgflux.runtime", "ExecutionScope"),
    "AgentWorkspace": ("msgflux.runtime", "AgentWorkspace"),
    "ExecutionEvent": ("msgflux.runtime", "ExecutionEvent"),
    "EventType": ("msgflux.runtime", "EventType"),
    "File": ("msgflux.data.types", "File"),
    "Image": ("msgflux.data.types", "Image"),
    "Hidden": ("msgflux.tools", "Hidden"),
    "InMemoryCheckpointStore": ("msgflux.data.stores", "InMemoryCheckpointStore"),
    "InMemoryAgentInboxStore": ("msgflux.runtime", "InMemoryAgentInboxStore"),
    "Inline": ("msgflux.dsl.inline", "Inline"),
    "InputField": ("msgflux.dsl.signature", "InputField"),
    "Message": ("msgflux.core.message", "Message"),
    "Model": ("msgflux.models", "Model"),
    "ModelGateway": ("msgflux.models.gateway", "ModelGateway"),
    "OutputField": ("msgflux.dsl.signature", "OutputField"),
    "Parser": ("msgflux.data.parsers", "Parser"),
    "Registry": ("msgflux.core.registry", "Registry"),
    "Retriever": ("msgflux.data.retrievers", "Retriever"),
    "SQLiteCheckpointStore": ("msgflux.data.stores", "SQLiteCheckpointStore"),
    "SQLiteAgentInboxStore": ("msgflux.runtime", "SQLiteAgentInboxStore"),
    "ThreadSnapshot": ("msgflux.runtime", "ThreadSnapshot"),
    "ThreadWatcher": ("msgflux.runtime", "ThreadWatcher"),
    "Signature": ("msgflux.dsl.signature", "Signature"),
    "SkillsConfig": ("msgflux.runtime", "SkillsConfig"),
    "SkillsExtension": ("msgflux.nn.extensions", "SkillsExtension"),
    "ToolUsageGuidanceExtension": (
        "msgflux.nn.extensions",
        "ToolUsageGuidanceExtension",
    ),
    "Spans": ("msgflux.telemetry", "Spans"),
    "Store": ("msgflux.data.stores", "Store"),
    "TaskError": ("msgflux.exceptions", "TaskError"),
    "ToolNotificationHandle": ("msgflux.runtime", "ToolNotificationHandle"),
    "ToolLibraryHandle": ("msgflux.tools", "ToolLibraryHandle"),
    "Update": ("msgflux.core.update", "Update"),
    "Video": ("msgflux.data.types", "Video"),
    "cprint": ("msgflux.utils.console", "cprint"),
    "default_skill_paths": ("msgflux.runtime", "default_skill_paths"),
    "dotdict": ("msgflux.core.dotdict", "dotdict"),
    "execution_context": ("msgflux.runtime", "execution_context"),
    "get_fn_name": ("msgflux.utils.inspect", "get_fn_name"),
    "get_execution_scope": ("msgflux.runtime", "get_execution_scope"),
    "load": ("msgflux.utils.msgspec", "load"),
    "load_dotenv": ("msgspec_ext", "load_dotenv"),
    "msgspec_dumps": ("msgflux.utils.msgspec", "msgspec_dumps"),
    "parse_skill_file": ("msgflux.runtime", "parse_skill_file"),
    "save": ("msgflux.utils.msgspec", "save"),
    "set_envs": ("msgflux.envs", "set_envs"),
    "tool_config": ("msgflux.tools.config", "tool_config"),
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _LAZY_IMPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
