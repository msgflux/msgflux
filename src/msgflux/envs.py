import os
from typing import Any

from msgspec_ext import BaseSettings, SettingsConfigDict


def set_envs(**kwargs: Any):
    """Sets environment variables based on named arguments.

    Args:
        kwargs:
            Named arguments where name is the key of the
            environment variable and value is the value
            to be assigned.

    !!! example
        ```python
        set_envs(VERBOSE=0, LOCAL_RANK=0)
        ```

    """
    for key, value in kwargs.items():
        os.environ[key.upper()] = str(value)


class EnvironmentVariables(BaseSettings):
    model_config = SettingsConfigDict(
        # Project .env files are opt-in via msgflux.load_dotenv().
        # msgspec-ext does not normalize the prefix, so it must already be
        # uppercase to match the documented MSGFLUX_* process variables.
        env_prefix="MSGFLUX_",
    )

    # Process-local AgentService tool-call observation (captured at service start).
    service_activity_tool_call_capacity: int = 50
    service_activity_tool_call_limit: int = 10
    service_activity_argument_preview_bytes: int = 1024

    # Max objects in cache to functions
    # max_lru_cache: int = 16

    # If set to False, msgflux will not print logs
    # If set to True, msgflux will print logs
    verbose: bool = False

    # Logging configuration
    # If set to False, msgflux will not configure logging
    # If set to True, msgflux will configure logging using
    #    the default configuration or the configuration
    #    file specified by MSGFLUX_LOGGING_CONFIG_PATH
    configure_logging: bool = True
    logging_config_path: str = None

    # Timeout in secounds to a tool execution
    # default is None, the functions has not Timeout
    tool_timeout: int = None

    # This is used for configuring the default logging level
    logging_level: str = "INFO"

    # if set, MSGFLUX_LOGGING_PREFIX will be prepended to all log messages
    logging_prefix: str = "MSGFLUX_"

    # Trace function calls
    # If set to True, msgflux will trace function calls. Useful for debugging
    trace_function: bool = False

    # Telemetry configuration (msgflux-specific)
    # Capture tool call responses
    telemetry_capture_tool_call_responses: bool = True

    # Capture generated text in GenAI model spans
    telemetry_capture_model_output: bool = True

    # Capture agent state, system prompt and tool schemas
    telemetry_capture_agent_prepare_model_execution: bool = False

    # Capture state dict in module execution
    telemetry_capture_state_dict: bool = False

    # State checkpoint, if True, if a module output is in message, skip process
    # if False, reprocess
    state_checkpoint: bool = False

    # Max attemps to model clients
    model_stop_after_attempt: int = 5

    # Model retry delay
    model_stop_after_delay: int = 0

    # Max attemps to tool call
    tool_stop_after_attempt: int = 5

    # Tool retry delay
    tool_stop_after_delay: int = 0

    # Loop backend for the local daemon and executor workers.
    event_loop: str = "auto"

    # Num threads to async pool executor
    executor_num_threads: int = 2

    # Num async workers. Each worker has an own eventloop
    executor_num_async_workers: int = 1

    # HTTPX2 max retries
    httpx_max_retries: int = 5

    # Model profiles cache TTL in seconds (24 hours default)
    profile_cache_ttl: int = 86400


envs = EnvironmentVariables()
