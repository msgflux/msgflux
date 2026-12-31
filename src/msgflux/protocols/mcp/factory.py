"""Create a disconnected MCP client from a server definition."""

from msgflux.protocols.mcp.client import MCPClient


def create_mcp_client(
    server_config: dict, client_type: type[MCPClient] = MCPClient
) -> MCPClient:
    namespace = server_config["name"]
    transport_type = server_config.get("transport", "stdio")
    if transport_type == "stdio":
        command = server_config.get("command")
        if not command:
            raise ValueError(
                f"MCP server '{namespace}' stdio transport requires 'command'"
            )
        return client_type.from_stdio(
            command=command,
            args=server_config.get("args"),
            cwd=server_config.get("cwd"),
            env=server_config.get("env"),
            timeout=server_config.get("timeout", 30.0),
        )
    elif transport_type == "http":
        base_url = server_config.get("base_url")
        if not base_url:
            raise ValueError(
                f"MCP server '{namespace}' http transport requires 'base_url'"
            )
        return client_type.from_http(
            base_url=base_url,
            timeout=server_config.get("timeout", 30.0),
            headers=server_config.get("headers"),
            auth=server_config.get("auth"),
        )
    else:
        raise ValueError(
            f"Unknown transport type: {transport_type}. "
            "Supported types: 'stdio', 'http'"
        )
