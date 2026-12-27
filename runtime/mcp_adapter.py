"""Zero-fragility MCP JSON-RPC client adapter wrapping remote tools as VayuPlugins."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from runtime.plugin_registry import (
    PluginContext,
    PluginDescriptor,
    PluginRegistry,
    PluginResult,
    VayuPlugin,
)
from runtime.trace_store import CitationRef, McpSpanContext

DEFAULT_MCP_PROTOCOL_VERSION = "2025-06-18"


class McpProtocolError(RuntimeError):
    """Raised when an MCP server returns an HTTP, JSON-RPC, or tool error."""


class McpToolSpec(BaseModel):
    """Tool metadata discovered from `tools/list`."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = False

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> McpToolSpec:
        """Build a spec from one wire-format tool object."""
        annotations = data.get("annotations")
        read_only = False
        if isinstance(annotations, Mapping):
            read_only = bool(annotations.get("readOnlyHint", False))
        raw_schema = data.get("inputSchema", data.get("input_schema", {}))
        schema = dict(raw_schema) if isinstance(raw_schema, Mapping) else {}
        return cls(
            name=str(data.get("name", "")).strip(),
            description=str(data.get("description", "")),
            input_schema=schema,
            read_only=read_only,
        )


class McpClient:
    """Minimal JSON-RPC 2.0 MCP client for streamable HTTP endpoints."""

    def __init__(
        self,
        *,
        server_name: str,
        endpoint_url: str,
        protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
        session_id: str | None = None,
        timeout_seconds: float = 10.0,
        bearer_token: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.server_name = server_name
        self.endpoint_url = endpoint_url
        self.protocol_version = protocol_version
        self.session_id = session_id
        self.timeout_seconds = timeout_seconds
        self._bearer_token = bearer_token
        self._transport = transport
        self._request_id = 0
        self._lock = threading.Lock()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": self.protocol_version,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        return headers

    def _capture_session(self, response: httpx.Response) -> None:
        session_header = response.headers.get("mcp-session-id")
        if session_header:
            self.session_id = session_header

    def _rpc(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._request_id += 1
            request_id = self._request_id
        body = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": dict(params or {}),
        }
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.post(self.endpoint_url, headers=self._headers(), json=body)
        except httpx.HTTPError as exc:
            raise McpProtocolError(f"MCP transport error for {method}: {type(exc).__name__}") from exc
        self._capture_session(response)
        if response.status_code >= 400:
            raise McpProtocolError(f"MCP HTTP {response.status_code} for {method}")
        try:
            data: Any = response.json()
        except ValueError as exc:
            raise McpProtocolError(f"MCP response for {method} is not JSON") from exc
        if not isinstance(data, dict):
            raise McpProtocolError(f"MCP response for {method} must be a JSON object")
        error = data.get("error")
        if error:
            raise McpProtocolError(f"MCP error for {method}: {error}")
        result = data.get("result", {})
        return result if isinstance(result, dict) else {"value": result}

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification without an id."""
        body = {"jsonrpc": "2.0", "method": method, "params": dict(params or {})}
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.post(self.endpoint_url, headers=self._headers(), json=body)
        except httpx.HTTPError:
            return
        self._capture_session(response)

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP initialize handshake and capture protocol/session state."""
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "vayuos-mcp-adapter", "version": "0.7.0"},
            },
        )
        negotiated = result.get("protocolVersion")
        if isinstance(negotiated, str) and negotiated.strip():
            self.protocol_version = negotiated.strip()
        self.notify("notifications/initialized", {})
        return result

    def list_tools(self) -> list[McpToolSpec]:
        """Discover remote tools via `tools/list`."""
        result = self._rpc("tools/list", {})
        raw_tools = result.get("tools", [])
        if not isinstance(raw_tools, list):
            raise McpProtocolError("MCP tools/list 'tools' must be a list")
        specs: list[McpToolSpec] = []
        for item in raw_tools:
            if isinstance(item, Mapping):
                spec = McpToolSpec.from_wire(item)
                if spec.name:
                    specs.append(spec)
        return specs

    def call_tool(
        self, tool_name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Invoke a remote MCP tool via `tools/call`."""
        result = self._rpc(
            "tools/call", {"name": tool_name, "arguments": dict(arguments or {})}
        )
        if result.get("isError") is True:
            raise McpProtocolError(f"MCP tool {tool_name!r} returned isError=true")
        return result

    def close(self) -> None:
        """Terminate the MCP session cleanly and forget the session id."""
        if not self.session_id:
            return
        try:
            with httpx.Client(
                timeout=min(self.timeout_seconds, 2.0),
                transport=self._transport,
                trust_env=False,
            ) as client:
                client.delete(self.endpoint_url, headers=self._headers())
        except httpx.HTTPError:
            pass
        finally:
            self.session_id = None


class McpCallInput(BaseModel):
    """Generic MCP tool call payload; tool arguments live under `arguments`."""

    model_config = ConfigDict(extra="forbid")

    arguments: dict[str, Any] = Field(default_factory=dict)


class McpCallOutput(BaseModel):
    """Normalized MCP `tools/call` result."""

    tool_name: str
    server_name: str
    is_error: bool = False
    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: dict[str, Any] | None = None


def _mcp_input_model(tool: McpToolSpec) -> type[BaseModel]:
    """Create an input schema model that embeds the remote tool JSON schema."""

    class McpToolCallInput(BaseModel):
        model_config = ConfigDict(
            extra="forbid", json_schema_extra={"mcp_tool_input_schema": tool.input_schema}
        )

        arguments: dict[str, Any] = Field(default_factory=dict)

    return McpToolCallInput


class McpToolPlugin(VayuPlugin):
    """VayuPlugin facade over one remote MCP tool with policy/breaker/trace coverage."""

    version = "0.1.0"
    output_schema = McpCallOutput

    def __init__(self, client: McpClient, tool: McpToolSpec) -> None:
        self.client = client
        self.tool = tool
        self.name = f"mcp.{client.server_name}.{tool.name}"
        self.capabilities = (
            "mcp",
            client.server_name,
            "read_only" if tool.read_only else "write",
        )
        self.input_schema = _mcp_input_model(tool)
        self.read_only = tool.read_only
        self.action = "read" if tool.read_only else "mcp_write"

    def trace_context(self) -> McpSpanContext | None:
        return McpSpanContext(
            method_name="tools/call",
            session_id=self.client.session_id,
            protocol_version=self.client.protocol_version,
            server_name=self.client.server_name,
        )

    def execute(self, ctx: PluginContext, payload: BaseModel) -> PluginResult:
        call_input = (
            payload if isinstance(payload, McpCallInput) else McpCallInput.model_validate(payload.model_dump())
        )
        result = self.client.call_tool(self.tool.name, call_input.arguments)
        raw_content = result.get("content", [])
        content: list[dict[str, Any]] = []
        citations: list[CitationRef] = []
        if isinstance(raw_content, list):
            for item in raw_content:
                if isinstance(item, Mapping):
                    entry = {str(k): v for k, v in item.items()}
                    content.append(entry)
                    uri = entry.get("uri")
                    resource = entry.get("resource")
                    if not uri and isinstance(resource, Mapping):
                        uri = resource.get("uri")
                    if isinstance(uri, str) and uri:
                        citations.append(
                            CitationRef(
                                source_id=uri,
                                source_type="mcp_resource",
                                metadata={"server": self.client.server_name, "tool": self.tool.name},
                            )
                        )
        structured = result.get("structuredContent")
        output = McpCallOutput(
            tool_name=self.tool.name,
            server_name=self.client.server_name,
            is_error=False,
            content=content,
            structured_content=dict(structured) if isinstance(structured, Mapping) else None,
        )
        return PluginResult(output=output.model_dump(mode="json"), citation_refs=citations)


class McpServerAdapter:
    """Registers all tools of one MCP server and cleans them up together on unload."""

    def __init__(
        self,
        client: McpClient,
        registry: PluginRegistry,
        *,
        step_timeout_seconds: float | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.tool_names: list[str] = []
        self._step_timeout_seconds = step_timeout_seconds

    def register_tools(
        self, tools: Sequence[McpToolSpec] | None = None
    ) -> list[PluginDescriptor]:
        """Register every discovered tool as a VayuPlugin in the registry."""
        discovered = list(tools) if tools is not None else self.client.list_tools()
        descriptors: list[PluginDescriptor] = []
        try:
            for tool in discovered:
                plugin = McpToolPlugin(self.client, tool)
                descriptor = self.registry.register(
                    plugin, step_timeout_seconds=self._step_timeout_seconds
                )
                self.tool_names.append(plugin.name)
                descriptors.append(descriptor)
        except Exception:
            for name in self.tool_names:
                self.registry.unregister(name)
            self.tool_names.clear()
            raise
        return descriptors

    def unload(self) -> int:
        """Unregister every tool plugin, clear registry state, and close the session."""
        removed = 0
        for name in list(self.tool_names):
            if self.registry.unregister(name):
                removed += 1
        self.tool_names.clear()
        self.client.close()
        return removed


def register_mcp_server(
    registry: PluginRegistry,
    *,
    server_name: str,
    endpoint_url: str,
    protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
    bearer_token: str = "",
    timeout_seconds: float = 10.0,
    step_timeout_seconds: float | None = None,
    transport: httpx.BaseTransport | None = None,
) -> McpServerAdapter:
    """Connect to an MCP server, run initialize, and register all tools atomically."""
    client = McpClient(
        server_name=server_name,
        endpoint_url=endpoint_url,
        protocol_version=protocol_version,
        timeout_seconds=timeout_seconds,
        bearer_token=bearer_token,
        transport=transport,
    )
    client.initialize()
    adapter = McpServerAdapter(client, registry, step_timeout_seconds=step_timeout_seconds)
    try:
        adapter.register_tools()
    except Exception:
        client.close()
        raise
    return adapter
