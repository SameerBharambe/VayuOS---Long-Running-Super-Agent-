"""JSON-RPC 2.0 / MCP bridge server with OpenTelemetry traceparent propagation."""

from __future__ import annotations

import contextvars
import inspect
import json
import re
import secrets
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$"
)
_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16


class JSONRPCErrorCode(IntEnum):
    """Standard JSON-RPC 2.0 and MCP bridge validation error codes."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    SERVER_ERROR = -32000
    VALIDATION_ERROR = -32001
    TRACE_CONTEXT_ERROR = -32002


class ToolRuntime(StrEnum):
    """Execution runtime target for a registered MCP tool."""

    PYTHON = "python"
    TYPESCRIPT = "typescript"


class TraceContextError(ValueError):
    """Raised when W3C traceparent or trace_id headers fail validation."""


@dataclass(frozen=True, slots=True)
class TraceContext:
    """W3C Trace Context carrier propagated across Python <-> TypeScript calls."""

    trace_id: str
    span_id: str
    trace_flags: str = "01"
    version: str = "00"
    tracestate: str | None = None
    parent_span_id: str | None = None

    @property
    def traceparent(self) -> str:
        """Render canonical W3C traceparent header value."""
        return f"{self.version}-{self.trace_id}-{self.span_id}-{self.trace_flags}"

    def child_span(self) -> TraceContext:
        """Create a child span preserving trace_id and tracestate."""
        return TraceContext(
            trace_id=self.trace_id,
            span_id=secrets.token_hex(8),
            trace_flags=self.trace_flags,
            version=self.version,
            tracestate=self.tracestate,
            parent_span_id=self.span_id,
        )

    def to_headers(self) -> dict[str, str]:
        """Serialize context into HTTP/IPC headers for cross-runtime propagation."""
        headers: dict[str, str] = {
            "traceparent": self.traceparent,
            "x-trace-id": self.trace_id,
        }
        if self.tracestate:
            headers["tracestate"] = self.tracestate
        return headers

    @classmethod
    def parse_traceparent(
        cls, header: str, *, tracestate: str | None = None
    ) -> TraceContext:
        """Parse and strictly validate a W3C traceparent header."""
        normalized = header.strip().lower()
        match = _TRACEPARENT_RE.fullmatch(normalized)
        if match is None:
            raise TraceContextError(f"Malformed W3C traceparent header: {header!r}")
        version, trace_id, span_id, trace_flags = match.groups()
        if version == "ff":
            raise TraceContextError("Invalid traceparent version 'ff'")
        if trace_id == _ZERO_TRACE_ID:
            raise TraceContextError("Invalid traceparent: trace_id cannot be all zeros")
        if span_id == _ZERO_SPAN_ID:
            raise TraceContextError("Invalid traceparent: span_id cannot be all zeros")
        return cls(
            trace_id=trace_id,
            span_id=span_id,
            trace_flags=trace_flags,
            version=version,
            tracestate=tracestate,
        )

    @classmethod
    def generate(
        cls, *, trace_id: str | None = None, tracestate: str | None = None
    ) -> TraceContext:
        """Create a fresh root TraceContext, optionally pinned to a validated trace_id."""
        if trace_id is not None:
            normalized_id = trace_id.strip().lower()
            if _TRACE_ID_RE.fullmatch(normalized_id) is None or normalized_id == _ZERO_TRACE_ID:
                raise TraceContextError(f"Invalid trace_id: {trace_id!r}")
            tid = normalized_id
        else:
            tid = secrets.token_hex(16)
        return cls(
            trace_id=tid,
            span_id=secrets.token_hex(8),
            trace_flags="01",
            version="00",
            tracestate=tracestate,
        )


CURRENT_TRACE_CONTEXT: contextvars.ContextVar[TraceContext | None] = (
    contextvars.ContextVar("CURRENT_TRACE_CONTEXT", default=None)
)


@contextmanager
def trace_scope(ctx: TraceContext) -> Iterator[TraceContext]:
    """Bind a TraceContext to CURRENT_TRACE_CONTEXT for the duration of a call."""
    token = CURRENT_TRACE_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        CURRENT_TRACE_CONTEXT.reset(token)


class MCPRequest(BaseModel):
    """Validated JSON-RPC 2.0 / MCP invocation request."""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)
    traceparent: str | None = None
    trace_id: str | None = None
    tracestate: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("method")
    @classmethod
    def _validate_method(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("JSON-RPC method must be a non-empty string")
        return stripped


class MCPError(BaseModel):
    """Structured JSON-RPC 2.0 error payload."""

    model_config = ConfigDict(extra="forbid")

    code: int
    message: str
    data: dict[str, Any] | None = None


class MCPResponse(BaseModel):
    """Validated JSON-RPC 2.0 / MCP response carrying trace propagation fields."""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    result: Any = None
    error: MCPError | None = None
    traceparent: str | None = None
    trace_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    def to_json_rpc_dict(self) -> dict[str, Any]:
        """Export standard JSON-RPC 2.0 dictionary with _meta trace propagation."""
        payload: dict[str, Any] = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
        }
        if self.error is not None:
            payload["error"] = self.error.model_dump(exclude_none=True)
        else:
            payload["result"] = self.result
        meta_out = dict(self.meta)
        if self.traceparent is not None:
            meta_out["traceparent"] = self.traceparent
        if self.trace_id is not None:
            meta_out["trace_id"] = self.trace_id
        if meta_out:
            payload["_meta"] = meta_out
        return payload


ToolHandler = Callable[..., Any]
TypeScriptBridgeInvoker = Callable[[str, dict[str, Any], dict[str, str]], Any]


@dataclass(slots=True)
class RegisteredTool:
    """Descriptor for an MCP tool exposed by MCPRPCServer."""

    name: str
    handler: ToolHandler
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    runtime: ToolRuntime = ToolRuntime.PYTHON
    parameter_model: type[BaseModel] | None = None
    required_params: tuple[str, ...] = ()

    def to_mcp_descriptor(self) -> dict[str, Any]:
        """Return MCP tools/list metadata dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema
            or {
                "type": "object",
                "properties": {},
                "required": list(self.required_params),
            },
            "runtime": self.runtime.value,
        }


def _infer_schema_from_handler(
    handler: ToolHandler, parameter_model: type[BaseModel] | None
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Derive JSON schema and required field names from Pydantic model or signature."""
    if parameter_model is not None:
        schema = parameter_model.model_json_schema()
        req = tuple(str(item) for item in schema.get("required", []))
        return schema, req

    sig = inspect.signature(handler)
    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []
    reserved = {"trace_ctx", "traceparent", "trace_id", "headers"}
    for param_name, param in sig.parameters.items():
        if param_name in reserved or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        properties[param_name] = {"type": "string"}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return (
        {
            "type": "object",
            "properties": properties,
            "required": required,
        },
        tuple(required),
    )


class MCPRPCServer:
    """Typed JSON-RPC 2.0 / MCP bridge server for Python and TypeScript tools."""

    def __init__(
        self,
        *,
        server_name: str = "verifiable-agent-mcp-bridge",
        server_version: str = "0.7.0",
        ts_invoker: TypeScriptBridgeInvoker | None = None,
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self._ts_invoker = ts_invoker
        self._tools: dict[str, RegisteredTool] = {}

    def register_tool(
        self,
        name: str,
        handler: ToolHandler,
        *,
        description: str = "",
        input_schema: dict[str, Any] | None = None,
        runtime: ToolRuntime = ToolRuntime.PYTHON,
        parameter_model: type[BaseModel] | None = None,
    ) -> RegisteredTool:
        """Register a Python or TypeScript tool handler under a unique name."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tool name must be non-empty")

        inferred_schema, required = _infer_schema_from_handler(handler, parameter_model)
        effective_schema = dict(input_schema) if input_schema is not None else inferred_schema
        if input_schema is not None:
            raw_req = input_schema.get("required", [])
            if isinstance(raw_req, list):
                required = tuple(str(item) for item in raw_req)

        tool = RegisteredTool(
            name=clean_name,
            handler=handler,
            description=description,
            input_schema=effective_schema,
            runtime=ToolRuntime(runtime),
            parameter_model=parameter_model,
            required_params=required,
        )
        self._tools[clean_name] = tool
        return tool

    def register_typescript_tool(
        self,
        name: str,
        *,
        handler: ToolHandler | None = None,
        description: str = "",
        input_schema: dict[str, Any] | None = None,
        parameter_model: type[BaseModel] | None = None,
    ) -> RegisteredTool:
        """Register a TypeScript-backed tool invoked with propagated traceparent headers."""
        effective_handler = handler
        if effective_handler is None:
            if self._ts_invoker is None:
                raise ValueError(
                    "Either a tool handler or server ts_invoker must be provided"
                )
            invoker = self._ts_invoker

            def _bridge_call(
                arguments: dict[str, Any], headers: dict[str, str]
            ) -> Any:
                return invoker(name, arguments, headers)

            effective_handler = _bridge_call

        return self.register_tool(
            name=name,
            handler=effective_handler,
            description=description,
            input_schema=input_schema,
            runtime=ToolRuntime.TYPESCRIPT,
            parameter_model=parameter_model,
        )

    def unregister_tool(self, name: str) -> bool:
        """Remove a registered tool if present."""
        return self._tools.pop(name, None) is not None

    def get_tool(self, name: str) -> RegisteredTool | None:
        """Fetch a registered tool descriptor by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP-compliant tool descriptors sorted deterministically by name."""
        return [self._tools[k].to_mcp_descriptor() for k in sorted(self._tools)]

    def build_typescript_bridge_envelope(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        trace_ctx: TraceContext,
        *,
        request_id: str | int | None = None,
    ) -> dict[str, Any]:
        """Build outbound JSON-RPC + trace headers for a Python -> TypeScript tool call."""
        child_ctx = trace_ctx.child_span()
        headers = child_ctx.to_headers()
        return {
            "headers": headers,
            "rpc": {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": dict(arguments),
                    "_meta": {
                        "traceparent": child_ctx.traceparent,
                        "trace_id": child_ctx.trace_id,
                        **({"tracestate": child_ctx.tracestate} if child_ctx.tracestate else {}),
                    },
                },
            },
        }

    def resolve_trace_context(
        self,
        request: MCPRequest,
        headers: Mapping[str, str] | None = None,
    ) -> TraceContext:
        """Extract or create TraceContext and spawn an execution child span."""
        lowered_headers = {k.lower(): v for k, v in (headers or {}).items()}
        param_meta = request.params.get("_meta")
        meta_map: dict[str, Any] = param_meta if isinstance(param_meta, dict) else {}

        tracestate = (
            lowered_headers.get("tracestate")
            or request.tracestate
            or (str(request.meta["tracestate"]) if "tracestate" in request.meta else None)
            or (str(meta_map["tracestate"]) if "tracestate" in meta_map else None)
        )

        raw_traceparent = (
            lowered_headers.get("traceparent")
            or request.traceparent
            or (str(request.meta["traceparent"]) if "traceparent" in request.meta else None)
            or (str(meta_map["traceparent"]) if "traceparent" in meta_map else None)
        )
        if raw_traceparent is not None:
            incoming = TraceContext.parse_traceparent(
                raw_traceparent, tracestate=tracestate
            )
            return incoming.child_span()

        raw_trace_id = (
            lowered_headers.get("x-trace-id")
            or request.trace_id
            or (str(request.meta["trace_id"]) if "trace_id" in request.meta else None)
            or (str(meta_map["trace_id"]) if "trace_id" in meta_map else None)
        )
        return TraceContext.generate(trace_id=raw_trace_id, tracestate=tracestate)

    def _parse_request(
        self, payload: str | bytes | dict[str, Any] | MCPRequest
    ) -> tuple[MCPRequest | None, str | int | None, MCPResponse | None]:
        """Parse and validate an incoming JSON-RPC request payload."""
        if isinstance(payload, MCPRequest):
            return payload, payload.id, None

        raw_obj: Any
        if isinstance(payload, (str, bytes)):
            try:
                raw_obj = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                return (
                    None,
                    None,
                    MCPResponse(
                        id=None,
                        error=MCPError(
                            code=JSONRPCErrorCode.PARSE_ERROR,
                            message=f"Invalid JSON payload: {exc}",
                        ),
                    ),
                )
        else:
            raw_obj = payload

        if not isinstance(raw_obj, dict):
            return (
                None,
                None,
                MCPResponse(
                    id=None,
                    error=MCPError(
                        code=JSONRPCErrorCode.INVALID_REQUEST,
                        message="JSON-RPC request must be a JSON object",
                    ),
                ),
            )

        raw_id = raw_obj.get("id")
        req_id: str | int | None = raw_id if isinstance(raw_id, (str, int)) else None

        try:
            request = MCPRequest.model_validate(raw_obj)
        except ValidationError as exc:
            return (
                None,
                req_id,
                MCPResponse(
                    id=req_id,
                    error=MCPError(
                        code=JSONRPCErrorCode.INVALID_REQUEST,
                        message="JSON-RPC request validation failed",
                        data={"errors": exc.errors()},
                    ),
                ),
            )
        return request, request.id, None

    def _validate_tool_arguments(
        self, tool: RegisteredTool, raw_arguments: Any
    ) -> dict[str, Any]:
        """Validate tool call arguments against schema, Pydantic model, or signature."""
        if raw_arguments is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_arguments, dict):
            args = dict(raw_arguments)
        else:
            raise ValueError("Tool arguments must be a JSON object")

        if tool.parameter_model is not None:
            validated = tool.parameter_model.model_validate(args)
            return validated.model_dump()

        missing = [req for req in tool.required_params if req not in args]
        if missing:
            raise ValueError(f"Missing required parameter(s): {missing}")

        schema_props = tool.input_schema.get("properties")
        additional_allowed = tool.input_schema.get("additionalProperties", True)
        if isinstance(schema_props, dict) and additional_allowed is False:
            unexpected = sorted(k for k in args if k not in schema_props)
            if unexpected:
                raise ValueError(f"Unexpected parameter(s): {unexpected}")
        return args

    def _prepare_handler_invocation(
        self, tool: RegisteredTool, arguments: dict[str, Any], trace_ctx: TraceContext
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Bind arguments and propagated trace metadata to the tool handler."""
        if tool.runtime == ToolRuntime.TYPESCRIPT:
            sig = inspect.signature(tool.handler)
            param_names = list(sig.parameters.keys())
            if "arguments" in param_names and "headers" in param_names:
                return (), {"arguments": arguments, "headers": trace_ctx.to_headers()}
            if len(param_names) == 2 and all(
                p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                for p in sig.parameters.values()
            ):
                return (arguments, trace_ctx.to_headers()), {}

        sig = inspect.signature(tool.handler)
        kwargs = dict(arguments)
        if "trace_ctx" in sig.parameters:
            kwargs["trace_ctx"] = trace_ctx
        if "traceparent" in sig.parameters:
            kwargs["traceparent"] = trace_ctx.traceparent
        if "trace_id" in sig.parameters:
            kwargs["trace_id"] = trace_ctx.trace_id
        if "headers" in sig.parameters and "headers" not in kwargs:
            kwargs["headers"] = trace_ctx.to_headers()

        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not accepts_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return (), kwargs

    def _handle_builtin_or_resolve_tool(
        self, request: MCPRequest
    ) -> tuple[bool, Any, RegisteredTool | None, dict[str, Any]]:
        """Handle standard MCP lifecycle methods or resolve a tool call."""
        method = request.method
        if method == "initialize":
            return (
                True,
                {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                    "capabilities": {"tools": {"listChanged": False}},
                },
                None,
                {},
            )
        if method == "ping":
            return True, {"ok": True}, None, {}
        if method == "tools/list":
            return True, {"tools": self.list_tools()}, None, {}

        if method == "tools/call":
            raw_name = request.params.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise KeyError("Missing or invalid 'name' in tools/call params")
            tool = self._tools.get(raw_name)
            if tool is None:
                raise LookupError(f"Unknown tool: {raw_name!r}")
            raw_args = request.params.get("arguments", {})
            return False, None, tool, self._validate_tool_arguments(tool, raw_args)

        tool = self._tools.get(method)
        if tool is None:
            raise LookupError(f"Unknown JSON-RPC method: {method!r}")
        filtered_params = {k: v for k, v in request.params.items() if k != "_meta"}
        return False, None, tool, self._validate_tool_arguments(tool, filtered_params)

    def _build_success_response(
        self,
        request_id: str | int | None,
        result: Any,
        trace_ctx: TraceContext,
        runtime: ToolRuntime | None = None,
    ) -> MCPResponse:
        meta: dict[str, Any] = {
            "traceparent": trace_ctx.traceparent,
            "trace_id": trace_ctx.trace_id,
            "span_id": trace_ctx.span_id,
        }
        if runtime is not None:
            meta["runtime"] = runtime.value
        return MCPResponse(
            id=request_id,
            result=result,
            traceparent=trace_ctx.traceparent,
            trace_id=trace_ctx.trace_id,
            meta=meta,
        )

    def _build_error_response(
        self,
        request_id: str | int | None,
        code: JSONRPCErrorCode,
        message: str,
        trace_ctx: TraceContext | None = None,
        data: dict[str, Any] | None = None,
    ) -> MCPResponse:
        return MCPResponse(
            id=request_id,
            error=MCPError(code=int(code), message=message, data=data),
            traceparent=trace_ctx.traceparent if trace_ctx else None,
            trace_id=trace_ctx.trace_id if trace_ctx else None,
            meta=(
                {
                    "traceparent": trace_ctx.traceparent,
                    "trace_id": trace_ctx.trace_id,
                    "span_id": trace_ctx.span_id,
                }
                if trace_ctx
                else {}
            ),
        )

    def dispatch(
        self,
        payload: str | bytes | dict[str, Any] | MCPRequest,
        headers: Mapping[str, str] | None = None,
    ) -> MCPResponse:
        """Validate, propagate trace context, and execute a synchronous MCP request."""
        request, req_id, parse_err = self._parse_request(payload)
        if parse_err is not None or request is None:
            return cast(MCPResponse, parse_err)

        try:
            trace_ctx = self.resolve_trace_context(request, headers=headers)
        except TraceContextError as exc:
            return self._build_error_response(
                req_id,
                JSONRPCErrorCode.TRACE_CONTEXT_ERROR,
                str(exc),
            )

        try:
            is_builtin, builtin_result, tool, arguments = (
                self._handle_builtin_or_resolve_tool(request)
            )
        except LookupError as exc:
            return self._build_error_response(
                req_id, JSONRPCErrorCode.METHOD_NOT_FOUND, str(exc), trace_ctx
            )
        except (KeyError, ValueError, ValidationError) as exc:
            return self._build_error_response(
                req_id, JSONRPCErrorCode.INVALID_PARAMS, str(exc), trace_ctx
            )

        if is_builtin or tool is None:
            return self._build_success_response(req_id, builtin_result, trace_ctx)

        with trace_scope(trace_ctx):
            try:
                pos_args, kw_args = self._prepare_handler_invocation(
                    tool, arguments, trace_ctx
                )
                result = tool.handler(*pos_args, **kw_args)
                if inspect.isawaitable(result):
                    raise RuntimeError(
                        f"Tool '{tool.name}' returned an awaitable; use dispatch_async()"
                    )
            except Exception as exc:
                return self._build_error_response(
                    req_id,
                    JSONRPCErrorCode.INTERNAL_ERROR,
                    f"Tool execution failed: {exc}",
                    trace_ctx,
                )

        return self._build_success_response(
            req_id, result, trace_ctx, runtime=tool.runtime
        )

    async def dispatch_async(
        self,
        payload: str | bytes | dict[str, Any] | MCPRequest,
        headers: Mapping[str, str] | None = None,
    ) -> MCPResponse:
        """Validate, propagate trace context, and execute an async or sync MCP request."""
        request, req_id, parse_err = self._parse_request(payload)
        if parse_err is not None or request is None:
            return cast(MCPResponse, parse_err)

        try:
            trace_ctx = self.resolve_trace_context(request, headers=headers)
        except TraceContextError as exc:
            return self._build_error_response(
                req_id,
                JSONRPCErrorCode.TRACE_CONTEXT_ERROR,
                str(exc),
            )

        try:
            is_builtin, builtin_result, tool, arguments = (
                self._handle_builtin_or_resolve_tool(request)
            )
        except LookupError as exc:
            return self._build_error_response(
                req_id, JSONRPCErrorCode.METHOD_NOT_FOUND, str(exc), trace_ctx
            )
        except (KeyError, ValueError, ValidationError) as exc:
            return self._build_error_response(
                req_id, JSONRPCErrorCode.INVALID_PARAMS, str(exc), trace_ctx
            )

        if is_builtin or tool is None:
            return self._build_success_response(req_id, builtin_result, trace_ctx)

        with trace_scope(trace_ctx):
            try:
                pos_args, kw_args = self._prepare_handler_invocation(
                    tool, arguments, trace_ctx
                )
                outcome = tool.handler(*pos_args, **kw_args)
                if inspect.isawaitable(outcome):
                    result = await cast(Awaitable[Any], outcome)
                else:
                    result = outcome
            except Exception as exc:
                return self._build_error_response(
                    req_id,
                    JSONRPCErrorCode.INTERNAL_ERROR,
                    f"Tool execution failed: {exc}",
                    trace_ctx,
                )

        return self._build_success_response(
            req_id, result, trace_ctx, runtime=tool.runtime
        )
