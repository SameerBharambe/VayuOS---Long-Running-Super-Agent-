"""Google Agent-to-Agent (A2A) gateway with untrusted_external taint tagging and optional x402."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


class A2ATaskState(StrEnum):
    """Lifecycle states for an A2A task."""

    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    REJECTED = "rejected"
    PAYMENT_REQUIRED = "payment_required"


class AgentSkill(BaseModel):
    """Advertised skill entry on an A2A AgentCard."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)


class AgentCapabilities(BaseModel):
    """Capabilities block on an A2A AgentCard."""

    model_config = ConfigDict(extra="forbid")

    streaming: bool = False
    push_notifications: bool = False
    x402_payments: bool = False


class AgentCard(BaseModel):
    """Google A2A discovery card (`/.well-known/agent.json`)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    url: str
    version: str = "0.7.0"
    protocol_version: str = "0.2"
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    skills: list[AgentSkill] = Field(default_factory=list)
    default_input_modes: list[str] = Field(
        default_factory=lambda: ["text/plain", "application/json"]
    )
    default_output_modes: list[str] = Field(
        default_factory=lambda: ["text/plain", "application/json"]
    )


class A2AMessagePart(BaseModel):
    """Individual content part inside an A2A message."""

    model_config = ConfigDict(extra="forbid")

    type: str = "text"
    text: str | None = None
    data: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class A2AMessage(BaseModel):
    """Structured A2A message payload."""

    model_config = ConfigDict(extra="forbid")

    role: str = "user"
    parts: list[A2AMessagePart] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class A2ATaskRequest(BaseModel):
    """Inbound A2A task invocation from an external peer agent."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender_agent_id: str
    message: A2AMessage
    metadata: dict[str, Any] = Field(default_factory=dict)
    payment_proof: str | None = None


class A2ATaskResponse(BaseModel):
    """Response returned by the A2A task handler."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    session_id: str
    state: A2ATaskState
    output_message: A2AMessage | None = None
    tainted_inputs: list[str] = Field(default_factory=list)
    tagged_request: A2ATaskRequest | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def tag_untrusted_external(task_request: A2ATaskRequest) -> tuple[A2ATaskRequest, list[str]]:
    """Unconditionally tag all inbound external A2A fields as `untrusted_external`."""
    tainted_fields: list[str] = ["sender_agent_id", "message.role", "metadata"]

    tagged_parts: list[A2AMessagePart] = []
    for idx, part in enumerate(task_request.message.parts):
        part_meta = dict(part.metadata)
        part_meta["untrusted_external"] = True
        part_meta["trust_level"] = "untrusted_external"
        part_meta["source"] = "a2a_external"
        tagged_parts.append(part.model_copy(update={"metadata": part_meta}))
        tainted_fields.append(f"message.parts[{idx}]")

    msg_meta = dict(task_request.message.metadata)
    msg_meta["untrusted_external"] = True
    msg_meta["trust_level"] = "untrusted_external"
    msg_meta["source"] = "a2a_external"

    tagged_message = task_request.message.model_copy(
        update={"parts": tagged_parts, "metadata": msg_meta}
    )

    req_meta = dict(task_request.metadata)
    req_meta["untrusted_external"] = True
    req_meta["trust_level"] = "untrusted_external"
    req_meta["source"] = "a2a_external"
    req_meta["sender_agent_id"] = task_request.sender_agent_id

    if task_request.payment_proof is not None:
        tainted_fields.append("payment_proof")

    tagged_req = task_request.model_copy(
        update={
            "message": tagged_message,
            "metadata": req_meta,
        }
    )
    return tagged_req, tainted_fields


def create_a2a_app(
    *,
    agent_card: AgentCard | None = None,
    enable_x402: bool = False,
    require_x402_payment: bool = False,
    task_handler: Callable[[A2ATaskRequest], A2ATaskResponse] | None = None,
) -> FastAPI:
    """Create a FastAPI Google A2A server with zero-trust external taint tagging."""
    resolved_card = (
        agent_card.model_copy(
            update={
                "capabilities": agent_card.capabilities.model_copy(
                    update={"x402_payments": enable_x402}
                )
            }
        )
        if agent_card is not None
        else AgentCard(
            name="Verifiable Agent OS Gateway",
            description="Zero-trust A2A endpoint with untrusted_external isolation.",
            url="http://localhost:8080/a2a",
            capabilities=AgentCapabilities(x402_payments=enable_x402),
            skills=[
                AgentSkill(
                    id="verify-and-route",
                    name="Verify and Route Task",
                    description="Accepts external A2A tasks tagged as untrusted_external.",
                    tags=["zero-trust", "a2a"],
                )
            ],
        )
    )

    app = FastAPI(title="Verifiable Agent OS A2A Server", version=resolved_card.version)
    app.state.agent_card = resolved_card
    app.state.enable_x402 = enable_x402

    @app.get("/.well-known/agent.json", response_model=AgentCard)
    async def get_agent_card() -> AgentCard:
        return resolved_card

    @app.post("/a2a/tasks")
    async def submit_a2a_task(task_request: A2ATaskRequest, request: Request) -> Response:
        tagged_request, tainted_fields = tag_untrusted_external(task_request)
        header_payment = request.headers.get("X-PAYMENT")
        effective_payment = tagged_request.payment_proof or header_payment

        x402_metadata: dict[str, Any] = {
            "x402_enabled": enable_x402,
            "untrusted_external": True,
            "trust_level": "untrusted_external",
        }

        if not enable_x402:
            if effective_payment is not None:
                x402_metadata["x402_ignored_disabled"] = True
        elif require_x402_payment and not effective_payment:
            payment_resp = A2ATaskResponse(
                task_id=tagged_request.task_id,
                session_id=tagged_request.session_id,
                state=A2ATaskState.PAYMENT_REQUIRED,
                tainted_inputs=tainted_fields,
                tagged_request=tagged_request,
                metadata=x402_metadata,
                error="x402 payment proof required when x402 is enabled",
            )
            return JSONResponse(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                content=payment_resp.model_dump(mode="json"),
            )

        if task_handler is not None:
            handled = task_handler(tagged_request)
            merged_meta = dict(handled.metadata)
            merged_meta.update(x402_metadata)
            final_resp = handled.model_copy(
                update={
                    "tainted_inputs": sorted(set(handled.tainted_inputs) | set(tainted_fields)),
                    "tagged_request": tagged_request,
                    "metadata": merged_meta,
                }
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=final_resp.model_dump(mode="json"),
            )

        summary_text = f"Accepted untrusted external task from {tagged_request.sender_agent_id}"
        default_resp = A2ATaskResponse(
            task_id=tagged_request.task_id,
            session_id=tagged_request.session_id,
            state=A2ATaskState.SUBMITTED,
            output_message=A2AMessage(
                role="agent",
                parts=[A2AMessagePart(type="text", text=summary_text)],
                metadata={"untrusted_external_inputs": True},
            ),
            tainted_inputs=tainted_fields,
            tagged_request=tagged_request,
            metadata=x402_metadata,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=default_resp.model_dump(mode="json"),
        )

    return app
