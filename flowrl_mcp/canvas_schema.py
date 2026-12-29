"""Strict public shape shared by the local canvas endpoint and the MCP client."""

import math
import re
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    model_validator,
)

from .graphs import MODULE_ROLES, is_module_override

MAX_BYTES = 1024 * 1024
_PRIVATE = re.compile(
    r"[\\/]|(?:password|passwd|secret|token|api[_-]?key|authorization|密码|密钥)\s*[:=]"
    r"|(?:^|[^\w])(?:sk-|ghp_|github_pat_)[a-z0-9_-]{8,}",
    re.IGNORECASE,
)


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[\w.:-]{1,256}", value) or _PRIVATE.search(value):
        raise ValueError("Expected a public identifier")
    return value


def _module(value: str) -> str:
    if not is_module_override(value) or _PRIVATE.search(value):
        raise ValueError("Invalid public module")
    return value


Identifier = Annotated[str, AfterValidator(_identifier)]
Role = Annotated[str, AfterValidator(_module)]
Revision = Annotated[int, Field(ge=0, le=2**53 - 1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Port(StrictModel):
    name: Identifier
    data_type: Identifier


class Node(StrictModel):
    id: Identifier
    type: Identifier
    module: Role
    module_override: Role | None
    inputs: list[Port] = Field(max_length=256)
    outputs: list[Port] = Field(max_length=256)
    fields: dict[Identifier, int | float] = Field(default_factory=dict, max_length=32)

    # A missing field means non-public or malformed. A known empty list is
    # explicit so an old client cannot silently overwrite an unseen reward.
    reward_terms: list[dict] | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def public_parameters(self, info: ValidationInfo):
        registered = (info.context or {}).get("registered")
        if self.reward_terms is not None:
            from flowrl.reward_terms import validate_terms

            if self.type != "FlowRLReward" or (
                registered is not None and self.type not in registered
            ):
                raise ValueError("Only registered FlowRLReward declarations are public")
            from .reward_edit import check_canvas_values

            check_canvas_values(validate_terms(self.reward_terms))
        if self.fields:
            from .designer import _PORTS

            rules = _PORTS.get(self.type, ("", "", {}))[2]
            if (registered is not None and self.type not in registered) or any(
                type(rules.get(k)) not in (int, float)
                or type(v) not in (int, float)
                or abs(v) > 2**53 - 1
                or not math.isfinite(v)
                for k, v in self.fields.items()
            ):
                raise ValueError("Only known, finite numeric fields are public")
        return self


def _script_ports(node):
    # Only fixed port names and enum types. Ports never convey code or labels.
    from .canvas_scripts import PORT_TYPES

    if any(p.data_type not in PORT_TYPES for p in (*node.inputs, *node.outputs)):
        return False
    if node.type == "RLFunction":
        return [p.name for p in node.inputs] == ["fn", "a", "b"] and [
            p.name for p in node.outputs
        ] == ["out", "second"]
    return node.type == "PythonScript" and all(
        1 <= len(ports) <= 8 and all(p.name == f"{prefix}{i}" for i, p in enumerate(ports, 1))
        for ports, prefix in ((node.inputs, "in"), (node.outputs, "out"))
    )


class Edge(StrictModel):
    id: Identifier
    source: Identifier
    target: Identifier
    sourceHandle: Identifier | None
    targetHandle: Identifier | None


class Module(StrictModel):
    id: Role
    nodes: list[Identifier] = Field(min_length=1, max_length=2048)
    incoming: list[int] = Field(max_length=8192)
    outgoing: list[int] = Field(max_length=8192)


class CanvasSnapshot(StrictModel):
    revision: Revision
    saved_revision: Revision | None
    unsaved: bool
    nodes: list[Node] = Field(max_length=2048)
    edges: list[Edge] = Field(max_length=8192)
    module_roles: list[Role]
    modules: list[Module] = Field(max_length=2048)

    @model_validator(mode="after")
    def consistent(self, info: ValidationInfo):
        if tuple(self.module_roles) != MODULE_ROLES:
            raise ValueError("Unexpected built-in roles")
        if self.saved_revision is not None and self.saved_revision > self.revision:
            raise ValueError("Future saved revision")
        owners = {}
        members, incoming, outgoing = {}, {}, {}
        for node in self.nodes:
            if node.id in owners or node.module_override not in (None, node.module):
                raise ValueError("Duplicate or conflicting module membership")
            for ports in (node.inputs, node.outputs):
                if len({p.name for p in ports}) != len(ports):
                    raise ValueError("Duplicate port")
            owners[node.id] = node.module
            members.setdefault(node.module, []).append(node.id)
        seen = set()
        for index, edge in enumerate(self.edges):
            if edge.id in seen or edge.source not in owners or edge.target not in owners:
                raise ValueError("Duplicate or dangling edge")
            seen.add(edge.id)
            a, b = owners[edge.source], owners[edge.target]
            if a != b:
                outgoing.setdefault(a, []).append(index)
                incoming.setdefault(b, []).append(index)
        if len(self.modules) != len(members):
            raise ValueError("Missing modules")
        for group in self.modules:
            if (
                group.nodes != members.pop(group.id, None)
                or group.incoming != incoming.get(group.id, [])
                or group.outgoing != outgoing.get(group.id, [])
            ):
                raise ValueError("Module members or cross-module indices do not match the graph")
        # The editor provides the exact registration set. The standalone
        # reader independently checks structural script ports and undeclared handles.
        self._redact_ports((info.context or {}).get("registered"))
        return self

    def _redact_ports(self, registered: set[str] | None) -> None:
        """Sanitize the newly decoded copy only. Never load or run a node to inspect it."""
        visible = {}
        for node in self.nodes:
            script = node.type.rsplit(":", 1)[-1] in ("PythonScript", "RLFunction")
            if (registered is not None and node.type not in registered) or (
                script and not _script_ports(node)
            ):
                node.inputs = []
                node.outputs = []
            else:
                visible[node.id] = (
                    {p.name for p in node.inputs} | {"__trigger"},
                    {p.name for p in node.outputs} | {"trigger"},
                )
        for edge in self.edges:
            if edge.source not in visible or edge.sourceHandle not in visible[edge.source][1]:
                edge.sourceHandle = None
            if edge.target not in visible or edge.targetHandle not in visible[edge.target][0]:
                edge.targetHandle = None


PlanId = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]


class Receipt(StrictModel):
    plan_id: PlanId
    status: Literal["applied", "rejected", "conflict", "failed", "invalidated"]


class CanvasView(CanvasSnapshot):
    canvas_id: PlanId
    status: Literal[
        "idle", "pending", "applied", "rejected", "conflict", "failed", "invalidated"
    ] = "idle"
    last: Receipt | None = None
    pending_plan_id: PlanId | None = None
    pending_displayed: bool = False
    last_sync_age_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    sync_delayed: bool = False
    script_read_enabled: bool = False


class PreviewResult(StrictModel):
    plan_id: PlanId
    revision: Revision
    canvas_id: PlanId
    diff: list[str]
    warnings: list[str]


class SendResult(StrictModel):
    plan_id: PlanId
    status: Literal["pending", "applied", "rejected", "failed", "conflict", "invalidated"]


class ScriptResult(StrictModel):
    canvas_id: PlanId
    revision: Revision
    node_id: Identifier
    code: str = Field(max_length=100000)
