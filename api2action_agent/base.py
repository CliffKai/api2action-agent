"""Environment contract shared by hardware and simulation."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Protocol

try:
    from typing import Self
except ImportError:  # Python < 3.11 fallback for local unit tests
    Self = Any  # type: ignore[assignment]


@dataclass
class CameraView:
    name: str
    jpeg_bytes: bytes
    captured_at_monotonic: float  # 采集时间，使用主机单调时钟


@dataclass
class Observation:
    state: dict[str, Any]
    views: list[CameraView]


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    views: list[CameraView] = field(default_factory=list)
    error: str | None = None
    hint: str | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # 参数的 JSON Schema
    checkpoint: bool = False
    mutates_state: bool = True


@dataclass
class PlaybookSpec:
    name: str
    summary: str
    content: str


@dataclass
class EnvSpec:
    system_prompt: str
    tools: list[ToolSpec]
    playbooks: list[PlaybookSpec] = field(default_factory=list)


class BaseEnv(Protocol):
    def describe(self) -> EnvSpec: ...
    def __enter__(self) -> Self: ...
    def reset(self) -> Observation: ...
    def observe(self) -> Observation: ...
    def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult: ...
    def close(self) -> None: ...
    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, tb: TracebackType | None) -> None: ...
