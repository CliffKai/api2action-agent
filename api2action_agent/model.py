from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Reply:
    text: str
    calls: list[dict]
    replay: dict  # Opaque assistant message; preserves signatures and tool order.
    usage: dict[str, int] | None = None
