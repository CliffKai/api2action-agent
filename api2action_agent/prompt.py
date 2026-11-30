"""Layered system prompt builder and playbook loader for the API2Action harness."""
from __future__ import annotations

from pathlib import Path

from .base import EnvSpec, PlaybookSpec

CORE_HARNESS_POLICY = (
    "You control a physical or simulated robot through structured tools.\n"
    "1. Think before acting: Inspect the latest camera views and sensor state, briefly reason in natural "
    "language about the spatial layout and your next step, and invoke tools only when ready. You may think "
    "first before moving.\n"
    "2. Batching and checkpoints: Only batch multiple actions when intermediate poses are predictable and "
    "collision-free. After any checkpoint, blind-action pause, or error, reassess the updated observation "
    "before acting. A tool result with skipped=true did NOT execute.\n"
    "3. Error recovery: When a tool returns ok=false, inspect error, command_sent, and hint. "
    "Do not repeat identical failing parameters; adjust step size, pose, or inspect views first.\n"
    "4. Explicit finish: Call finish(status='success', summary=...) ONLY after visually verifying the final "
    "scene satisfies the user's goal. If the target is occluded, missing, unreachable, or repeated attempts "
    "fail to make progress, stop safely and call finish(status='blocked', summary=...) with the exact blocker."
)


def load_playbooks(directory: Path) -> list[PlaybookSpec]:
    """Load markdown playbooks from a directory. First 'Summary:' line provides the index summary."""
    if not directory.is_dir():
        return []
    playbooks: list[PlaybookSpec] = []
    for path in sorted(directory.glob("*.md")):
        if path.name.startswith("._"):
            continue
        raw = path.read_text(encoding="utf8").strip()
        if not raw:
            continue
        lines = raw.splitlines()
        summary = path.stem.replace("_", " ")
        body_lines = lines
        if lines[0].lower().startswith("summary:"):
            summary = lines[0].split(":", 1)[1].strip()
            body_lines = lines[1:]
        content = "\n".join(body_lines).strip()
        playbooks.append(PlaybookSpec(name=path.stem, summary=summary, content=content))
    return playbooks


def build_system_prompt(spec: EnvSpec) -> str:
    sections = [
        "## Core Execution Policy\n" + CORE_HARNESS_POLICY,
    ]
    env_text = (spec.system_prompt or "").strip()
    if env_text:
        sections.append("## Environment Specification\n" + env_text)
    if spec.playbooks:
        lines = [f"- {pb.name}: {pb.summary}" for pb in spec.playbooks]
        sections.append(
            "## Available Playbooks (Optional, On-Demand Only)\n"
            "Act directly from the views and environment rules when the task is clear. "
            "Only call read_playbook(name) if you hit a recovery blocker or need an edge-case SOP:\n"
            + "\n".join(lines)
        )
    return "\n\n".join(sections)
