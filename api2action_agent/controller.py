"""Model-agnostic stateful control runtime (Harness core) shared across Web, CLI, and MCP/Skill entrypoints."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from time import monotonic
from typing import Any, Callable, TextIO

from .base import BaseEnv, CameraView, EnvSpec, Observation, ToolSpec
from .context import TaskState, sanitize_state, sanitize_tool_status
from .guard import ActionGuard, StallDetector
from .prompt import build_system_prompt
from .verify import FinishGate


def playbook_tool(names: list[str]) -> ToolSpec:
    return ToolSpec(
        name="read_playbook",
        description="Read a task-specific SOP playbook by name. Read-only; does not move the robot.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "enum": names}},
            "required": ["name"],
            "additionalProperties": False,
        },
        checkpoint=False,
        mutates_state=False,
    )


def finish_tool() -> ToolSpec:
    return ToolSpec(
        name="finish",
        description=(
            "Explicitly end the task once you have visually verified completion ('success') "
            "or confirmed an unrecoverable blocker ('blocked'). Read-only; does not move the robot."
        ),
        parameters={
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["success", "blocked"]},
                "summary": {"type": "string"},
            },
            "required": ["status", "summary"],
            "additionalProperties": False,
        },
        checkpoint=False,
        mutates_state=False,
    )


def exposed_tools(spec: EnvSpec) -> list[ToolSpec]:
    tools = list(spec.tools)
    if spec.playbooks and not any(t.name == "read_playbook" for t in tools):
        tools.append(playbook_tool(sorted(pb.name for pb in spec.playbooks)))
    if not any(t.name == "finish" for t in tools):
        tools.append(finish_tool())
    return tools


@dataclass
class BatchOutcome:
    results: list[dict[str, Any]] = field(default_factory=list)
    stall_notice: dict[str, Any] | None = None
    finished_info: tuple[str, str] | None = None
    step_limit_reached: bool = False


class Controller:
    """Stateful embodied control runtime decoupling guardrails, verification, and logging from the LLM caller."""

    def __init__(
        self,
        env: BaseEnv,
        directory: Path,
        log: TextIO | None = None,
        max_steps: int = 30,
        *,
        max_blind_actions: int = 2,
        verify: bool = False,
        on_record: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.env = env
        self.spec = env.describe()
        self.base_system_prompt = build_system_prompt(self.spec)
        self.playbooks = {pb.name: pb for pb in self.spec.playbooks}
        self.exposed_tools = exposed_tools(self.spec)
        self.tools = {t.name: t for t in self.exposed_tools}
        self.checkpoint_tools = frozenset(t.name for t in self.exposed_tools if t.checkpoint)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.on_record = on_record
        self.max_steps = max_steps
        self.guard = ActionGuard(max_blind_actions=max_blind_actions)
        self.stall = StallDetector()
        self.finish_gate = FinishGate(verify_enabled=verify)
        self.task_state = TaskState(max_steps=max_steps, max_blind_actions=max_blind_actions)
        self.start = monotonic()
        self.images: dict[int, list[CameraView]] = {}
        self.obs_id = 0
        self.last_obs: dict[str, Any] | None = None
        self.active: dict[str, Any] | None = None
        self.steps = 0
        self.instruction = ""
        self._has_started = False

    def record(self, event: str, **fields: Any) -> None:
        if self.on_record is not None:
            self.on_record(event, fields)
            return
        self.write_log(event, **fields)

    def write_log(self, event: str, **fields: Any) -> None:
        if self.log is None:
            return
        row = dict(event=event, elapsed_s=monotonic() - self.start, **fields)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=self.log, flush=True)

    def observation(self, views: list[CameraView]) -> dict[str, Any] | None:
        if not views:
            return None
        self.obs_id += 1
        paths: dict[str, str] = {}
        for v in views:
            if not v.name or Path(v.name).name != v.name or v.name in paths:
                raise ValueError("invalid or duplicate camera name")
            path = f"step_{self.obs_id:02d}_{v.name}.jpg"
            (self.directory / path).write_bytes(v.jpeg_bytes)
            paths[v.name] = path
        self.images[self.obs_id] = views
        self.images.pop(self.obs_id - 2, None)
        self.guard.on_observation(True)
        self.task_state.blind_actions = self.guard.blind_actions
        self.last_obs = dict(id=self.obs_id, paths=paths)
        return self.last_obs

    def start_instruction(
        self,
        instruction: str,
        *,
        reset: bool | None = None,
    ) -> tuple[Observation, dict[str, Any] | None]:
        self.instruction = instruction
        self.steps = 0
        self.stall.reset()
        self.finish_gate.reset()
        self.task_state.start_instruction(instruction, self.max_steps, self.guard.max_blind_actions)
        self.record("instruction", text=instruction)
        should_reset = (not self._has_started) if reset is None else bool(reset)
        observation = self.env.reset() if should_reset else self.env.observe()
        self._has_started = True
        obs = self.observation(observation.views)
        self.task_state.update_observation(observation.state, obs["id"] if obs else None)
        self.task_state.blind_actions = self.guard.blind_actions
        self.record("initial_observation", state=observation.state, obs=obs)
        return observation, obs

    def observe(self) -> tuple[Observation, dict[str, Any] | None]:
        observation = self.env.observe()
        self._has_started = True
        obs = self.observation(observation.views)
        self.task_state.update_observation(observation.state, obs["id"] if obs else None)
        self.task_state.blind_actions = self.guard.blind_actions
        self.record("observe", state=observation.state, obs=obs)
        return observation, obs

    def reset_scene(self) -> tuple[Observation, dict[str, Any] | None]:
        self.steps = 0
        self.stall.reset()
        self.finish_gate.reset()
        observation = self.env.reset()
        self._has_started = True
        obs = self.observation(observation.views)
        self.task_state.steps = 0
        self.task_state.update_observation(observation.state, obs["id"] if obs else None)
        self.task_state.blind_actions = self.guard.blind_actions
        self.record("reset", state=observation.state, obs=obs)
        return observation, obs

    def execute_meta_tool(self, name: str, args: Any) -> dict[str, Any] | None:
        if name == "read_playbook":
            pb_name = args.get("name") if isinstance(args, dict) else None
            pb = self.playbooks.get(pb_name) if isinstance(pb_name, str) else None
            if pb is None:
                avail = ", ".join(sorted(self.playbooks)) or "none"
                return dict(
                    ok=False,
                    error=f"unknown playbook: {pb_name}",
                    hint=f"Choose one of the available playbooks: {avail}.",
                    data={"command_sent": False},
                )
            return dict(ok=True, data={"name": pb.name, "summary": pb.summary, "content": pb.content}, error=None)
        return None

    def check_finish(
        self,
        instruction: str | None = None,
        *,
        model: Any = None,
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        effective_instruction = instruction if instruction is not None else self.instruction
        verify_active = self.finish_gate.verify_enabled and model is not None
        prev = self.finish_gate.verify_enabled
        try:
            self.finish_gate.verify_enabled = verify_active
            allowed, gate_event, feedback = self.finish_gate.check(
                instruction=effective_instruction,
                blind_actions=self.guard.blind_actions,
                last_state=self.task_state.last_state,
                last_obs=self.last_obs,
                images=self.images,
                model=model,
            )
        finally:
            self.finish_gate.verify_enabled = prev
        if gate_event is not None:
            event_name = "verifier_result" if gate_event.get("kind") == "verifier" else "guard"
            self.record(event_name, **gate_event)
        return allowed, gate_event, feedback

    def handle_finish_call(
        self,
        args: Any,
        *,
        instruction: str | None = None,
        model: Any = None,
    ) -> tuple[bool, dict[str, Any], tuple[str, str] | None]:
        if not isinstance(args, dict):
            return False, dict(
                ok=False,
                error="finish requires status ('success'|'blocked') and summary",
                hint="Call finish(status='success'|'blocked', summary='...').",
                data={},
            ), None
        fin_status = args.get("status")
        summary = str(args.get("summary") or "").strip()
        if fin_status not in ("success", "blocked") or not summary:
            return False, dict(
                ok=False,
                error="finish requires status in ('success', 'blocked') and a non-empty summary",
                hint="Call finish(status='success'|'blocked', summary='...').",
                data={},
            ), None
        if fin_status == "success":
            allowed, _gate_event, feedback = self.check_finish(instruction, model=model)
            if not allowed:
                return False, dict(
                    ok=False,
                    error="finish rejected by verification gate",
                    hint=feedback or "Capture fresh views and verify before calling finish.",
                    data={"status": fin_status},
                ), None
        return True, dict(ok=True, data={"status": fin_status, "summary": summary}, error=None), (fin_status, summary)

    def execute_batch(
        self,
        calls: list[dict[str, Any]],
        *,
        instruction: str | None = None,
        model: Any = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> BatchOutcome:
        outcome = BatchOutcome()
        reason: str | None = None
        for idx, call in enumerate(calls):
            name = call["name"]
            call_args = call.get("args", {})
            call_id = call.get("id", f"call_{idx + 1}")
            tool = self.tools.get(name)
            obs = None
            tick = monotonic()
            if name == "finish":
                if reason:
                    status: dict[str, Any] = dict(ok=False, skipped=True, reason=reason)
                else:
                    done, status, finished_info = self.handle_finish_call(
                        call_args,
                        instruction=instruction,
                        model=model,
                    )
                    if done:
                        outcome.finished_info = finished_info
                        reason = "task finished"
                    else:
                        reason = "truncated after error"
            else:
                skip_status, reason, guard_event = self.guard.check_before_call(
                    tool,
                    steps=self.steps,
                    max_steps=self.max_steps,
                    batch_reason=reason,
                )
                if guard_event is not None:
                    self.record("guard", **guard_event)
                if skip_status is not None:
                    status = skip_status
                else:
                    self.steps += 1
                    self.task_state.steps = self.steps
                    self.active = dict(step=self.steps, call=call)
                    self.record("tool_start", **self.active)
                    meta_status = self.execute_meta_tool(name, call_args)
                    if meta_status is not None:
                        status = meta_status
                        has_views = False
                    elif tool is None:
                        status = dict(ok=False, error="unknown tool", data={"command_sent": False})
                        has_views = False
                    else:
                        result = self.env.call_tool(name, call_args)
                        status = dict(ok=result.ok, data=result.data, error=result.error)
                        if result.hint:
                            status["hint"] = result.hint
                        obs = self.observation(result.views)
                        has_views = bool(result.views)
                    reason = self.guard.on_tool_executed(tool, ok=status["ok"], has_views=has_views)
                    self.task_state.blind_actions = self.guard.blind_actions
                    self.task_state.update_tool_result(status, obs["id"] if obs else None)
                    notice = self.stall.on_tool_result(tool, status, has_views=has_views)
                    if notice is not None:
                        outcome.stall_notice = notice
            duration_s = monotonic() - tick
            entry = dict(id=call_id, wire_id=call.get("wire_id"), name=name, status=status, obs=obs)
            outcome.results.append(entry)
            self.record("tool_result", **entry, duration_s=duration_s)
            self.active = None
            if on_step is not None:
                on_step({**entry, "step": self.steps, "duration_s": duration_s, "args": call_args})
        if outcome.stall_notice is not None:
            self.record(
                "guard",
                kind=outcome.stall_notice["kind"],
                **{k: v for k, v in outcome.stall_notice.items() if k not in ("kind", "message")},
            )
        if outcome.finished_info is None and self.steps >= self.max_steps:
            outcome.step_limit_reached = True
        return outcome

    def execute_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        instruction: str | None = None,
        call_id: str = "step",
    ) -> dict[str, Any]:
        """Execute a single tool through the full control pipeline (for MCP/Skill/CLI callers)."""
        if not self._has_started and name not in ("read_playbook",):
            # Lazily synchronize initial observation so TaskState and blind budgets start grounded.
            self.observe()
        outcome = self.execute_batch(
            [{"id": call_id, "name": name, "args": args or {}}],
            instruction=instruction,
        )
        entry = outcome.results[0]
        obs_info = entry.get("obs")
        abs_paths = (
            {cam: str((self.directory / rel).resolve()) for cam, rel in obs_info["paths"].items()}
            if obs_info
            else {}
        )
        views = self.images.get(obs_info["id"], []) if obs_info else []
        payload: dict[str, Any] = {
            "tool": name,
            "status": sanitize_tool_status(name, entry["status"]),
            "raw_status": entry["status"],
            "task_state": self.task_state.render_header(),
            "steps": self.steps,
            "max_steps": self.max_steps,
            "blind_actions": self.guard.blind_actions,
            "max_blind_actions": self.guard.max_blind_actions,
            "image_paths": abs_paths,
            "views": views,
        }
        if outcome.stall_notice is not None:
            payload["harness_notice"] = outcome.stall_notice["message"]
        if outcome.finished_info is not None:
            fin_status, summary = outcome.finished_info
            self.record("end", reason="external_finished", status=fin_status, steps=self.steps)
            payload["finished"] = {"status": fin_status, "summary": summary}
        elif outcome.step_limit_reached:
            payload["step_limit_reached"] = True
        return payload

    def snapshot(self) -> dict[str, Any]:
        obs_info = self.last_obs
        abs_paths = (
            {cam: str((self.directory / rel).resolve()) for cam, rel in obs_info["paths"].items()}
            if obs_info
            else {}
        )
        views = self.images.get(obs_info["id"], []) if obs_info else []
        return {
            "instruction": self.instruction,
            "task_state": self.task_state.render_header(),
            "state": sanitize_state(self.task_state.last_state, include_joints=True),
            "raw_state": dict(self.task_state.last_state),
            "steps": self.steps,
            "max_steps": self.max_steps,
            "blind_actions": self.guard.blind_actions,
            "max_blind_actions": self.guard.max_blind_actions,
            "image_paths": abs_paths,
            "views": views,
            "directory": str(self.directory.resolve()),
        }
