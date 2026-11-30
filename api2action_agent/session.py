"""Tool-calling session for a supplied environment and model."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from time import monotonic

from .base import ToolSpec
from .context import TaskState, compact_history
from .guard import ActionGuard, StallDetector
from .prompt import build_system_prompt
from .verify import FinishGate


def _playbook_tool(names: list[str]) -> ToolSpec:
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


def _finish_tool() -> ToolSpec:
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


def exposed_tools(spec):
    tools = list(spec.tools)
    if spec.playbooks and not any(t.name == "read_playbook" for t in tools):
        tools.append(_playbook_tool(sorted(pb.name for pb in spec.playbooks)))
    if not any(t.name == "finish" for t in tools):
        tools.append(_finish_tool())
    return tools


class Session:
    def __init__(
        self,
        env,
        model,
        directory,
        log,
        max_steps,
        *,
        max_blind_actions=2,
        verify=False,
        max_thinking_turns=0,
    ):
        self.env, self.model = env, model
        self.spec = env.describe()
        self.base_system_prompt = build_system_prompt(self.spec)
        self.playbooks = {pb.name: pb for pb in self.spec.playbooks}
        self.exposed_tools = exposed_tools(self.spec)
        self.tools = {t.name: t for t in self.exposed_tools}
        self.checkpoint_tools = frozenset(t.name for t in self.exposed_tools if t.checkpoint)
        self.directory, self.log, self.max_steps = directory, log, max_steps
        self.max_thinking_turns = max(0, int(max_thinking_turns))
        self.guard = ActionGuard(max_blind_actions=max_blind_actions)
        self.stall = StallDetector()
        self.finish_gate = FinishGate(verify_enabled=verify)
        self.task_state = TaskState(max_steps=max_steps, max_blind_actions=max_blind_actions)
        self.start = monotonic()
        self.images = {}
        self.obs_id = 0
        self.last_obs = None
        self.history = []
        self.active = None

    def record(self, event, **fields):
        row = dict(event=event, elapsed_s=monotonic() - self.start, **fields)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=self.log, flush=True)

    def observation(self, views):
        if not views:
            return None
        self.obs_id += 1
        paths = {}
        for v in views:
            if not v.name or Path(v.name).name != v.name or v.name in paths:
                raise ValueError("invalid or duplicate camera name")
            path = f"step_{self.obs_id:02d}_{v.name}.jpg"
            (self.directory / path).write_bytes(v.jpeg_bytes)
            paths[v.name] = path
        self.images[self.obs_id] = views
        self.images.pop(self.obs_id - 2, None)
        self.guard.on_observation(True)
        self.last_obs = dict(id=self.obs_id, paths=paths)
        return self.last_obs

    def _call_model(self):
        compacted = compact_history(self.history, checkpoint_tools=self.checkpoint_tools)
        state_header = self.task_state.render_header()
        try:
            return self.model.respond(
                self.spec,
                compacted,
                self.images,
                system_prompt=self.base_system_prompt,
                tools=self.exposed_tools,
                state_header=state_header,
            )
        except TypeError:
            try:
                return self.model.respond(
                    self.spec,
                    compacted,
                    self.images,
                    system_prompt=self.base_system_prompt + "\n\n" + state_header,
                    tools=self.exposed_tools,
                )
            except TypeError:
                # Backward compatibility for simple mock models in tests accepting 3 positional args.
                return self.model.respond(self.spec, compacted, self.images)

    def _execute_meta_tool(self, name, args):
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

    def _handle_finish_call(self, instruction, args):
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
            allowed, gate_event, feedback = self.finish_gate.check(
                instruction=instruction,
                blind_actions=self.guard.blind_actions,
                last_state=self.task_state.last_state,
                last_obs=self.last_obs,
                images=self.images,
                model=self.model,
            )
            if gate_event is not None:
                event_name = "verifier_result" if gate_event.get("kind") == "verifier" else "guard"
                self.record(event_name, **gate_event)
            if not allowed:
                return False, dict(
                    ok=False,
                    error="finish rejected by verification gate",
                    hint=feedback or "Capture fresh views and verify before calling finish.",
                    data={"status": fin_status},
                ), None
        return True, dict(ok=True, data={"status": fin_status, "summary": summary}, error=None), (fin_status, summary)

    def run(self, instruction):
        started = monotonic()
        self.stall.reset()
        self.finish_gate.reset()
        self.task_state.start_instruction(instruction, self.max_steps, self.guard.max_blind_actions)
        self.record("instruction", text=instruction)
        observation = self.env.observe() if self.history else self.env.reset()
        obs = self.observation(observation.views)
        self.task_state.update_observation(observation.state, obs["id"] if obs else None)
        self.task_state.blind_actions = self.guard.blind_actions
        turn = dict(kind="user", text=instruction, state=observation.state, obs=obs)
        self.history.append(turn)
        self.record("initial_observation", state=turn["state"], obs=turn["obs"])
        steps = 0
        consecutive_thinking = 0
        while True:
            self.task_state.steps = steps
            self.task_state.blind_actions = self.guard.blind_actions
            tick = monotonic()
            reply = self._call_model()
            model_fields = dict(text=reply.text, calls=reply.calls, duration_s=monotonic() - tick)
            if reply.usage:
                model_fields["usage"] = reply.usage
            self.record("model", **model_fields)
            results = []
            self.history.append(dict(kind="assistant", reply=reply, results=results))
            if not reply.calls:
                if consecutive_thinking < self.max_thinking_turns:
                    consecutive_thinking += 1
                    self.record("thinking", turn=consecutive_thinking, text=reply.text)
                    self.history.append(dict(
                        kind="harness",
                        text=(
                            "[Harness] Continue when ready: invoke robot tools to act, or call "
                            "finish(status='success'|'blocked', summary=...) once the task is done or blocked."
                        ),
                    ))
                    continue
                allowed, gate_event, feedback = self.finish_gate.check(
                    instruction=instruction,
                    blind_actions=self.guard.blind_actions,
                    last_state=self.task_state.last_state,
                    last_obs=self.last_obs,
                    images=self.images,
                    model=self.model,
                )
                if gate_event is not None:
                    event_name = "verifier_result" if gate_event.get("kind") == "verifier" else "guard"
                    self.record(event_name, **gate_event)
                if not allowed and feedback:
                    self.history.append(dict(kind="harness", text=feedback))
                    continue
                self.record("end", reason="model_finished", steps=steps, duration_s=monotonic() - started)
                print(reply.text, flush=True)
                return True
            consecutive_thinking = 0
            reason = None
            stall_notice = None
            finished_info = None
            for call in reply.calls:
                name, tool = call["name"], self.tools.get(call["name"])
                obs = None
                tick = monotonic()
                if name == "finish":
                    if reason:
                        status = dict(ok=False, skipped=True, reason=reason)
                    else:
                        done, status, finished_info = self._handle_finish_call(instruction, call["args"])
                        if done:
                            reason = "task finished"
                        else:
                            reason = "truncated after error"
                else:
                    skip_status, reason, guard_event = self.guard.check_before_call(
                        tool, steps=steps, max_steps=self.max_steps, batch_reason=reason
                    )
                    if guard_event is not None:
                        self.record("guard", **guard_event)
                    if skip_status is not None:
                        status = skip_status
                    else:
                        steps += 1
                        self.active = dict(step=steps, call=call)
                        self.record("tool_start", **self.active)
                        meta_status = self._execute_meta_tool(name, call["args"])
                        if meta_status is not None:
                            status = meta_status
                            has_views = False
                        elif tool is None:
                            status = dict(ok=False, error="unknown tool", data={"command_sent": False})
                            has_views = False
                        else:
                            result = self.env.call_tool(name, call["args"])
                            status = dict(ok=result.ok, data=result.data, error=result.error)
                            if result.hint:
                                status["hint"] = result.hint
                            obs = self.observation(result.views)
                            has_views = bool(result.views)
                        reason = self.guard.on_tool_executed(tool, ok=status["ok"], has_views=has_views)
                        self.task_state.update_tool_result(status, obs["id"] if obs else None)
                        notice = self.stall.on_tool_result(tool, status, has_views=has_views)
                        if notice is not None:
                            stall_notice = notice
                entry = dict(id=call["id"], wire_id=call.get("wire_id"), name=name, status=status, obs=obs)
                results.append(entry)
                self.record("tool_result", **entry, duration_s=monotonic() - tick)
                self.active = None
            if finished_info is not None:
                fin_status, summary = finished_info
                self.record("end", reason="model_finished", status=fin_status, steps=steps,
                            duration_s=monotonic() - started)
                print(summary or reply.text, flush=True)
                return True
            if stall_notice is not None:
                self.record("guard", kind=stall_notice["kind"],
                            **{k: v for k, v in stall_notice.items() if k not in ("kind", "message")})
                self.history.append(dict(kind="harness", text=stall_notice["message"]))
            if steps >= self.max_steps:
                self.record("end", reason="step_limit", steps=steps, duration_s=monotonic() - started)
                print("Tool step limit reached.", file=sys.stderr)
                return False
