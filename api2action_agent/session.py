"""Model-driven tool-calling session built atop the unified stateful Controller."""
from __future__ import annotations

from pathlib import Path
import sys
from time import monotonic
from typing import Any, Callable

from .context import compact_history
from .controller import Controller, exposed_tools, finish_tool as _finish_tool, playbook_tool as _playbook_tool


class Session:
    """Drives a stateful `Controller` using an internal multimodal `Model` loop (used by Web and CLI)."""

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
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.model = model
        self.max_thinking_turns = max(0, int(max_thinking_turns))
        self.on_step = on_step
        self.history: list[dict[str, Any]] = []
        self.controller = Controller(
            env,
            Path(directory),
            log,
            max_steps,
            max_blind_actions=max_blind_actions,
            verify=verify,
            on_record=lambda event, fields: self.record(event, **fields),
        )

    @property
    def env(self):
        return self.controller.env

    @property
    def spec(self):
        return self.controller.spec

    @property
    def base_system_prompt(self):
        return self.controller.base_system_prompt

    @property
    def playbooks(self):
        return self.controller.playbooks

    @property
    def exposed_tools(self):
        return self.controller.exposed_tools

    @property
    def tools(self):
        return self.controller.tools

    @property
    def checkpoint_tools(self):
        return self.controller.checkpoint_tools

    @property
    def directory(self):
        return self.controller.directory

    @property
    def log(self):
        return self.controller.log

    @property
    def max_steps(self):
        return self.controller.max_steps

    @max_steps.setter
    def max_steps(self, value: int):
        self.controller.max_steps = value
        self.controller.task_state.max_steps = value

    @property
    def guard(self):
        return self.controller.guard

    @property
    def stall(self):
        return self.controller.stall

    @property
    def finish_gate(self):
        return self.controller.finish_gate

    @property
    def task_state(self):
        return self.controller.task_state

    @property
    def start(self):
        return self.controller.start

    @property
    def images(self):
        return self.controller.images

    @property
    def obs_id(self):
        return self.controller.obs_id

    @property
    def last_obs(self):
        return self.controller.last_obs

    @property
    def active(self):
        return self.controller.active

    def record(self, event, **fields):
        self.controller.write_log(event, **fields)

    def observation(self, views):
        return self.controller.observation(views)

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

    def run(self, instruction):
        started = monotonic()
        observation, obs = self.controller.start_instruction(
            instruction,
            reset=(not bool(self.history)),
        )
        turn = dict(kind="user", text=instruction, state=observation.state, obs=obs)
        self.history.append(turn)
        consecutive_thinking = 0
        while True:
            self.task_state.steps = self.controller.steps
            self.task_state.blind_actions = self.guard.blind_actions
            tick = monotonic()
            reply = self._call_model()
            model_fields = dict(text=reply.text, calls=reply.calls, duration_s=monotonic() - tick)
            if reply.usage:
                model_fields["usage"] = reply.usage
            self.record("model", **model_fields)
            results: list[dict[str, Any]] = []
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
                allowed, _gate_event, feedback = self.controller.check_finish(instruction, model=self.model)
                if not allowed and feedback:
                    self.history.append(dict(kind="harness", text=feedback))
                    continue
                self.record("end", reason="model_finished", steps=self.controller.steps, duration_s=monotonic() - started)
                print(reply.text, flush=True)
                return True
            consecutive_thinking = 0
            try:
                outcome = self.controller.execute_batch(
                    reply.calls,
                    instruction=instruction,
                    model=self.model,
                    on_step=self.on_step,
                )
            except BaseException:
                if not results:
                    self.history.pop()
                raise
            results.extend(outcome.results)
            if outcome.finished_info is not None:
                fin_status, summary = outcome.finished_info
                self.record(
                    "end",
                    reason="model_finished",
                    status=fin_status,
                    steps=self.controller.steps,
                    duration_s=monotonic() - started,
                )
                print(summary or reply.text, flush=True)
                return True
            if outcome.stall_notice is not None:
                self.history.append(dict(kind="harness", text=outcome.stall_notice["message"]))
            if outcome.step_limit_reached:
                self.record("end", reason="step_limit", steps=self.controller.steps, duration_s=monotonic() - started)
                print("Tool step limit reached.", file=sys.stderr)
                return False
