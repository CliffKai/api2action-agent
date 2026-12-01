---
name: api2action
description: Control simulated (MuJoCo / LIBERO) or physical (AgileX PiPER) robotic arms through API2Action's unified stateful Controller, either locally or over SSH to an offline GPU/robot host.
---

# API2Action Embodied Control Skill

Use this skill whenever an AI coding or desktop agent needs to inspect, debug, or control a simulated or physical robotic arm through `api2action_agent`.

## 1. Architecture & Golden Rules

1. **Control-Plane / Compute-Plane Separation**:
   - Keep reasoning on the **entrypoint machine** (where the host agent runs).
   - Connect to the **target machine** either locally (`mujoco-piper`, `mujoco`, `piper`) or over a persistent SSH pipe (`ssh://host/env?python=...&dir=...` or a saved alias from `python3 -m api2action_agent.targets list`).
   - **Never** invoke external LLM/VLM APIs on an offline remote GPU/robot host, and **never** spawn one-off per-step SSH commands that re-initialize MuJoCo or SocketCAN on every step.
2. **Always Route Actions Through `Controller` / `mcp_server`**:
   - Use the MCP server (`python3 -m api2action_agent.mcp_server`) so every action automatically enforces `ActionGuard` (blind-action budget), `StallDetector`, `TaskState` denoising, `FinishGate` (fresh visual verification before completion), and `trajectory.jsonl` logging.

## 2. Connecting via MCP (`stdio`)

Register the stdlib MCP server in your host agent's MCP configuration (`api2action-mcp --target <SPEC>` or `python3 -m api2action_agent.mcp_server --target <SPEC>`). If `--target` is omitted at startup, call `select_target(target=...)` dynamically at runtime.

## 3. Standard Closed-Loop Execution Workflow

1. **Initialize & Observe**:
   - Call `get_status` (or `select_target`), then call `start_task(instruction="<user goal>")` to record the goal, initialize `[TaskState]`, and obtain initial `third_person` and `wrist` camera views.
   - Check available SOP playbooks in the server instructions; call `read_playbook(name=...)` before delicate grasps (`grasp_slender_object`), placements (`place_and_release`), or boundary recovery (`singularity_recovery`).
   - On PiPER environments, if `[TaskState]` shows `at_home=true`, call `preset(name="center")` first before Cartesian `move` or `rotate`.
2. **Act in Small, Visually Verified Steps**:
   - Issue bounded movements (`move` synthesis ≤ 10 cm; `rotate` wrist step ≤ 25°) and semantic gripper actions (`grip(action="open"|"close"|"half_open")`).
   - Inspect camera views (`capture_views`) at least every 2 mutating actions. If `ActionGuard` returns `skipped: true, reason: "visual check required"`, immediately call `capture_views` and examine the returned inline `image/jpeg` blocks (or local files listed in `image_paths`).
   - Respect `stalled` / `grasped` gripper feedback and follow any `hint` or `[Harness Notice]` stall warning instead of repeating a failing command.
3. **Verify Before Finishing**:
   - After placing/releasing or completing the motion, call `capture_views` to confirm the final scene visually, then call `finish(status="success"|"blocked", summary="...")`. (`FinishGate` rejects `status="success"` if unverified blind actions remain.)
