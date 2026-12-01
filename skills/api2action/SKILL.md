---
name: api2action
description: Control simulated (MuJoCo / LIBERO) or physical (AgileX PiPER) robotic arms through API2Action's unified stateful Controller, either locally or over SSH to an offline GPU/robot host.
---

# API2Action Embodied Control Skill

Use this skill whenever the user asks an AI coding/desktop agent (Claude Code, Codex, Gemini, Antigravity, Cursor) to inspect, debug, or control a simulated or physical robotic arm through `api2action_agent`.

## Architecture Principles

1. **Control-Plane / Compute-Plane Split**:
   - Run the control loop on the **entrypoint machine** (which has cloud/agent access).
   - Connect to the **target machine** (local Python environment OR remote offline GPU/robot machine via persistent SSH `web_worker`). Never invoke external model APIs on an offline remote target machine.
2. **Always Go Through the Stateful `Controller` / MCP Server**:
   - Prefer mounting `api2action_agent.mcp_server` so every action passes through `ActionGuard` (blind-action budget), `StallDetector`, `TaskState` denoising, `FinishGate` (fresh visual verification before completion), and `trajectory.jsonl` logging.

## Recommended Setup: MCP Server (`stdio`)

Register the stdlib MCP server in your host agent configuration (`claude mcp add`, `.mcp.json`, Codex `config.toml`, or Gemini/Antigravity MCP settings):

```json
{
  "mcpServers": {
    "api2action": {
      "command": "python3",
      "args": [
        "-m",
        "api2action_agent.mcp_server",
        "--target",
        "ssh://YOUR_GPU_HOST/mujoco-piper?python=~/miniconda3/envs/mujoco/bin/python&dir=~/API2Action"
      ]
    }
  }
}
```

Or omit `--target` at launch and call `select_target(target=...)` dynamically at runtime (using a built-in env name like `mujoco-piper` / `piper`, a saved alias from `python3 -m api2action_agent.targets list`, or an `ssh://...` URI).

## Standard Execution Loop for Host Agents

1. **Connect & Ground**:
   - Call `get_status` (or `select_target` if not yet connected), then call `start_task(instruction=...)` to initialize `[TaskState]` and inspect the initial camera views (`third_person`, `wrist`).
   - If SOP playbooks are listed, call `read_playbook(name=...)` before attempting delicate grasps or recovery maneuvers.
2. **Closed-Loop Visual Control**:
   - Issue small, verifiable movements (`preset`, `move`, `rotate`, `grip`).
   - Never chain more than 2 blind mutating actions without inspecting fresh camera views (`capture_views`); if `ActionGuard` reports `visual check required`, immediately call `capture_views` and inspect the returned images (inline MCP image blocks or local paths in `image_paths`).
   - Follow any `[Harness Notice]` stall warnings or tool `hint` fields rather than repeating failed arguments.
3. **Verified Completion**:
   - After the final physical release/retract, call `capture_views` to confirm task success visually, then call `finish(status="success"|"blocked", summary=...)`.
