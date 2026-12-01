# API2Action Agent

A lightweight Python embodied-control framework decoupling **who drives the task** (Web Console, Terminal CLI, or external AI Coding/Desktop Agents via MCP) from **where physics or hardware runs** (locally on the same machine or over SSH on an offline GPU/robot machine).

All three entrypoints share a single stdlib **Stateful `Controller`** enforcing layered system prompts, on-demand SOP playbooks, blind-action budgets (`ActionGuard`), stall detection (`StallDetector`), compact working memory (`TaskState`), visual completion gates (`FinishGate`), and structured `trajectory.jsonl` telemetry.

## Three-Layer Architecture

1. **Entrypoints (run on your online entrypoint machine)**:
   - **A. Web Console (`api2action_agent.web_console`)**: Visual browser console with camera live-view, manual tool forms, and built-in model API sessions.
   - **B. Agent Embedding (`api2action_agent.mcp_server` + `skills/api2action/SKILL.md`)**: Pure-stdlib MCP (`stdio`) server embedding the stateful `Controller` directly into **Claude Code, Codex, Gemini CLI/App, Antigravity, or Cursor** so the host agent acts as the vision-action brain.
   - **C. Terminal CLI / REPL (`api2action_agent.runner`)**: Single-shot CLI and interactive terminal REPL (`/status`, `/observe`, `/reset`, `/tool`, `/target`, `/profile`) backed by configured multimodal APIs (`OpenAI`, `Claude`, `Gemini`).
2. **Unified Stateful Control Runtime (`api2action_agent.controller:Controller`)**:
   - Model-agnostic state machine enforcing safety/blind-motion guardrails, stall hints, SOP playbooks, fresh-view finish verification, local frame capture, and `trajectory.jsonl` logging identically across A, B, and C.
3. **Target Transport (`api2action_agent.targets`)**:
   - **Local**: Directly instantiates built-in or custom `BaseEnv` environments in-process.
   - **Remote SSH (`SshWorkerEnv`)**: Connects over a persistent `ssh -T` JSON-RPC pipe to `api2action_agent.web_worker` on a remote GPU server or robot host—the remote machine needs **no internet access and no API keys**.

## Built-in environments

The core control runtime, CLI, Web console, SSH bridge, and MCP server run on Python 3.9+ with the standard library alone. Optional extras enable local MuJoCo simulation and AgileX PiPER hardware drivers on the target machine:

| Environment key | Class | Description | Target dependencies |
| --- | --- | --- | --- |
| `mujoco` | `api2action_agent.envs.mujoco_env:MuJoCoEnv` | 4-DoF Cartesian MuJoCo tabletop pick-and-place | `numpy`, `pillow`, `mujoco` (`pip install -e ".[sim]"`) |
| `mujoco-piper` | `api2action_agent.envs.sim_piper:SimPiperEnv` | 6-DoF AgileX PiPER in MuJoCo with hierarchical null-space IK | `numpy`, `pillow`, `mujoco` (`pip install -e ".[sim]"`) |
| `libero-spatial-piper` | `api2action_agent.envs.sim_piper:SimPiperEnv` | 6-DoF PiPER mounted in exported LIBERO scene (`API2ACTION_LIBERO_SCENE`) | `numpy`, `pillow`, `mujoco` (`pip install -e ".[sim]"`) |
| `piper` | `api2action_agent.envs.piper_env:PiperEnv` | Physical 6-DoF AgileX PiPER over SocketCAN (`can0`) + dual V4L2 RGB cameras | `numpy`, `opencv-python`, `piper_sdk` (`pip install -e ".[piper]"`) |

Hardware parameters can be overridden via environment variables (`API2ACTION_CAN_PORT`, `API2ACTION_THIRD_PERSON_SERIAL`, `API2ACTION_WRIST_SERIAL`). On headless Linux servers, remote simulation workers automatically set `MUJOCO_GL=egl`.

## Installation & offline smoke check

```sh
python3 -m pip install -e .
python3 -m examples.counter
```

## Configuring local API profiles & remote SSH target aliases

Both files are stored locally under `~/.config/api2action/` with `0600` permissions and never committed to Git:

```sh
# 1. Save a model API profile on the entrypoint machine
python3 -m api2action_agent.profiles add lab --provider openai --model YOUR_MODEL --base https://YOUR_HOST/v1
python3 -m api2action_agent.profiles list

# 2. (Optional) Save named SSH target aliases for offline GPU or robot hosts
python3 -m api2action_agent.targets add sim \
  --ssh gpu-server --env mujoco-piper \
  --remote-python ~/miniconda3/envs/mujoco/bin/python \
  --remote-dir ~/code/API2Action
python3 -m api2action_agent.targets list
```

## Entrypoint A: Browser Console (`web_console`)

Mount any local environment, saved target alias, or `ssh://` worker URI—model API calls always originate from the entrypoint machine running `web_console`:

```sh
# Local simulation or hardware
python3 -m api2action_agent.web_console --target mujoco-piper --port 8765

# Remote offline GPU server + physical robot switcher from a laptop without GPU
python3 -m api2action_agent.web_console \
  --target 'Sim PiPER=sim' \
  --target 'Tabletop=ssh://gpu-server/mujoco?python=~/miniconda3/envs/mujoco/bin/python' \
  --port 8765
```

To aggregate multiple deployed HTTP consoles into one dashboard:

```sh
python3 -m api2action_agent.web_console --port 8767 \
  --endpoint 'Sim Arm=http://sim-host:8765' \
  --endpoint 'Hardware Arm=http://robot-host:8765'
```

## Entrypoint B: Embedding in Claude Code, Codex, Gemini, or Antigravity (`mcp_server`)

Start the stdlib MCP server over `stdio` (supports both newline-delimited and `Content-Length` JSON-RPC framing) and see [`skills/api2action/SKILL.md`](skills/api2action/SKILL.md) for the companion agent skill:

```json
{
  "mcpServers": {
    "api2action": {
      "command": "python3",
      "args": ["-m", "api2action_agent.mcp_server", "--target", "sim"]
    }
  }
}
```

When `--target` is omitted, the host agent can call `select_target(target=...)` dynamically to connect to any local environment or remote `ssh://` worker. Every tool call passes through `Controller`, returning denoised sensor state, `[TaskState]`, local JPG paths, and inline `image/jpeg` blocks.

## Entrypoint C: Terminal CLI & Interactive REPL (`runner`)

Run a single instruction or omit the instruction for an interactive REPL (`/help`, `/status`, `/observe`, `/reset`, `/tool`, `/target`, `/profile`, `/exit`):

```sh
# Run locally
MUJOCO_GL=egl python3 -m api2action_agent.runner --target mujoco-piper --profile lab \
  "Pick up the red block and place it on the target zone"

# Run from machine A (API access) driving simulation on offline GPU machine B over SSH
python3 -m api2action_agent.runner --target sim --profile lab \
  "Pick up the red block and place it on the target zone"

# Or specify SSH parameters inline and enter interactive REPL
python3 -m api2action_agent.runner --ssh gpu-server \
  --remote-python ~/miniconda3/envs/mujoco/bin/python --env mujoco-piper --profile lab
```

## Persistent JSON-RPC worker (`web_worker`)

Used automatically on remote targets by `SshWorkerEnv`, or directly over `stdin`/`stdout`:

```sh
python3 -u -m api2action_agent.web_worker piper
python3 -u -m api2action_agent.web_worker mujoco-piper
```

## Trajectory evaluation and tests

```sh
python3 -m api2action_agent.eval_summary trajectories/
PYTHONPATH=. python3 -m unittest discover -s tests -v
```
