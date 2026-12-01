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

## Installation & Console Commands

```sh
# Core control plane only (e.g., on a lightweight laptop acting as Entrypoint Machine A)
python3 -m pip install -e .

# Optional extras on the machine executing simulation or physical hardware
python3 -m pip install -e ".[sim]"
python3 -m pip install -e ".[piper]"

# Offline stdlib smoke check
python3 -m examples.counter
```

Installing the package registers six console commands (each also runnable via `python3 -m ...`):

| Command | Module Equivalent | Purpose |
| --- | --- | --- |
| `api2action` | `python3 -m api2action_agent.runner` | **Entrypoint C**: Single-shot CLI & interactive terminal REPL |
| `api2action-web` | `python3 -m api2action_agent.web_console` | **Entrypoint A**: Browser operator console & multi-node dashboard |
| `api2action-mcp` | `python3 -m api2action_agent.mcp_server` | **Entrypoint B**: Stdlib MCP (`stdio`) server for coding/desktop agents |
| `api2action-worker` | `python3 -m api2action_agent.web_worker` | Persistent `stdin`/`stdout` JSON-RPC environment worker on target hosts |
| `api2action-targets` | `python3 -m api2action_agent.targets` | Manage saved local/SSH target aliases |
| `api2action-profiles` | `python3 -m api2action_agent.profiles` | Manage saved model API profiles |

## Configuring Model Profiles & Target Machines

Model profiles and SSH target aliases are stored locally under `~/.config/api2action/` (`0600` permissions, never committed to Git):

```sh
# 1. Save a model profile on the entrypoint machine (leave key blank to read provider env vars at runtime)
api2action-profiles add lab --provider openai --model YOUR_MODEL --base https://YOUR_HOST/v1
api2action-profiles list

# 2. Save named SSH target aliases for offline GPU or robot hosts (Machine B needs no internet or API keys)
api2action-targets add sim \
  --ssh gpu-server --env mujoco-piper \
  --remote-python ~/miniconda3/envs/mujoco/bin/python \
  --remote-dir ~/code/api2action-agent
api2action-targets list
api2action-targets remove sim
```

Every `--target` flag across Entrypoints A, B, and C accepts **four target formats**:
1. **Saved alias**: e.g. `sim` (managed via `api2action-targets`).
2. **SSH URI**: `ssh://[user@]host[:port]/<env>?python=<remote_python>&dir=<remote_dir>` (optional `&gl=egl|osmesa` and `&scene=/path/to/scene.xml`).
3. **Inline SSH flags** (on `runner` and `mcp_server`): `--ssh gpu-server --remote-python ... --remote-dir ... --target mujoco-piper`.
4. **Local in-process target**: built-in key (`mujoco-piper`, `mujoco`, `piper`, `libero-spatial-piper`) or custom Python factory (`module.path:callable`, e.g., `examples.counter:Counter`).

## Entrypoint A: Browser Console (`web_console`)

Mount any local environment, saved target alias, or `ssh://` worker URI—model requests always originate from the entrypoint machine running `web_console`:

```sh
# Local simulation or hardware
api2action-web --target mujoco-piper --port 8765

# Multi-target switcher from a laptop without GPU
api2action-web \
  --target 'Sim PiPER=sim' \
  --target 'Tabletop=ssh://gpu-server/mujoco?python=~/miniconda3/envs/mujoco/bin/python' \
  --port 8765

# Multi-console HTTP dashboard aggregator
api2action-web --port 8767 \
  --endpoint 'Sim Arm=http://sim-host:8765' \
  --endpoint 'Hardware Arm=http://robot-host:8765'
```

Console features:
- **Agent Mode & Manual Mode**: Submit natural-language instructions using saved profiles, or switch to Manual Mode to test individual tools via auto-generated forms without model credentials.
- **Live Inspection & Local HTTP API**: Inspect live JPEG camera views, serialized model payloads, system prompts, and SOP playbooks in the browser, or drive the console programmatically via `GET /api/status`, `GET /api/profiles`, `POST /api/tool`, `POST /api/agent`, `POST /api/reset`, and `POST /api/stop`.

## Entrypoint B: External Agents via MCP Server + Skill (`mcp_server`)

Start the stdlib MCP server over `stdio` (supports both newline-delimited and `Content-Length` JSON-RPC framing) so **Claude Code, Codex, Gemini, Antigravity, or Cursor** acts as the multimodal brain while `Controller` enforces all safety guardrails:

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

- Omit `--target` to connect or switch targets dynamically at runtime via `select_target(target=...)`; pass `--no-inline-images` if a host prefers reading local JPG file paths (`image_paths`) over inline base64 `image/jpeg` blocks.
- Pair with [`skills/api2action/SKILL.md`](skills/api2action/SKILL.md) for closed-loop visual verification habits.

| Exposed MCP Tool | Description |
| --- | --- |
| `select_target` | Connect or switch to any local environment, saved alias, or `ssh://` remote worker |
| `start_task` | Record instruction, initialize `[TaskState]`, reset/observe target, and return initial views |
| `reset_scene` | Reset simulation scene (or re-observe hardware) and clear blind/stall counters |
| `get_status` | Return `[TaskState]` header, sanitized sensor state, active target, and saved image paths |
| `read_playbook` | Load task SOP playbooks (`grasp_slender_object`, `place_and_release`, `singularity_recovery`) |
| `finish` | Complete task (`status='success'|'blocked'`, `summary=...`), gated by fresh-view `FinishGate` |
| `<env tools>` | All tools exposed by the connected target (`state`, `capture_views`, `preset`, `move`, `rotate`, `grip`, etc.) |

## Entrypoint C: Terminal CLI & Interactive REPL (`runner`)

Run a single instruction from scripts/CI or omit the instruction for an interactive REPL:

```sh
# Local run
MUJOCO_GL=egl api2action --target mujoco-piper --profile lab \
  "Pick up the red block and place it on the target zone"

# Cross-machine run: Machine A calls model API, Machine B runs GPU simulation over SSH
api2action --target sim --profile lab --verify \
  "Pick up the red block and place it on the target zone"

# Interactive REPL with inline SSH flags
api2action --ssh gpu-server \
  --remote-python ~/miniconda3/envs/mujoco/bin/python --target mujoco-piper --profile lab
```

Interactive REPL slash commands:

| Command | Description |
| --- | --- |
| `/help` | List all interactive REPL commands |
| `/status` | Show active target, model, `[TaskState]` header, sanitized state, and latest image paths |
| `/observe` | Capture fresh camera views onto local disk and refresh `[TaskState]` |
| `/reset` | Reset simulation scene (or re-observe hardware) and clear conversation history |
| `/playbooks` | List task SOP playbooks registered by the active target |
| `/tool <name> [json]` | Execute one tool directly through `Controller` (e.g., `/tool state {}`) |
| `/targets` / `/target <spec>` | List targets or hot-switch to another local or `ssh://` target |
| `/profiles` / `/profile <name>` | List or hot-switch the active model profile |
| `/exit` or `/quit` | Close target connection cleanly and exit |

CLI flags: `--max-steps N` (default `30`), `--max-blind-actions N` (default `2`), `--verify` (enable independent Level-2 visual verifier), `--timeout SEC` (default `300` or `API2ACTION_HTTP_TIMEOUT`), `--reasoning-effort LEVEL` (optional OpenAI `low|medium|high` or `API2ACTION_REASONING_EFFORT`), `--no-stream` (disable default SSE streaming or set `API2ACTION_STREAM=0`), `--output DIR` (default `trajectories/`). Pressing `Ctrl-C` records `interrupted.active` before closing so operators can inspect hardware state before resuming.

## Custom Environments, Worker Protocol & Evaluation

- **Custom `BaseEnv`**: Implement `api2action_agent.base.BaseEnv` (`describe()`, `observe()`, `reset()`, `call_tool(name, args)`, `close()`) and pass `your_module:create_env` to `--target` locally or over SSH.
- **Direct `web_worker`**: Run `api2action-worker mujoco-piper` or `api2action-worker piper` for raw newline-delimited JSON-RPC over `stdin`/`stdout`.
- **Trajectory Evaluation & Unit Tests**:
  ```sh
  python3 -m api2action_agent.eval_summary trajectories/
  PYTHONPATH=. python3 -m unittest discover -s tests -v
  ```
