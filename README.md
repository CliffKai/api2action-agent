# API2Action Agent

A lightweight Python embodied-agent framework bridging multimodal tool-calling models onto simulated and physical robotic arms. A session combines a pluggable environment (`BaseEnv`), a provider adapter (`OpenAI`, `Claude`, `Gemini`), action and stall guards, compact observation history, on-demand SOP playbooks, and a visual completion gate.

## Built-in environments

The core agent loop runs on Python 3.9+ with the standard library alone. Optional extras enable the built-in MuJoCo simulation and AgileX PiPER real-hardware environments:

| Environment key | Class | Description | Optional dependencies |
| --- | --- | --- | --- |
| `mujoco` | `api2action_agent.envs.mujoco_env:MuJoCoEnv` | 4-DoF Cartesian MuJoCo tabletop pick-and-place | `numpy`, `pillow`, `mujoco` (`pip install -e ".[sim]"`) |
| `mujoco-piper` | `api2action_agent.envs.sim_piper:SimPiperEnv` | 6-DoF AgileX PiPER in MuJoCo with hierarchical null-space IK | `numpy`, `pillow`, `mujoco` (`pip install -e ".[sim]"`) |
| `piper` | `api2action_agent.envs.piper_env:PiperEnv` | Physical 6-DoF AgileX PiPER over SocketCAN (`can0`) + dual V4L2 RGB cameras | `numpy`, `opencv-python`, `piper_sdk` (`pip install -e ".[piper]"`) |

 Hardware parameters can be overridden via environment variables (`API2ACTION_CAN_PORT`, `API2ACTION_THIRD_PERSON_SERIAL`, `API2ACTION_WRIST_SERIAL`). On headless Linux servers, MuJoCo automatically selects `MUJOCO_GL=egl` when `DISPLAY` is unset.

## Offline example (standard library only)

From the repository root, run:

```sh
python3 -m examples.counter
```

The example calls a read-only environment tool and prints `Counter reads 7.`. To install editable into an existing Python environment:

```sh
python3 -m pip install -e .
```

## Saved model APIs

Add one local profile per endpoint (stored locally in `~/.config/api2action/profiles.json` with `0600` permissions, never committed to git):

```sh
python3 -m api2action_agent.profiles add lab --provider openai --model YOUR_MODEL --base https://YOUR_HOST/v1
python3 -m api2action_agent.profiles list
```

Leave the key blank when prompted to read `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` from the runtime environment.

## Running simulation or real hardware from the CLI

Run a single instruction or omit the instruction for an interactive REPL:

```sh
# 6-DoF simulated PiPER in MuJoCo
MUJOCO_GL=egl python3 -m api2action_agent.runner --env mujoco-piper --profile lab "Pick up the red block and place it on the target zone"

# Physical AgileX PiPER arm (ensure CAN control mode and 6 drives enabled)
python3 -m api2action_agent.runner --env piper --profile lab "Pick up the banana and place it into the red plate"
```

Each run logs events and camera JPEGs to a fresh directory under `trajectories/` and prints the path to `trajectory.jsonl`.

## Persistent JSON-RPC worker (`web_worker`)

To control an environment persistently over `stdin`/`stdout` (for remote SSH consoles or external agent controllers without re-initializing cameras or CAN ports per step):

```sh
python3 -u -m api2action_agent.web_worker piper
python3 -u -m api2action_agent.web_worker mujoco-piper
```

Send newline-delimited JSON requests (`{"op": "describe"}`, `{"op": "observe"}`, `{"op": "tool", "name": "move", "args": {"forward_cm": 3}}`, `{"op": "reset"}`).

## Browser console

Launch a browser console directly for any built-in environment or custom `MODULE:FACTORY`:

```sh
# Built-in simulation or hardware environments
python3 -m api2action_agent.web_console --env mujoco-piper --host 127.0.0.1 --port 8765
python3 -m api2action_agent.web_console --env piper --host 127.0.0.1 --port 8765

# Multi-environment switcher or custom BaseEnv implementation
python3 -m api2action_agent.web_console --env 'Sim PiPER=mujoco-piper' --env 'Tabletop=mujoco' --port 8765
python3 -m api2action_agent.web_console --env examples.counter:Counter --port 8765
```

To aggregate multiple deployed consoles into one unified dashboard:

```sh
python3 -m api2action_agent.web_console --host 127.0.0.1 --port 8767 \
  --endpoint 'Sim Arm=http://sim-host:8765' \
  --endpoint 'Hardware Arm=http://robot-host:8765'
```

## Integrating a custom environment

Implement `api2action_agent.base.BaseEnv` (`describe()`, `observe()`, `reset()`, `call_tool(name, args)`). Describe tools with JSON schemas, return structured state and named JPEG `CameraView`s, and return a `ToolResult` for each call.

## Trajectory evaluation and tests

Summarize saved `trajectory.jsonl` logs offline:

```sh
python3 -m api2action_agent.eval_summary trajectories/
```

Run the test suite (runs pure-stdlib tests everywhere, and automatically runs MuJoCo physics and PiPER kinematics tests when `numpy`/`pillow`/`mujoco` are installed):

```sh
PYTHONPATH=. python3 -m unittest discover -s tests -v
```
