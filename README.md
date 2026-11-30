# API2Action Agent

A Python tool-calling loop for multimodal environments. A session combines an environment, a model adapter, action guards, observation history, and an optional visual completion check.

## Offline example

From the repository root, run:

```sh
python3 -m examples.counter
```

The example calls a read-only environment tool and prints `Counter reads 7.`. It runs with Python 3.9+ and the standard library. To use the package in another project, install with `python3 -m pip install -e .`.

## Integrating an environment

Implement the environment methods in `api2action_agent.base.BaseEnv`. Describe tools with JSON schemas, return state and named JPEG views as observations, and return a ToolResult for each call. The caller manages the environment lifecycle and supplies an existing output directory and a writable text log to Session.

A model adapter implements `respond(spec, history, images, *, system_prompt, tools)` and returns a Reply. Each tool call supplies an id, name, and args dictionary. Return text with an empty calls list to request completion. See examples/counter.py for a complete interaction.

## Saved model APIs

Install the package, then add one profile per endpoint. The command prompts for the key and prints a profile ID. List profiles to see their IDs and names.

```sh
python3 -m api2action_agent.profiles add lab --provider openai --model YOUR_MODEL --base https://YOUR_HOST/v1
python3 -m api2action_agent.profiles list
```

Use a unique name or the printed ID when constructing a session:

```python
from api2action_agent import Session
from api2action_agent.profiles import select

session = Session(env, select("lab"), directory, log, max_steps=30)
session.run(instruction)
```

Profiles are stored in ~/.config/api2action/profiles.json. A supplied key is saved locally in plaintext with owner-only file permissions. Leave it blank to read OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY at runtime.

## Browser console

From the standalone repository root, start the included counter environment:

```sh
python3 -m api2action_agent.web_console --env examples.counter:Counter --host 0.0.0.0 --port 8765
```

Open `http://SERVER_ADDRESS:8765` on each device. Connect the environment, then choose a saved API profile or save one under 模型连接. Refresh an already-open page to see profiles added on another device. Browsers share one server-side environment, session and profile store. The SDK and CLI running under that server account use the same profiles. To deploy your own environment, replace `examples.counter:Counter` with an importable module and zero-argument factory implementing the environment contract.

To switch between consoles already running on separate ports or machines, start one dashboard on a free port. Use addresses reachable from the operator's browser. For example:

```sh
python3 -m api2action_agent.web_console --host 0.0.0.0 --port 8767 \
  --endpoint 'Sim Arm=http://sim-host:8765' \
  --endpoint 'Tabletop Sim=http://sim-host:8766' \
  --endpoint 'Hardware Arm=http://robot-host:8765'
```

Open port 8767, choose the environment, and use its connection controls. Substitute the actual hostnames or IP addresses and the hardware console port. Each service keeps its own connection and running task when you switch views. To stop an Agent, use that environment's stop button. The dashboard embeds the existing consoles, so its endpoints must permit framing and an HTTPS dashboard should use HTTPS endpoints.

For factories accessible to one Python process, repeat `--env 'Display name=module:factory'`. Select a name and click **切换环境** to release the current connection and open the selected environment. All browsers using that process share the active connection.

## Trajectory evaluation and tests

Summarize saved `trajectory.jsonl` logs offline:

```sh
python3 -m api2action_agent.eval_summary trajectories/
```

Run the standalone unit test suite:

```sh
PYTHONPATH=. python3 -m unittest discover -s tests -v
```
