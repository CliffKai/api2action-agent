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
