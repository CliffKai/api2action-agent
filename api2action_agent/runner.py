"""Run a local simulation or hardware environment with a multimodal model. Omit the instruction for a REPL."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from .profiles import select
from .providers import Model
from .session import Session, exposed_tools


def _create_piper_env():
    from .envs.piper_env import PiperEnv
    return PiperEnv(auto_capture=True)


def _create_mujoco_env():
    from .envs.mujoco_env import MuJoCoEnv
    return MuJoCoEnv(auto_capture=True)


def _create_sim_piper_env():
    from .envs.sim_piper import SimPiperEnv
    return SimPiperEnv(auto_capture=True)


ENV_REGISTRY = {
    "mujoco-piper": _create_sim_piper_env,
    "piper": _create_piper_env,
    "mujoco": _create_mujoco_env,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", nargs="?")
    parser.add_argument("--env", choices=sorted(ENV_REGISTRY), default="piper")
    parser.add_argument("--provider", choices=["openai", "claude", "gemini"],
                        default=os.getenv("API2ACTION_PROVIDER", "openai"))
    parser.add_argument("--profile", help="Saved API profile name or ID (overrides provider and model)")
    parser.add_argument("--model", default=os.getenv("API2ACTION_MODEL"))
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-blind-actions", type=int, default=2)
    parser.add_argument("--verify", action="store_true",
                        help="Enable independent visual verifier before finishing.")
    parser.add_argument("--output", type=Path, default=Path("trajectories"))
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.max_blind_actions < 1:
        parser.error("--max-blind-actions must be positive")
    try:
        model = select(args.profile) if args.profile else Model(args.provider, args.model)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{args.env}-", dir=args.output))
    print(directory.resolve() / "trajectory.jsonl", flush=True)
    with (directory / "trajectory.jsonl").open("x", encoding="utf8") as log:
        env = ENV_REGISTRY[args.env]()
        session = Session(env, model, directory, log, args.max_steps,
                          max_blind_actions=args.max_blind_actions, verify=args.verify,
                          max_thinking_turns=2)
        session.record("session", env=args.env, provider=model.provider, model=model.model,
                       max_steps=args.max_steps, max_blind_actions=args.max_blind_actions,
                       verify=args.verify)
        try:
            with env:
                try:
                    if args.instruction:
                        return 0 if session.run(args.instruction) else 1
                    while True:
                        try:
                            line = input("> ").strip()
                        except EOFError:
                            break
                        if line in ("/exit", "/quit"):
                            break
                        if line:
                            session.run(line)
                except KeyboardInterrupt:
                    session.record("interrupted", active=session.active, outcome="inspect feedback before resuming")
                    return 130
        except KeyboardInterrupt:
            session.record("interrupted", active=session.active)
            return 130
        except Exception as exc:
            session.record("error", error=str(exc), active=session.active)
            print(str(exc), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
