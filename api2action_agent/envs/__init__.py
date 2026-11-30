"""Built-in simulation and hardware manipulation environments."""
from __future__ import annotations


def create_piper_env():
    from .piper_env import PiperEnv
    return PiperEnv(auto_capture=True)


def create_mujoco_env():
    from .mujoco_env import MuJoCoEnv
    return MuJoCoEnv(auto_capture=True)


def create_sim_piper_env():
    from .sim_piper import SimPiperEnv
    return SimPiperEnv(auto_capture=True)


ENV_REGISTRY = {
    "mujoco-piper": create_sim_piper_env,
    "piper": create_piper_env,
    "mujoco": create_mujoco_env,
}

__all__ = [
    "ENV_REGISTRY",
    "create_piper_env",
    "create_mujoco_env",
    "create_sim_piper_env",
]
