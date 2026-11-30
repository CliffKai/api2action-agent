"""Continuous MOVE_J return to the operator's home pose."""
from . import piper_tools as hw
from .base import ToolResult


def home_command(env, op):
    import numpy as np
    sdk = env.sdk
    joints, _, _ = hw.read(sdk)
    if not np.all(np.isfinite(joints)):
        raise ValueError("关节反馈无效")
    at_home = bool(np.max(np.abs(joints - hw.HOME)) <= .22)
    if op == "home_start" and not at_home:
        sdk.ModeCtrl(1, 1, 10, 0)
        sdk.JointCtrl(*np.rint(hw.HOME * 1000).astype(int).tolist())
    elif op == "home_hold":
        sdk.JointCtrl(*np.rint(joints * 1000).astype(int).tolist())
    return ToolResult(True, {"home": at_home})
