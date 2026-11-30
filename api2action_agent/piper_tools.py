"""Local PiPER function tools. CLI: piper_tools.py NAME '{"argument": value}'."""
import base64
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
if __package__:
    from .piper_ik import LOWER_LIMITS, UPPER_LIMITS, pose_difference, relative_target, solve_relative_target
else:
    from piper_ik import LOWER_LIMITS, UPPER_LIMITS, pose_difference, relative_target, solve_relative_target

_ORIG_RELATIVE_TARGET = relative_target

DEFAULT_CAN_PORT = os.getenv("API2ACTION_CAN_PORT", "can0")
DEFAULT_THIRD_PERSON_SERIAL = os.getenv("API2ACTION_THIRD_PERSON_SERIAL", "343223024597")
DEFAULT_WRIST_SERIAL = os.getenv("API2ACTION_WRIST_SERIAL", "401323028298")

# axis index, sign; angles are controller Euler components except wrist +/-.
MOVE = {"forward": (0, 1), "back": (0, -1), "left": (1, 1),
        "right": (1, -1), "up": (2, 1), "down": (2, -1)}
ROTATE = {"roll_positive": (3, 1), "roll_negative": (3, -1),
          "pitch_positive": (4, 1), "pitch_negative": (4, -1),
          "yaw_positive": (5, 1), "yaw_negative": (5, -1),
          "wrist_positive": (6, 1), "wrist_negative": (6, -1)}
HOME = np.array([6.302, 0, 0, 10.890, 25.744, -7.037])
CENTER = np.array([6.250, 35, -20, 10.854, 25.738, -7.104])
GRIP_ACTIONS = {"close": 0.0, "half_open": 35.0, "open": 65.0}
GRIP_CLOSE_EFFORT = 800
GRIP_HOLD_EFFORT = 500
GRIP_OPEN_EFFORT = 1000
GRIP_HOLD_PRELOAD_MM = 1.5
GRIP_ENABLE_GRACE_S = 0.6


def definition(name, description, properties):
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


def choices(values):
    return {"type": "string", "enum": list(values)}


TOOLS = [definition("move", "Relative base-frame endpoint displacement in cm. Forward +X, left +Y, up +Z.",
                    {"direction": choices(MOVE), "cm": {"type": "number", "exclusiveMinimum": 0}}),
         definition("rotate", "Relative Euler component or local wrist J6 rotation in degrees. "
                    "For wrist_positive/wrist_negative, degrees must be <= 25 and target J6 must stay in [-100, 130] deg.",
                    {"direction": choices(ROTATE), "degrees": {"type": "number", "exclusiveMinimum": 0}}),
         definition("grip", "Semantic gripper control. 'close' closes with limited torque and stops automatically "
                    "when clamped on an object (reporting stalled=true, grasped=true, then holds gently); "
                    "'open' opens fully to release or approach; 'half_open' opens halfway for tight spaces. "
                    "Always inspect post-grip views before lifting.",
                    {"action": choices(GRIP_ACTIONS)}),
         definition("capture_views", "Capture fresh RGB JPEGs (third_person and wrist). Read-only; call before precision alignment, "
                    "after errors, or before claiming completion.", {}),
         definition("state", "Read current enabled arm joint angles, end pose, and gripper opening. Read-only.", {}),
         definition("preset", "Move between tested home and working-center configurations. "
                    "Precondition: only callable when every joint is within 2 degrees of home or center; otherwise use move/rotate first.",
                    {"position": choices(["home", "center"])})]


def feedback(sdk):
    joints = sdk.GetArmJointMsgs()
    end = sdk.GetArmEndPoseMsgs()
    grip = sdk.GetArmGripperMsgs()
    status = sdk.GetArmStatus()
    if any(abs(time.time() - msg.time_stamp) > .3 for msg in (joints, end, grip, status)):
        raise RuntimeError("stale CAN feedback")
    a = status.arm_status
    if (a.ctrl_mode.value, a.arm_status.value, a.teach_status.value, a.err_code) != (1, 0, 0, 0):
        raise RuntimeError(
            f"Arm not ready for CAN control (ctrl_mode={a.ctrl_mode.name}, "
            f"arm_status={a.arm_status.name}, teach_status={a.teach_status.name}, err_code={a.err_code}). "
            f"Switch to CAN control mode and enable all 6 joints.\n{a}"
        )
    if sdk.GetArmEnableStatus() != [True] * 6:
        raise RuntimeError("six enabled drives required")
    q = [getattr(joints.joint_state, f"joint_{i}") / 1000 for i in range(1, 7)]
    pose = [getattr(end.end_pose, k + "_axis") / 1000 for k in ("X", "Y", "Z", "RX", "RY", "RZ")]
    g = grip.gripper_state
    return (np.array(q), np.array(pose), g.grippers_angle / 1000,
            g.grippers_effort / 1000, g.status_code, grip.time_stamp)


def read(sdk):
    return feedback(sdk)[:3]


def snapshot(q, pose, opening):
    snap = {"joint_deg": q.tolist(), "xyz_mm_rpy_deg": pose.tolist(), "opening_mm": opening}
    warns = []
    for i in range(6):
        low_m = float(q[i] - LOWER_LIMITS[i])
        high_m = float(UPPER_LIMITS[i] - q[i])
        if high_m <= 8.0:
            warns.append(f"J{i+1}:+{high_m:.1f}deg_to_{UPPER_LIMITS[i]:.0f}")
        elif low_m <= 8.0:
            warns.append(f"J{i+1}:-{low_m:.1f}deg_to_{LOWER_LIMITS[i]:.0f}")
    if warns:
        snap["joint_margin_warn"] = ",".join(warns)
    return snap


def validate(name, args):
    schema = next((t["parameters"] for t in TOOLS if t["name"] == name), None)
    if schema is None or type(args) != dict or set(args) != set(schema["required"]):
        raise ValueError("unknown tool or incorrect arguments; see schemas")
    for key, spec in schema["properties"].items():
        value = args[key]
        if "enum" in spec:
            if value not in spec["enum"]:
                raise ValueError(f"{key} must be one of {spec['enum']}")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        elif ("exclusiveMinimum" in spec and value <= spec["exclusiveMinimum"]) or not (
                spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf)):
            raise ValueError(f"{key} out of range")


def execute(sdk, name, args, *, trace=None):
    q, pose, opening, effort, status, last_stamp = feedback(sdk)
    result = {"tool": name, "args": args, "before": snapshot(q, pose, opening)}
    if name == "state":
        return dict(result, ok=True)
    target = q.copy()
    delta = np.zeros(6)
    grip_action = args.get("action") if name == "grip" else None
    width = GRIP_ACTIONS[grip_action] if grip_action is not None else opening
    wrist = False
    if name == "preset":
        target = CENTER if args["position"] == "center" else HOME
        if min(max(abs(q - CENTER)), max(abs(q - HOME))) > 2:
            raise ValueError("preset requires start within 2 degrees per joint of home or center")
    elif name == "move" and "direction" not in args:
        delta[:3] = [10 * args.get(k, 0) for k in ("forward_cm", "left_cm", "up_cm")]
        if not 0 < np.linalg.norm(delta[:3]) <= 100:
            raise ValueError("move requires a nonzero displacement of at most 10 cm")
        if relative_target is not _ORIG_RELATIVE_TARGET:
            target = np.array(relative_target(q, pose, delta))
        else:
            target_list, actual_delta = solve_relative_target(q, pose, delta, max_rpy_relax_deg=8.0)
            target = np.array(target_list)
            if np.max(np.abs(actual_delta[3:])) > 0.05:
                result["orientation_relaxed_deg"] = np.round(actual_delta[3:], 2).tolist()
            delta = actual_delta
    elif name in ("move", "rotate"):
        axis, sign = (MOVE if name == "move" else ROTATE)[args["direction"]]
        wrist = axis == 6
        amount = args["cm"] * 10 if name == "move" else args["degrees"]
        if wrist:
            target[5] += sign * amount
            if not -100 <= target[5] <= 130 or amount > 25:
                raise ValueError("wrist target outside joint range or tested 25 degree increment")
        else:
            delta[axis] = sign * amount
            if relative_target is not _ORIG_RELATIVE_TARGET:
                target = np.array(relative_target(q, pose, delta))
            else:
                target_list, actual_delta = solve_relative_target(q, pose, delta, max_rpy_relax_deg=8.0)
                target = np.array(target_list)
                off_axes = [ax for ax in (3, 4, 5) if ax != axis]
                if np.max(np.abs(actual_delta[off_axes])) > 0.05:
                    result["orientation_relaxed_deg"] = np.round(actual_delta[3:], 2).tolist()
                delta = actual_delta
    result["joint_target_deg"] = target.tolist()
    result["opening_target_mm"] = width
    result["command_sent"] = False
    try:
        if name == "grip":
            if status & 0x3f:
                raise RuntimeError(f"gripper fault: {status:#x}")
            effort_cmd = GRIP_CLOSE_EFFORT if grip_action == "close" else GRIP_OPEN_EFFORT
            sdk.GripperCtrl(round(width * 1000), effort_cmd, 0x03, 0)
        else:
            sdk.ModeCtrl(1, 1, 5, 0)
            sdk.JointCtrl(*np.rint(target * 1000).astype(int).tolist())
        result["command_sent"] = True
        stable = None
        start = time.monotonic()
        window = []
        moved = False
        if trace is not None:
            trace.append((0., opening, effort, status))
        deadline = start + 20
        while time.monotonic() < deadline:
            time.sleep(.04)
            actual, end, g, effort, status, stamp = feedback(sdk)
            now = time.monotonic()
            change = pose_difference(end, pose)
            result.update(after=snapshot(actual, end, g), delta_xyz_mm_rpy_deg=np.round(change, 3).tolist())
            if np.any(actual < np.minimum(q, target) - 1) or np.any(actual > np.maximum(q, target) + 1):
                raise RuntimeError("joint excursion")
            reached = max(abs(actual-target)) < .22
            if name == "grip":
                if stamp <= last_stamp:
                    continue
                last_stamp = stamp
                if status & 0x3f:
                    raise RuntimeError(f"gripper fault: {status:#x}")
                if not (status & 0x40):
                    if ((now - start) >= GRIP_ENABLE_GRACE_S
                            and abs(g - opening) < .5
                            and abs(effort) < .2
                            and abs(g - width) > 1.5):
                        raise RuntimeError(f"gripper disabled or faulted: {status:#x}")
                if trace is not None:
                    trace.append((now - start, g, effort, status))
                result.update(opening_mm=g, effort_nm=effort, stalled=False, grasped=False)
                moved |= opening - g >= .5
                if grip_action == "close" and g - width > 1.5:
                    window.append((stamp, g, abs(effort)))
                    while len(window) > 1 and stamp - window[1][0] >= .3:
                        window.pop(0)
                    widths = [sample[1] for sample in window]
                    loaded = min(sample[2] for sample in window) >= .2
                    if (stamp - window[0][0] >= .3 and max(widths) - min(widths) < .2
                            and (moved or loaded)):
                        result["stalled"] = True
                        result["grasped"] = True
                        hold_mm = max(0.0, g - GRIP_HOLD_PRELOAD_MM)
                        sdk.GripperCtrl(round(hold_mm * 1000), GRIP_HOLD_EFFORT, 0x01, 0)
                        break
                else:
                    window.clear()
                reached = reached and abs(g - width) <= 1.5
            if reached:
                if stable is None:
                    stable = time.monotonic()
                if time.monotonic() - stable >= .35:
                    break
            else:
                stable = None
        else:
            raise RuntimeError("feedback did not settle before timeout")
        if name != "preset":
            error = pose_difference(change, delta)
            if max(abs(error[:3])) > (1.5 if name == "move" else 1) or (not wrist and max(abs(error[3:])) > .7):
                raise RuntimeError("endpoint tolerance exceeded")
            if name == "move" and np.linalg.norm(delta[:3]) >= 2:
                if np.dot(change[:3], delta[:3]) <= 0:
                    raise RuntimeError("requested displacement not confirmed")
            if name == "rotate":
                measured = actual[5]-q[5] if wrist else change[axis]
                if sign * measured <= 0:
                    raise RuntimeError("requested direction not confirmed")
        return dict(result, ok=True)
    except Exception as exc:
        return dict(result, ok=False, error=str(exc))


def camera_nodes():
    nodes = {}
    for node in Path("/dev").glob("video[0-9]*"):
        props = subprocess.check_output(
            ["udevadm", "info", "-q", "property", "-n", str(node)], text=True
        )
        fields = dict(line.split("=", 1) for line in props.splitlines() if "=" in line)
        if (fields.get("ID_USB_INTERFACE_NUM") == "03"
                and ":capture:" in fields.get("ID_V4L_CAPABILITIES", "")):
            nodes[fields.get("ID_SERIAL_SHORT")] = node
    return nodes


def capture_views():
    import cv2

    nodes = camera_nodes()
    images = []
    for view, serial in [("third_person", DEFAULT_THIRD_PERSON_SERIAL), ("wrist", DEFAULT_WRIST_SERIAL)]:
        if serial not in nodes:
            raise RuntimeError(f"{view} RGB camera {serial} unavailable")
        camera = cv2.VideoCapture(str(nodes[serial]), cv2.CAP_V4L2)
        try:
            for _ in range(12):  # Allow auto-exposure to settle.
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError(f"{view} camera {serial} failed to read")
        finally:
            camera.release()
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError(f"{view} JPEG encoding failed")
        encoded = base64.b64encode(jpeg).decode("ascii")
        images.append({"view": view, "serial": serial,
                       "image_url": "data:image/jpeg;base64," + encoded})
    return {"ok": True, "tool": "capture_views", "images": images}


def call(name, args):
    validate(name, args)
    with (Path.home() / ".api2action-piper.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if name == "capture_views":
            return capture_views()
        from piper_sdk import C_PiperInterface_V2
        sdk = C_PiperInterface_V2(DEFAULT_CAN_PORT)
        sdk.ConnectPort(piper_init=False)
        try:
            time.sleep(.5)
            return execute(sdk, name, args)
        finally:
            sdk.DisconnectPort()


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["schemas"]:
            print(json.dumps(TOOLS))
            sys.exit(0)
        name, arguments = sys.argv[1:]
        with contextlib.redirect_stdout(sys.stderr):
            response = call(name, json.loads(arguments))
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    print(json.dumps(response))
    sys.exit(0 if response["ok"] else 1)
