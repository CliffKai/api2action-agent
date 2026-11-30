"""Persistent PiPER session on the SocketCAN/V4L2 host."""
from __future__ import annotations

import fcntl
import math
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

try:
    from typing import Self
except ImportError:
    Self = Any  # type: ignore[assignment]

from ..base import BaseEnv, CameraView, EnvSpec, Observation, ToolResult, ToolSpec
from ..prompt import load_playbooks
from .. import piper_tools as hw

READ_ONLY_TOOLS = frozenset({"state", "capture_views"})
PLAYBOOKS_DIR = Path(__file__).resolve().parent.parent / "playbooks"


def _error_hint(name: str, error: str) -> str:
    msg = (error or "").lower()
    if "within 2 degrees" in msg:
        return ("Current joints are too far from home/center for preset(). "
                "Call capture_views and move incrementally with move()/rotate() instead.")
    if "nonzero displacement" in msg or "at most 10 cm" in msg or "move components" in msg:
        return ("Provide at least one nonzero finite number among forward_cm, left_cm, up_cm "
                "with combined vector length <= 10 cm.")
    if "wrist target outside" in msg:
        return ("Keep wrist_positive/wrist_negative <= 25 deg per call and target J6 within [-100, 130] deg. "
                "Call state() to check the current J6 angle.")
    if "endpoint tolerance exceeded" in msg:
        return ("Arm could not reach the exact Cartesian target (possible contact or workspace boundary). "
                "Call capture_views, reduce step size, or adjust wrist pitch.")
    if "joint excursion" in msg:
        return ("Unexpected joint deviation occurred. Call capture_views and state() to verify physical clearance "
                "before issuing another motion.")
    if name == "grip" and ("must be one of" in msg or "incorrect arguments" in msg):
        return "Use grip(action='close'), grip(action='open'), or grip(action='half_open')."
    if "gripper" in msg:
        return ("Check gripper status with state() and capture_views; call grip(action='open') before retrying if jammed.")
    if "teaching_mode" in msg or "can control mode" in msg or "stale can" in msg or "enabled drives" in msg or "session closed" in msg:
        return ("Controller is not in CAN control mode or drives are disabled. "
                "Stop and ask the user to switch the arm to CAN control mode and enable all 6 joints.")
    if "timeout" in msg or "did not settle" in msg:
        return ("Motion did not settle before timeout. Call state() and capture_views to inspect actual pose "
                "before deciding the next action.")
    if "upper" in msg or "lower" in msg or "margin" in msg:
        return ("Joint limit reached (see error for exact joint and remaining margin). Do NOT push further in that direction; "
                "use rotate(pitch_negative/pitch_positive, 5-10 deg) to free wrist margin or reduce step size to 1-2 cm.")
    if "ik" in msg or "singular" in msg or "unreachable" in msg or "no acceptable local joint target" in msg:
        if "j4 step" in msg or "j6 step" in msg:
            return ("Wrist singularity near J5=0 deg caused a large J4/J6 jump. "
                    "Use move(up_cm=5) or move(up_cm=6) to move J5 smoothly across 0 deg before retrying pitch rotation, "
                    "or reduce the rotation angle.")
        if "j2 step" in msg or "j3 step" in msg:
            return ("Large shoulder/elbow step (often near home J2=0/J3=0 boundary). "
                    "Split the move into smaller 3-4 cm increments instead of a single large displacement.")
        return ("Target pose is near a wrist singularity or joint-step limit. "
                "Call state() and capture_views(), then adjust wrist pitch (5-10 deg) or move in smaller steps (1-2 cm).")
    return (f"Tool {name} failed. Check command_sent and error details, then call capture_views or state() "
            "before retrying with adjusted parameters.")


class PiperEnv(BaseEnv):
    def __init__(self, *, can_port: str = hw.DEFAULT_CAN_PORT,
                 third_person_serial: str = hw.DEFAULT_THIRD_PERSON_SERIAL,
                 wrist_serial: str = hw.DEFAULT_WRIST_SERIAL,
                 auto_capture: bool = False) -> None:
        self.enable_on_connect = False
        self.last_grip_trace = []
        self.port = can_port
        self.serials = {"third_person": third_person_serial, "wrist": wrist_serial}
        self.auto_capture = auto_capture
        self.resources = None
        self.sdk = None
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = {}
        self.camera_error = None

    def describe(self) -> EnvSpec:
        tools = [
            ToolSpec(
                t["name"],
                t["description"],
                t["parameters"],
                checkpoint=(t["name"] == "grip"),
                mutates_state=(t["name"] not in READ_ONLY_TOOLS),
            )
            for t in hw.TOOLS
        ]
        tools[0].parameters = {
            "type": "object", "additionalProperties": False,
            "properties": {k: {"type": "number", "minimum": -10, "maximum": 10}
                           for k in ("forward_cm", "left_cm", "up_cm")}}
        tools[0].description += (
            " Provide at least one nonzero signed component; combined length at most 10 cm. "
            "Use small steps (<=3 cm) near the table or target."
        )
        return EnvSpec(
            "Single AgileX PiPER 6-DoF arm. Base frame: +X forward, +Y left, +Z up.\n"
            "- Cameras: use third_person for coarse approach and clearance, and wrist to center the jaws. "
            "Fresh views are returned automatically after motion when auto-capture is enabled, so do not redundantly "
            "call capture_views after every move.\n"
            "- Startup: if state shows at_home=true (near J2=0, J3=0), ALWAYS call preset(position='center') as your "
            "first motion before any move/rotate. Before reaching low over the table, tilt downward with small "
            "pitch_negative steps while watching clearance.\n"
            "- Grasp & place: align visually in wrist view (<=3 cm steps), keep jaws open while descending to flank "
            "the object, then call grip(action='close'). Lift ONLY when grasped=true (stalled=true) and wrist view "
            "confirms the object is held; if grasped=false, open jaws, realign visually, and retry. After releasing "
            "at the target, lift clear and visually verify before finishing.",
            tools,
            playbooks=load_playbooks(PLAYBOOKS_DIR),
        )

    def __enter__(self) -> Self:
        from piper_sdk import C_PiperInterface_V2

        if self.resources is not None:
            raise RuntimeError("session already open")
        with ExitStack() as stack:
            lock = stack.enter_context((Path.home() / ".api2action-piper.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sdk = C_PiperInterface_V2(self.port)
            stack.callback(sdk.DisconnectPort)
            sdk.ConnectPort(piper_init=False)
            if self.enable_on_connect:
                from ..piper_startup import enable_at_current_pose
                enable_at_current_pose(sdk)
            deadline = time.monotonic() + 2
            while True:
                try:
                    hw.read(sdk)
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.02)
            nodes = hw.camera_nodes()
            self.stop.clear()
            self.latest.clear()
            self.camera_error = None
            threads = []
            stack.callback(self._stop_cameras, threads)
            for name, serial in self.serials.items():
                thread = threading.Thread(target=self._reader, args=(name, nodes[serial]))
                thread.start()
                threads.append(thread)
            self._frames(time.monotonic(), timeout=6)
            self.resources = stack.pop_all()
            self.sdk = sdk
        return self

    def _reader(self, name, node):
        try:
            import cv2
            camera = cv2.VideoCapture(str(node), cv2.CAP_V4L2)
            try:
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                camera.set(cv2.CAP_PROP_FPS, 60)
                count = 0
                failures = 0
                while not self.stop.is_set():
                    try:
                        ok, frame = camera.read()
                        stamp = camera.get(cv2.CAP_PROP_POS_MSEC) / 1000 if ok else 0
                    except cv2.error:
                        ok = False
                    if not ok or not 0 <= time.monotonic() - stamp < .3:
                        failures += 1
                        if failures >= 8:
                            raise RuntimeError(f"{name}: 8 consecutive missing or stale frames")
                        self.stop.wait(1 / 60)
                        continue
                    failures = 0
                    count += 1
                    if count >= 12:
                        with self.condition:
                            self.latest[name] = (stamp, frame)
                            self.condition.notify_all()
            finally:
                camera.release()
        except Exception as exc:
            with self.condition:
                self.camera_error = str(exc)
                self.condition.notify_all()

    def _stop_cameras(self, threads):
        self.stop.set()
        for thread in threads:
            thread.join()

    def _frames(self, mark, timeout=1):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.camera_error is not None or all(
                    name in self.latest and self.latest[name][0] >= mark for name in self.serials),
                timeout)
            if self.camera_error or not ready:
                raise RuntimeError(self.camera_error or "timed out waiting for fresh RGB frames")
            return [(name, *self.latest[name]) for name in self.serials]

    def _views(self, mark):
        import cv2
        views = []
        for name, stamp, frame in self._frames(mark):
            ok, jpeg = cv2.imencode(".jpg", frame)
            if not ok:
                raise RuntimeError(f"{name}: JPEG encoding failed")
            views.append(CameraView(name, jpeg.tobytes(), stamp))
        return views

    def observe(self) -> Observation:
        if self.sdk is None:
            raise RuntimeError("session closed")
        q, pose, opening = hw.read(self.sdk)
        snap = hw.snapshot(q, pose, opening)
        if max(abs(q - hw.HOME)) <= 2.0:
            snap["at_home"] = True
        return Observation(snap, self._views(time.monotonic()))

    def reset(self) -> Observation:
        return self.observe()

    def close(self) -> None:
        if self.resources is not None:
            try:
                self.resources.close()
            finally:
                self.resources = self.sdk = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def call_tool(self, name, args) -> ToolResult:
        data = {"command_sent": False}
        try:
            if self.sdk is None:
                raise RuntimeError("session closed")
            if name == "move":
                if not isinstance(args, dict) or args.keys() - {
                        "forward_cm", "left_cm", "up_cm"}:
                    raise ValueError("expected signed forward_cm, left_cm or up_cm")
                if any(type(v) not in (float, int) or not math.isfinite(v) for v in args.values()):
                    raise ValueError("move components must be finite numbers")
            else:
                hw.validate(name, args)
            if name == "capture_views":
                return ToolResult(True, views=self._views(time.monotonic()))
            if name == "grip":
                self.last_grip_trace.clear()
            data = hw.execute(self.sdk, name, args, trace=self.last_grip_trace if name == "grip" else None)
            ok = data.pop("ok")
            error = data.pop("error", None)
            views = []
            if ok and name != "state" and (name == "grip" or self.auto_capture):
                views = self._views(time.monotonic())
            hint = None if ok else _error_hint(name, error or "")
            return ToolResult(ok, data, views, error, hint=hint)
        except Exception as exc:
            err = str(exc)
            return ToolResult(False, data, error=err, hint=_error_hint(name, err))

    def state(self) -> ToolResult:
        return self.call_tool("state", {})

    def capture_views(self) -> ToolResult:
        return self.call_tool("capture_views", {})

    def move(self, *, forward_cm: float = 0, left_cm: float = 0, up_cm: float = 0) -> ToolResult:
        return self.call_tool("move", dict(forward_cm=forward_cm, left_cm=left_cm, up_cm=up_cm))

    def rotate(self, *, direction: str, degrees: float) -> ToolResult:
        return self.call_tool("rotate", dict(direction=direction, degrees=degrees))

    def grip(self, *, action: Literal["close", "open", "half_open"]) -> ToolResult:
        return self.call_tool("grip", dict(action=action))

    def preset(self, *, position: Literal["home", "center"]) -> ToolResult:
        return self.call_tool("preset", dict(position=position))
