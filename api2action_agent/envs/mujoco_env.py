"""Lightweight MuJoCo tabletop manipulation environment implementing BaseEnv."""
from __future__ import annotations

import io
import math
import os
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Any

try:
    from typing import Self
except ImportError:
    Self = Any  # type: ignore[assignment]

from ..base import BaseEnv, CameraView, EnvSpec, Observation, PlaybookSpec, ToolResult, ToolSpec

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent / "mujoco_assets" / "tabletop_scene.xml"

# Workspace bounds in meters: X forward, Y left, Z up (table at Z = 0).
WS_X_M = (0.05, 0.45)
WS_Y_M = (-0.25, 0.25)
WS_Z_M = (0.02, 0.35)
YAW_LIMIT_DEG = (-180.0, 180.0)
GRIP_LIMIT_MM = (0.0, 80.0)
MUJOCO_GRIP_ACTIONS = {"close": 0.0, "half_open": 40.0, "open": 75.0}
MAX_MOVE_CM = 10.0
MAX_YAW_STEP_DEG = 45.0

INIT_POSE_M = (0.22, 0.0, 0.20)
INIT_YAW_RAD = 0.0
INIT_OPENING_MM = 65.0

CAMERAS = ("third_person", "wrist")

TABLETOP_PLAYBOOK = PlaybookSpec(
    name="tabletop_pick_and_place",
    summary="Recovery checklist for aligning, grasping, lifting, and releasing tabletop objects.",
    content=(
        "# Tabletop Pick-and-Place Checklist\n\n"
        "1. **Coarse XY approach**: Use `third_person` to move above the target at safe clearance before descending.\n"
        "2. **Fine alignment**: Use `wrist` view to center the graspable rim or body between the jaws with <=3 cm steps.\n"
        "3. **Visual descent**: Keep jaws open (`open` or `half_open`) and descend until the fingertips flank the object's "
        "graspable section cleanly in both views (do not rely on a fixed Z across different object shapes).\n"
        "4. **Grasp & verify**: Call `grip(action='close')` and require `grasped=true` plus visual confirmation in `wrist` "
        "before lifting. If `grasped=false`, open jaws, realign visually, and retry.\n"
        "5. **Lift, transport & release**: Lift vertically to clear obstacles, move above the target region, descend "
        "smoothly until just above the surface, call `grip(action='open')`, lift clear, and verify visually."
    ),
)


def _error_hint(name: str, error: str) -> str:
    msg = (error or "").lower()
    if "session closed" in msg:
        return "Environment session is closed. Open MuJoCoEnv with a `with` block before calling tools."
    if name == "move" and any(term in msg for term in ("nonzero", "at most 10 cm", "finite", "unexpected")):
        return (
            "Provide at least one nonzero finite number among forward_cm, left_cm, up_cm "
            "with combined 3D vector length <= 10 cm."
        )
    if any(term in msg for term in ("j6", "wrist", "yaw limit")):
        return (
            "Wrist joint J6 reached its rotation limit at this arm position. "
            "Rotate in the opposite direction or use a smaller yaw step."
        )
    if any(term in msg for term in ("base column", "too close to base")):
        return (
            "Target is too close to the robot base column (keep horizontal radius >= 100 mm). "
            "Move slightly outward (+X or +/-Y) before retrying."
        )
    if any(term in msg for term in ("ik", "joint limit", "joint_margin", "margin", "unreachable")):
        return (
            "PiPER 6-DoF IK could not reach that target within physical joint limits. "
            "Move closer to the reachable tabletop region (radius 110-430 mm) or reduce step size before retrying."
        )
    if "outside workspace" in msg or "workspace" in msg:
        return (
            "Target exceeds Cartesian workspace bounds (X:[50,450]mm, Y:[-250,250]mm, Z:[20,350]mm). "
            "Issue a smaller step inside bounds."
        )
    if name == "rotate_yaw":
        return (
            "Pass a nonzero finite `degrees` within [-45, 45] so target yaw stays in [-180, 180] deg."
        )
    if name == "grip":
        return "Pass `action` as one of 'close', 'open', or 'half_open'."
    if "endpoint tolerance exceeded" in msg:
        return (
            "End-effector could not reach the exact target (likely physical contact with the table or an object). "
            "Lift slightly or reduce step size before retrying."
        )
    return f"Tool {name} failed. Inspect the error and retry with adjusted parameters."


def _ensure_gl_backend(gl_backend: str | None) -> None:
    if gl_backend:
        os.environ["MUJOCO_GL"] = gl_backend
    elif sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"


class MuJoCoEnv(BaseEnv):
    """Lightweight headless MuJoCo tabletop manipulation environment."""

    def __init__(
        self,
        *,
        scene_path: Path | str | None = None,
        width: int = 480,
        height: int = 360,
        jpeg_quality: int = 85,
        auto_capture: bool = False,
        gl_backend: str | None = None,
    ) -> None:
        self.scene_path = Path(scene_path) if scene_path is not None else DEFAULT_SCENE_PATH
        self.width = int(width)
        self.height = int(height)
        self.jpeg_quality = int(jpeg_quality)
        self.auto_capture = auto_capture
        self.gl_backend = gl_backend

        self._mj: Any = None
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self._qpos_idx: dict[str, int] = {}
        self._act_idx: dict[str, int] = {}
        self._last_stalled: bool = False

    def describe(self) -> EnvSpec:
        tools = [
            ToolSpec(
                name="state",
                description="Read current end-effector pose (xyz_mm_rpy_deg), gripper opening_mm, and workspace limits. Read-only.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                checkpoint=False,
                mutates_state=False,
            ),
            ToolSpec(
                name="capture_views",
                description="Render fresh RGB camera images from third_person and wrist cameras. Read-only.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                checkpoint=False,
                mutates_state=False,
            ),
            ToolSpec(
                name="move",
                description=(
                    "Move end-effector relatively in base frame (+X forward, +Y left, +Z up). "
                    "Provide at least one nonzero signed component among forward_cm, left_cm, up_cm; "
                    "combined 3D vector length at most 10 cm. Target must stay inside workspace "
                    "(X:[50,450]mm, Y:[-250,250]mm, Z:[20,350]mm). Use small steps (<=3 cm) near the table or objects."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        k: {"type": "number", "minimum": -MAX_MOVE_CM, "maximum": MAX_MOVE_CM}
                        for k in ("forward_cm", "left_cm", "up_cm")
                    },
                },
                checkpoint=False,
                mutates_state=True,
            ),
            ToolSpec(
                name="rotate_yaw",
                description=(
                    "Rotate the gripper around the vertical +Z axis by a relative signed angle in degrees. "
                    "Single step must be nonzero within [-45, 45] deg; total yaw must remain in [-180, 180] deg."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "degrees": {"type": "number", "minimum": -MAX_YAW_STEP_DEG, "maximum": MAX_YAW_STEP_DEG}
                    },
                    "required": ["degrees"],
                },
                checkpoint=False,
                mutates_state=True,
            ),
            ToolSpec(
                name="grip",
                description=(
                    "Semantic parallel gripper control: 'close' closes until clamped on an object, "
                    "'open' opens fully to release or approach, and 'half_open' opens halfway for tight spaces. "
                    "Checkpoint tool: automatically returns fresh camera views and reports `grasped`/`stalled` "
                    "(true when jaws clamp an object)."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "action": {"type": "string", "enum": list(MUJOCO_GRIP_ACTIONS)}
                    },
                    "required": ["action"],
                },
                checkpoint=True,
                mutates_state=True,
            ),
        ]
        system_prompt = (
            "Simulated 4-DoF Cartesian tabletop robot with a symmetric parallel gripper in MuJoCo.\n"
            "- Base frame: +X forward, +Y left, +Z up; tabletop surface is at Z = 0 mm.\n"
            "- Safe workspace: X in [50, 450] mm, Y in [-250, 250] mm, Z in [20, 350] mm.\n"
            "- Cameras: `third_person` shows the full tabletop (image-up = +X forward, image-left = +Y left); "
            "`wrist` looks down between the jaws for fine alignment. Fresh views are returned automatically after "
            "motion when auto-capture is enabled, so do not redundantly call `capture_views` after every move.\n"
            "- Workflow: approach above target at safe Z -> align object between jaws in `wrist` view (<=3 cm steps) "
            "-> descend visually until fingers flank the graspable region -> `grip(action='close')` -> lift only if "
            "`grasped=true` and visually confirmed (otherwise `open`, realign, retry) -> transport, descend, `open`, "
            "retract, and visually confirm final placement."
        )
        return EnvSpec(system_prompt=system_prompt, tools=tools, playbooks=[TABLETOP_PLAYBOOK])

    def __enter__(self) -> Self:
        if self._model is not None:
            raise RuntimeError("session already open")
        _ensure_gl_backend(self.gl_backend)
        import mujoco

        self._mj = mujoco
        model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=self.height, width=self.width)

        self._model = model
        self._data = data
        self._renderer = renderer
        try:
            self._bind_controls()
            self._reset_sim()
        except Exception:
            self.close()
            raise
        return self

    def _bind_controls(self):
        model, mujoco = self._model, self._mj
        self._qpos_idx = {
            name: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in ("ee_x", "ee_y", "ee_z", "ee_yaw", "finger_left", "finger_right")
        }
        self._act_idx = {
            name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
            for name in ("act_x", "act_y", "act_z", "act_yaw", "act_finger_left", "act_finger_right")
        }

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
        self._model = None
        self._data = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._model is None or self._data is None or self._renderer is None:
            raise RuntimeError("session closed")

    def _reset_sim(self) -> None:
        self._mj.mj_resetData(self._model, self._data)
        x, y, z = INIT_POSE_M
        half_open = (INIT_OPENING_MM / 1000.0) / 2.0
        self._data.qpos[self._qpos_idx["ee_x"]] = x
        self._data.qpos[self._qpos_idx["ee_y"]] = y
        self._data.qpos[self._qpos_idx["ee_z"]] = z
        self._data.qpos[self._qpos_idx["ee_yaw"]] = INIT_YAW_RAD
        self._data.qpos[self._qpos_idx["finger_left"]] = half_open
        self._data.qpos[self._qpos_idx["finger_right"]] = half_open

        self._data.ctrl[self._act_idx["act_x"]] = x
        self._data.ctrl[self._act_idx["act_y"]] = y
        self._data.ctrl[self._act_idx["act_z"]] = z
        self._data.ctrl[self._act_idx["act_yaw"]] = INIT_YAW_RAD
        self._data.ctrl[self._act_idx["act_finger_left"]] = half_open
        self._data.ctrl[self._act_idx["act_finger_right"]] = half_open
        self._last_stalled = False

        self._mj.mj_forward(self._model, self._data)
        for _ in range(60):
            self._mj.mj_step(self._model, self._data)

    def _current_pose(self) -> tuple[float, float, float, float, float]:
        q = self._data.qpos
        x = float(q[self._qpos_idx["ee_x"]])
        y = float(q[self._qpos_idx["ee_y"]])
        z = float(q[self._qpos_idx["ee_z"]])
        yaw_deg = math.degrees(float(q[self._qpos_idx["ee_yaw"]]))
        opening_mm = (float(q[self._qpos_idx["finger_left"]]) + float(q[self._qpos_idx["finger_right"]])) * 1000.0
        return x, y, z, yaw_deg, opening_mm

    def _snapshot(self) -> dict[str, Any]:
        x, y, z, yaw_deg, opening_mm = self._current_pose()
        x_mm, y_mm, z_mm = round(x * 1000.0, 1), round(y * 1000.0, 1), round(z * 1000.0, 1)
        snap: dict[str, Any] = {
            "xyz_mm_rpy_deg": [x_mm, y_mm, z_mm, 0.0, 0.0, round(yaw_deg, 1)],
            "opening_mm": round(opening_mm, 1),
            "stalled": self._last_stalled,
            "workspace_mm": {
                "x": [int(WS_X_M[0] * 1000), int(WS_X_M[1] * 1000)],
                "y": [int(WS_Y_M[0] * 1000), int(WS_Y_M[1] * 1000)],
                "z": [int(WS_Z_M[0] * 1000), int(WS_Z_M[1] * 1000)],
            },
        }
        b_warns = []
        for axis, val, (lo, hi) in (("X", x_mm, (WS_X_M[0] * 1000, WS_X_M[1] * 1000)),
                                    ("Y", y_mm, (WS_Y_M[0] * 1000, WS_Y_M[1] * 1000)),
                                    ("Z", z_mm, (WS_Z_M[0] * 1000, WS_Z_M[1] * 1000))):
            if val - lo <= 30.0:
                b_warns.append(f"{axis}:{val - lo:.0f}mm_to_min({lo:.0f})")
            elif hi - val <= 30.0:
                b_warns.append(f"{axis}:{hi - val:.0f}mm_to_max({hi:.0f})")
        if b_warns:
            snap["boundary_warn"] = ",".join(b_warns)
        return snap

    def body_position_mm(self, body_name: str) -> list[float]:
        """Internal helper for tests/evaluation to query ground-truth body XYZ in mm."""
        self._require_open()
        bid = int(self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_BODY, body_name))
        if bid < 0:
            raise ValueError(f"unknown body: {body_name}")
        pos = self._data.xpos[bid]
        return [round(float(pos[i]) * 1000.0, 2) for i in range(3)]

    def _render_views(self) -> list[CameraView]:
        from PIL import Image

        self._require_open()
        self._mj.mj_forward(self._model, self._data)
        views: list[CameraView] = []
        for name in CAMERAS:
            self._renderer.update_scene(self._data, camera=name)
            rgb = self._renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=self.jpeg_quality)
            views.append(CameraView(name=name, jpeg_bytes=buf.getvalue(), captured_at_monotonic=time.monotonic()))
        return views

    def reset(self) -> Observation:
        self._require_open()
        self._reset_sim()
        return Observation(self._snapshot(), self._render_views())

    def observe(self) -> Observation:
        self._require_open()
        return Observation(self._snapshot(), self._render_views())

    def _step_to_target(
        self,
        *,
        tx: float,
        ty: float,
        tz: float,
        tyaw: float,
        half_open: float,
        ramp_steps: int = 120,
        settle_steps: int = 120,
        allow_yaw_relax: bool = True,
    ) -> dict[str, Any] | None:
        sx = float(self._data.ctrl[self._act_idx["act_x"]])
        sy = float(self._data.ctrl[self._act_idx["act_y"]])
        sz = float(self._data.ctrl[self._act_idx["act_z"]])
        syaw = float(self._data.ctrl[self._act_idx["act_yaw"]])
        sfl = float(self._data.ctrl[self._act_idx["act_finger_left"]])
        sfr = float(self._data.ctrl[self._act_idx["act_finger_right"]])

        steps = max(1, ramp_steps)
        for i in range(1, steps + 1):
            a = i / steps
            self._data.ctrl[self._act_idx["act_x"]] = sx + (tx - sx) * a
            self._data.ctrl[self._act_idx["act_y"]] = sy + (ty - sy) * a
            self._data.ctrl[self._act_idx["act_z"]] = sz + (tz - sz) * a
            self._data.ctrl[self._act_idx["act_yaw"]] = syaw + (tyaw - syaw) * a
            self._data.ctrl[self._act_idx["act_finger_left"]] = sfl + (half_open - sfl) * a
            self._data.ctrl[self._act_idx["act_finger_right"]] = sfr + (half_open - sfr) * a
            self._mj.mj_step(self._model, self._data)

        for _ in range(settle_steps):
            self._mj.mj_step(self._model, self._data)
        return None

    def _step_gripper(
        self,
        *,
        half_open: float,
        ramp_steps: int = 100,
        settle_steps: int = 140,
    ) -> None:
        """Ramp only the finger actuators while holding current arm joint/pose targets fixed."""
        sfl = float(self._data.ctrl[self._act_idx["act_finger_left"]])
        sfr = float(self._data.ctrl[self._act_idx["act_finger_right"]])
        steps = max(1, ramp_steps)
        for i in range(1, steps + 1):
            a = i / steps
            self._data.ctrl[self._act_idx["act_finger_left"]] = sfl + (half_open - sfl) * a
            self._data.ctrl[self._act_idx["act_finger_right"]] = sfr + (half_open - sfr) * a
            self._mj.mj_step(self._model, self._data)
        for _ in range(settle_steps):
            self._mj.mj_step(self._model, self._data)

    @staticmethod
    def _is_finite_number(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)

    def _exec_move(self, args: dict[str, Any]) -> ToolResult:
        if not isinstance(args, dict) or (set(args) - {"forward_cm", "left_cm", "up_cm"}):
            raise ValueError("unexpected move arguments; expected forward_cm, left_cm, up_cm")
        dx_cm = float(args.get("forward_cm", 0.0)) if self._is_finite_number(args.get("forward_cm", 0.0)) else math.nan
        dy_cm = float(args.get("left_cm", 0.0)) if self._is_finite_number(args.get("left_cm", 0.0)) else math.nan
        dz_cm = float(args.get("up_cm", 0.0)) if self._is_finite_number(args.get("up_cm", 0.0)) else math.nan
        if not all(math.isfinite(v) for v in (dx_cm, dy_cm, dz_cm)):
            raise ValueError("move components must be finite numbers")
        norm_cm = math.sqrt(dx_cm**2 + dy_cm**2 + dz_cm**2)
        if norm_cm < 1e-6:
            raise ValueError("move requires a nonzero displacement")
        if norm_cm > MAX_MOVE_CM + 1e-6:
            raise ValueError(f"move displacement {norm_cm:.2f} cm exceeds limit (at most 10 cm)")

        before = self._snapshot()
        cx, cy, cz, cyaw_deg, _ = self._current_pose()
        tx = cx + dx_cm / 100.0
        ty = cy + dy_cm / 100.0
        tz = cz + dz_cm / 100.0
        if not (WS_X_M[0] - 1e-6 <= tx <= WS_X_M[1] + 1e-6):
            raise ValueError(f"target X={tx*1000:.1f}mm outside workspace [{WS_X_M[0]*1000:.0f}, {WS_X_M[1]*1000:.0f}]mm")
        if not (WS_Y_M[0] - 1e-6 <= ty <= WS_Y_M[1] + 1e-6):
            raise ValueError(f"target Y={ty*1000:.1f}mm outside workspace [{WS_Y_M[0]*1000:.0f}, {WS_Y_M[1]*1000:.0f}]mm")
        if not (WS_Z_M[0] - 1e-6 <= tz <= WS_Z_M[1] + 1e-6):
            raise ValueError(f"target Z={tz*1000:.1f}mm outside workspace [{WS_Z_M[0]*1000:.0f}, {WS_Z_M[1]*1000:.0f}]mm")

        tx = min(max(tx, WS_X_M[0]), WS_X_M[1])
        ty = min(max(ty, WS_Y_M[0]), WS_Y_M[1])
        tz = min(max(tz, WS_Z_M[0]), WS_Z_M[1])
        half_open = float(self._data.ctrl[self._act_idx["act_finger_left"]])
        ramp = max(60, int(norm_cm * 25))
        step_meta = self._step_to_target(
            tx=tx,
            ty=ty,
            tz=tz,
            tyaw=math.radians(cyaw_deg),
            half_open=half_open,
            ramp_steps=ramp,
            settle_steps=100,
            allow_yaw_relax=True,
        )

        after = self._snapshot()
        ax, ay, az, _, _ = self._current_pose()
        err_mm = math.sqrt((ax - tx) ** 2 + (ay - ty) ** 2 + (az - tz) ** 2) * 1000.0
        delta = [round(after["xyz_mm_rpy_deg"][i] - before["xyz_mm_rpy_deg"][i], 2) for i in range(6)]
        data: dict[str, Any] = {
            "command_sent": True,
            "before": before,
            "after": after,
            "delta_xyz_mm_rpy_deg": delta,
            "target_xyz_mm": [round(tx * 1000.0, 2), round(ty * 1000.0, 2), round(tz * 1000.0, 2)],
            "position_error_mm": round(err_mm, 2),
        }
        if step_meta:
            data.update(step_meta)
        views = self._render_views() if self.auto_capture else []
        if err_mm > 8.0:
            err = f"endpoint tolerance exceeded ({err_mm:.1f} mm > 8.0 mm)"
            return ToolResult(False, data=data, views=views, error=err, hint=_error_hint("move", err))
        return ToolResult(True, data=data, views=views)

    def _exec_rotate_yaw(self, args: dict[str, Any]) -> ToolResult:
        if not isinstance(args, dict) or set(args) != {"degrees"}:
            raise ValueError("rotate_yaw requires only `degrees`")
        deg = args["degrees"]
        if not self._is_finite_number(deg):
            raise ValueError("rotate_yaw degrees must be a finite number")
        deg = float(deg)
        if abs(deg) < 1e-6:
            raise ValueError("rotate_yaw degrees must be nonzero")
        if abs(deg) > MAX_YAW_STEP_DEG + 1e-6:
            raise ValueError(f"rotate_yaw step {deg:.1f} deg exceeds [-45, 45] deg")

        before = self._snapshot()
        cx, cy, cz, cyaw_deg, _ = self._current_pose()
        target_deg = cyaw_deg + deg
        if not (YAW_LIMIT_DEG[0] - 1e-6 <= target_deg <= YAW_LIMIT_DEG[1] + 1e-6):
            raise ValueError(f"target yaw {target_deg:.1f} deg outside [-180, 180] deg")

        half_open = float(self._data.ctrl[self._act_idx["act_finger_left"]])
        step_meta = self._step_to_target(
            tx=cx,
            ty=cy,
            tz=cz,
            tyaw=math.radians(target_deg),
            half_open=half_open,
            ramp_steps=max(50, int(abs(deg) * 3)),
            settle_steps=80,
            allow_yaw_relax=False,
        )
        after = self._snapshot()
        delta = [round(after["xyz_mm_rpy_deg"][i] - before["xyz_mm_rpy_deg"][i], 2) for i in range(6)]
        data: dict[str, Any] = {
            "command_sent": True,
            "before": before,
            "after": after,
            "delta_xyz_mm_rpy_deg": delta,
        }
        if step_meta:
            data.update(step_meta)
        views = self._render_views() if self.auto_capture else []
        return ToolResult(True, data=data, views=views)

    def _exec_grip(self, args: dict[str, Any]) -> ToolResult:
        if not isinstance(args, dict) or set(args) != {"action"}:
            raise ValueError("grip requires only `action`")
        action = args["action"]
        if action not in MUJOCO_GRIP_ACTIONS:
            raise ValueError(f"grip action must be one of {list(MUJOCO_GRIP_ACTIONS)}")
        mm = MUJOCO_GRIP_ACTIONS[action]

        before = self._snapshot()
        _, _, _, _, prev_open_mm = self._current_pose()
        target_half = min(max((mm / 1000.0) / 2.0, 0.0), 0.04)
        self._step_gripper(
            half_open=target_half,
            ramp_steps=100,
            settle_steps=140,
        )

        _, _, _, _, after_open_mm = self._current_pose()
        closing = action == "close" and mm < prev_open_mm - 1.0
        force_l = abs(float(self._data.actuator_force[self._act_idx["act_finger_left"]]))
        force_r = abs(float(self._data.actuator_force[self._act_idx["act_finger_right"]]))
        residual_mm = after_open_mm - mm
        stalled = bool(closing and residual_mm >= 3.0 and (force_l + force_r) >= 1.0)
        # Keep ctrl at target_half (0.0 on close) rather than backing off to after_open_mm - 2 mm:
        # MuJoCo finger actuators already enforce forcerange, and continuous preload prevents
        # tapered or thin rims (e.g. curved bowl rims) from slipping out during lift.
        self._last_stalled = stalled

        after = self._snapshot()
        data = {
            "command_sent": True,
            "before": before,
            "after": after,
            "action": action,
            "target_mm": round(mm, 2),
            "opening_mm": round(after_open_mm, 2),
            "stalled": stalled,
            "grasped": stalled,
            "clamp_force_n": round(force_l + force_r, 2),
        }
        return ToolResult(True, data=data, views=self._render_views())

    def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        data: dict[str, Any] = {"command_sent": False}
        try:
            self._require_open()
            if name == "state":
                if args:
                    raise ValueError("state takes no arguments")
                return ToolResult(True, data={"command_sent": False, "after": self._snapshot()})
            if name == "capture_views":
                if args:
                    raise ValueError("capture_views takes no arguments")
                return ToolResult(True, data={"command_sent": False}, views=self._render_views())
            if name == "move":
                return self._exec_move(args)
            if name == "rotate_yaw":
                return self._exec_rotate_yaw(args)
            if name == "grip":
                return self._exec_grip(args)
            raise ValueError(f"unknown tool: {name}")
        except Exception as exc:
            err = str(exc)
            return ToolResult(False, data=data, error=err, hint=_error_hint(name, err))

    def state(self) -> ToolResult:
        return self.call_tool("state", {})

    def capture_views(self) -> ToolResult:
        return self.call_tool("capture_views", {})

    def move(self, *, forward_cm: float = 0.0, left_cm: float = 0.0, up_cm: float = 0.0) -> ToolResult:
        return self.call_tool("move", dict(forward_cm=forward_cm, left_cm=left_cm, up_cm=up_cm))

    def rotate_yaw(self, *, degrees: float) -> ToolResult:
        return self.call_tool("rotate_yaw", dict(degrees=degrees))

    def grip(self, *, action: str) -> ToolResult:
        return self.call_tool("grip", dict(action=action))
