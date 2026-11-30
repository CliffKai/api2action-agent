"""Six-axis PiPER driven by MuJoCo position actuators and hierarchical null-space IK."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from api2action_agent.piper_motion import MAX_MOVE_TILT_DEG, yaw_rotation_tilt_limit

from .mujoco_env import MuJoCoEnv

# Position and orientation acceptance tolerances for hierarchical IK.
STRICT_POS_TOL_M = 0.0003       # 0.3 mm
STRICT_ROT_TOL_RAD = 0.004      # ~0.23 deg
RELAXED_POS_TOL_MM = 0.6        # 0.6 mm
RELAXED_YAW_TOL_DEG = 1.0       # 1.0 deg
MAX_SEED_JUMP_DEG = 70.0        # Continuity guard against sudden branch flips
WAYPOINT_STEP_M = 0.02          # 2 cm Cartesian sub-waypoints
WAYPOINT_YAW_RAD = math.radians(15.0)
MAX_WAYPOINTS = 6


@dataclass(frozen=True)
class IKSolution:
    q: Any
    mode: str          # "strict" | "min_tilt" | "pos_only"
    pos_err_mm: float
    tilt_deg: float
    yaw_err_deg: float


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _tilt_deg(mat) -> float:
    import numpy as np
    return math.degrees(math.acos(float(np.clip(mat[2, 2], -1.0, 1.0))))


def _yaw_rad(mat) -> float:
    return math.atan2(float(mat[1, 0]), float(mat[0, 0]))


def _yaw_err_deg(mat, target_yaw: float) -> float:
    return math.degrees(abs(_wrap_angle(_yaw_rad(mat) - target_yaw)))


def _dls_pinv(J, damp: float):
    import numpy as np
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (damp ** 2) * np.eye(m))


class SimPiperEnv(MuJoCoEnv):
    def __init__(self, **kwargs):
        super().__init__(scene_path=Path(__file__).with_name("mujoco_assets") / "piper" / "scene.xml", **kwargs)

    def describe(self):
        spec = super().describe()
        spec.system_prompt = (
            spec.system_prompt
            .replace("4-DoF Cartesian tabletop robot", "six-axis AgileX PiPER")
            .replace("image-up = +X forward, image-left = +Y left", "oblique view from behind and to the right")
            + "\n- PiPER kinematics: `move` is position-priority—keeps the gripper strictly vertical whenever "
            "joint limits allow, automatically applies the minimum physically required tilt when wrist joint J5 "
            "reaches its +/-70 deg limit (common when lifting above Z~120 mm or near the base), and self-rights "
            "back to vertical when returning toward the workspace center. Keep horizontal radius >= 100 mm from "
            "the base column (X=0, Y=0); wrist yaw is bounded by J6 (+/-120 deg relative to base J1)."
        )
        for tool in spec.tools:
            if tool.name == "move":
                tool.description = (
                    "Move end-effector relatively in base frame (+X forward, +Y left, +Z up). "
                    "Position-priority: preserves upright gripper orientation whenever PiPER joint limits allow, "
                    "and smoothly applies minimal tilt if J5 saturates (e.g. high Z or near-base lifts). "
                    "Provide at least one nonzero signed component among forward_cm, left_cm, up_cm; "
                    "combined 3D vector length at most 10 cm. Target must stay inside workspace "
                    "(X:[50,450]mm, Y:[-250,250]mm, Z:[20,350]mm, horizontal radius >=100 mm from base)."
                )
            elif tool.name == "rotate_yaw":
                tool.description = (
                    "Rotate the gripper around the vertical +Z axis by a relative signed angle in degrees "
                    "while holding XYZ position. Single step must be nonzero within [-45, 45] deg; "
                    "reachable yaw is bounded by wrist joint J6 (+/-120 deg relative to base J1)."
                )
        return spec

    def _bind_controls(self):
        import numpy as np
        model = self._model
        joints = [model.joint(f"joint{i}") for i in range(1, 7)]
        self._q = np.array([j.qposadr.item() for j in joints])
        self._v = np.array([j.dofadr.item() for j in joints])
        self._limits = model.jnt_range[[j.id for j in joints]]
        self._arms = [model.actuator("act_" + j.name).id for j in joints]
        fingers = ("finger_left", "finger_right")
        self._qpos_idx = {name: model.joint(name).qposadr.item() for name in fingers}
        self._act_idx = {"act_" + name: model.actuator("act_" + name).id for name in fingers}
        self._fingers = list(self._act_idx.values())
        self._tcp = model.site("tcp").id
        self._ik_data = self._mj.MjData(model)

    def _joint_margin_warnings(self, q_rad, threshold_deg: float = 8.0) -> list[str]:
        import numpy as np
        q_deg = np.degrees(q_rad)
        lo_deg = np.degrees(self._limits[:, 0])
        hi_deg = np.degrees(self._limits[:, 1])
        warns = []
        for i in range(6):
            low_m = float(q_deg[i] - lo_deg[i])
            high_m = float(hi_deg[i] - q_deg[i])
            if high_m <= threshold_deg:
                warns.append(f"J{i+1}:+{high_m:.1f}deg_to_{hi_deg[i]:.0f}")
            elif low_m <= threshold_deg:
                warns.append(f"J{i+1}:-{low_m:.1f}deg_to_{lo_deg[i]:.0f}")
        return warns

    def _rot_err_world(self, current_mat, target_yaw: float):
        import numpy as np
        c, s = math.cos(target_yaw), math.sin(target_yaw)
        target_mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        quat = np.empty(4)
        self._mj.mju_mat2Quat(quat, (target_mat @ current_mat.T).ravel())
        rot_err = np.empty(3)
        self._mj.mju_quat2Vel(rot_err, quat, 1.0)
        return rot_err

    @staticmethod
    def _tilt_err_world(current_mat):
        import numpy as np
        z_cur = current_mat[:, 2]
        z_des = np.array([0.0, 0.0, 1.0])
        cross = np.cross(z_cur, z_des)
        sin_a = float(np.linalg.norm(cross))
        cos_a = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
        if sin_a < 1e-8:
            return np.zeros(3)
        return (cross / sin_a) * math.atan2(sin_a, cos_a)

    def _nominal_seed(self, target, yaw: float):
        import numpy as np
        j1 = math.atan2(float(target[1]), float(target[0]))
        # On PiPER, gripper_base flips local Z so TCP yaw ~ J1 - J6.
        j6 = _wrap_angle(j1 - yaw)
        seed = np.array([j1, 1.1, -1.3, 0.0, 0.6, j6], dtype=float)
        return np.clip(seed, self._limits[:, 0], self._limits[:, 1])

    def _solve_strict_pass(self, target, yaw: float, seed, max_iters: int = 100) -> tuple[bool, IKSolution]:
        import numpy as np
        mj, model, sim = self._mj, self._model, self._ik_data
        sim.qpos[:] = self._data.qpos
        sim.qpos[self._q] = np.clip(seed, self._limits[:, 0], self._limits[:, 1])
        jac = np.empty((6, model.nv))

        for _ in range(max_iters):
            mj.mj_forward(model, sim)
            pos_err = target - sim.site_xpos[self._tcp]
            cur_mat = sim.site_xmat[self._tcp].reshape(3, 3)
            rot_err = self._rot_err_world(cur_mat, yaw)
            pos_norm = float(np.linalg.norm(pos_err))
            rot_norm = float(np.linalg.norm(rot_err))
            if pos_norm < STRICT_POS_TOL_M and rot_norm < STRICT_ROT_TOL_RAD:
                return True, IKSolution(
                    q=sim.qpos[self._q].copy(),
                    mode="strict",
                    pos_err_mm=pos_norm * 1000.0,
                    tilt_deg=_tilt_deg(cur_mat),
                    yaw_err_deg=_yaw_err_deg(cur_mat, yaw),
                )
            mj.mj_jacSite(model, sim, jac[:3], jac[3:], self._tcp)
            J = jac[:, self._v]
            err = np.r_[pos_err, rot_err]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            q_cur = sim.qpos[self._q]
            blocked = ((q_cur >= self._limits[:, 1] - 1e-6) & (dq > 0)) | (
                (q_cur <= self._limits[:, 0] + 1e-6) & (dq < 0)
            )
            if np.any(blocked):
                Ja = J.copy()
                Ja[:, blocked] = 0.0
                dq = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(6), err)
            mdq = float(np.max(np.abs(dq)))
            if mdq < 1e-6:
                break
            if mdq > 0.15:
                dq = dq * (0.15 / mdq)
            sim.qpos[self._q] = np.clip(q_cur + dq, self._limits[:, 0], self._limits[:, 1])

        mj.mj_forward(model, sim)
        pos_err = target - sim.site_xpos[self._tcp]
        cur_mat = sim.site_xmat[self._tcp].reshape(3, 3)
        return False, IKSolution(
            q=sim.qpos[self._q].copy(),
            mode="strict",
            pos_err_mm=float(np.linalg.norm(pos_err)) * 1000.0,
            tilt_deg=_tilt_deg(cur_mat),
            yaw_err_deg=_yaw_err_deg(cur_mat, yaw),
        )

    def _solve_nullspace_pass(
        self,
        target,
        yaw: float,
        seed,
        *,
        lock_yaw: bool,
        max_iters: int = 140,
    ) -> IKSolution:
        """Task-priority null-space IK with active-set joint-limit projection.

        - lock_yaw=True : Primary = [XYZ (3), yaw (1)], Secondary = minimize tilt toward upright.
        - lock_yaw=False: Primary = [XYZ (3)], Secondary = minimize full orientation error (tilt + yaw).
        """
        import numpy as np
        mj, model, sim = self._mj, self._model, self._ik_data
        sim.qpos[:] = self._data.qpos
        sim.qpos[self._q] = np.clip(seed, self._limits[:, 0], self._limits[:, 1])
        jac = np.empty((6, model.nv))

        best_q = sim.qpos[self._q].copy()
        best_key = (float("inf"), float("inf"))

        for _ in range(max_iters):
            mj.mj_forward(model, sim)
            pos_err = target - sim.site_xpos[self._tcp]
            cur_mat = sim.site_xmat[self._tcp].reshape(3, 3)
            pos_mm = float(np.linalg.norm(pos_err)) * 1000.0
            t_deg = _tilt_deg(cur_mat)
            y_deg = _yaw_err_deg(cur_mat, yaw)

            primary_cost = max(0.0, pos_mm - 0.3) + (max(0.0, y_deg - 0.5) * 0.5 if lock_yaw else 0.0)
            secondary_cost = t_deg + (0.0 if lock_yaw else 0.2 * y_deg)
            key = (primary_cost, secondary_cost)
            if key < best_key:
                best_key = key
                best_q = sim.qpos[self._q].copy()

            mj.mj_jacSite(model, sim, jac[:3], jac[3:], self._tcp)
            J = jac[:, self._v]
            q_cur = sim.qpos[self._q]
            dyaw = _wrap_angle(yaw - _yaw_rad(cur_mat))

            if lock_yaw:
                J1 = np.vstack([J[:3], 0.1 * J[5:6]])
                e1 = np.r_[pos_err, 0.1 * dyaw]
                J2 = J[3:5]
                e2 = 0.35 * self._tilt_err_world(cur_mat)[:2]
            else:
                J1 = J[:3]
                e1 = pos_err
                J2 = J[3:6]
                e2 = 0.35 * self._rot_err_world(cur_mat, yaw)

            free = np.ones(6, dtype=bool)
            dq = np.zeros(6)
            for _pass in range(2):
                J1_f = J1.copy()
                J1_f[:, ~free] = 0.0
                J1_pinv = _dls_pinv(J1_f, damp=0.005)
                dq1 = J1_pinv @ e1
                N1 = np.eye(6) - J1_pinv @ J1_f
                N1[:, ~free] = 0.0
                N1[~free, :] = 0.0
                J2_n = J2 @ N1
                J2_pinv = _dls_pinv(J2_n, damp=0.08)
                dq2 = N1 @ (J2_pinv @ (e2 - J2 @ dq1))
                dq = dq1 + dq2
                blocked = ((q_cur >= self._limits[:, 1] - 1e-6) & (dq > 0)) | (
                    (q_cur <= self._limits[:, 0] + 1e-6) & (dq < 0)
                )
                if not np.any(blocked & free):
                    break
                free &= ~blocked

            mdq = float(np.max(np.abs(dq)))
            if mdq < 1e-5 and pos_mm < RELAXED_POS_TOL_MM:
                break
            if mdq > 0.15:
                dq = dq * (0.15 / mdq)
            sim.qpos[self._q] = np.clip(q_cur + dq, self._limits[:, 0], self._limits[:, 1])

        sim.qpos[self._q] = best_q
        mj.mj_forward(model, sim)
        pos_mm = float(np.linalg.norm(target - sim.site_xpos[self._tcp])) * 1000.0
        cur_mat = sim.site_xmat[self._tcp].reshape(3, 3)
        return IKSolution(
            q=best_q,
            mode="min_tilt" if lock_yaw else "pos_only",
            pos_err_mm=pos_mm,
            tilt_deg=_tilt_deg(cur_mat),
            yaw_err_deg=_yaw_err_deg(cur_mat, yaw),
        )

    def _solve_hierarchical(
        self,
        target,
        yaw: float,
        seed,
        *,
        allow_yaw_relax: bool = True,
        max_tilt_deg: float = MAX_MOVE_TILT_DEG,
        enforce_continuity: bool = True,
    ) -> IKSolution:
        import numpy as np
        seed_arr = np.asarray(seed, dtype=float)

        def _continuous(q_cand) -> bool:
            if not enforce_continuity:
                return True
            return float(np.max(np.abs(np.degrees(q_cand - seed_arr)))) <= MAX_SEED_JUMP_DEG

        # Tier 1: Strict upright 6-DoF from current seed.
        ok, sol1 = self._solve_strict_pass(target, yaw, seed_arr)
        if ok and _continuous(sol1.q):
            return sol1

        # Tier 2: Exact XYZ + exact yaw, minimizing tilt in the null space.
        sol2 = self._solve_nullspace_pass(target, yaw, seed_arr, lock_yaw=True)
        if (
            sol2.pos_err_mm <= RELAXED_POS_TOL_MM
            and sol2.yaw_err_deg <= RELAXED_YAW_TOL_DEG
            and sol2.tilt_deg <= max_tilt_deg
            and _continuous(sol2.q)
        ):
            return sol2

        # Tier 2b: Try nominal seed in case current seed was stuck in a local minimum.
        nom_seed = self._nominal_seed(target, yaw)
        sol2_nom = self._solve_nullspace_pass(target, yaw, nom_seed, lock_yaw=True)
        if (
            sol2_nom.pos_err_mm <= RELAXED_POS_TOL_MM
            and sol2_nom.yaw_err_deg <= RELAXED_YAW_TOL_DEG
            and sol2_nom.tilt_deg <= max_tilt_deg
            and _continuous(sol2_nom.q)
        ):
            return sol2_nom

        # Tier 3 (move only): Exact XYZ, minimizing tilt + yaw drift in the 3-DoF null space.
        if allow_yaw_relax:
            sol3 = self._solve_nullspace_pass(target, yaw, seed_arr, lock_yaw=False)
            if sol3.pos_err_mm <= RELAXED_POS_TOL_MM and sol3.tilt_deg <= max_tilt_deg and _continuous(sol3.q):
                return sol3
            sol3_nom = self._solve_nullspace_pass(target, yaw, nom_seed, lock_yaw=False)
            if sol3_nom.pos_err_mm <= RELAXED_POS_TOL_MM and sol3_nom.tilt_deg <= max_tilt_deg and _continuous(sol3_nom.q):
                return sol3_nom

        # Build an informative diagnostic error describing the physical cause.
        best_fail = sol2 if sol2.pos_err_mm <= sol2_nom.pos_err_mm else sol2_nom
        warns = self._joint_margin_warnings(best_fail.q, threshold_deg=2.5)
        detail = f" (saturated: {', '.join(warns)})" if warns else ""
        r_mm = math.hypot(float(target[0]), float(target[1])) * 1000.0
        if not allow_yaw_relax and (any(w.startswith("J6:") for w in warns) or best_fail.tilt_deg > max_tilt_deg):
            raise ValueError(
                f"PiPER cannot reach target yaw {math.degrees(yaw):.1f} deg at this position without "
                f"excessive tilt ({best_fail.tilt_deg:.1f} deg > {max_tilt_deg:.0f} deg) or hitting wrist J6 limit{detail}."
            )
        if r_mm < 100.0 and best_fail.pos_err_mm > RELAXED_POS_TOL_MM:
            raise ValueError(
                f"Target is too close to the PiPER base column (horizontal radius {r_mm:.0f} mm < 100 mm; "
                f"residual {best_fail.pos_err_mm:.1f} mm){detail}."
            )
        raise ValueError(
            f"PiPER IK cannot reach target XYZ={np.round(target * 1000.0, 1).tolist()} mm within joint limits "
            f"(pos_err={best_fail.pos_err_mm:.1f} mm, tilt={best_fail.tilt_deg:.1f} deg){detail}."
        )

    def _solve(self, target, yaw, seed):
        """Solve PiPER IK and return 6 joint angles in radians (position-priority hierarchical IK)."""
        sol = self._solve_hierarchical(target, float(yaw), seed, allow_yaw_relax=True, enforce_continuity=False)
        return sol.q

    def _reset_sim(self):
        import numpy as np
        self._mj.mj_resetData(self._model, self._data)
        q = self._solve(np.array([.22, 0, .10]), 0., [0, 1.1, -1.5, 0, .6, 0])
        self._data.qpos[self._q] = self._data.ctrl[self._arms] = q
        self._data.qpos[list(self._qpos_idx.values())] = .0325
        self._data.ctrl[self._fingers] = .0325
        self._last_stalled = False
        self._mj.mj_forward(self._model, self._data)
        self._mj.mj_step(self._model, self._data, nstep=100)

    def _current_pose(self):
        frame = self._data.site_xmat[self._tcp].reshape(3, 3)
        yaw = math.degrees(_yaw_rad(frame))
        return (*self._data.site_xpos[self._tcp], yaw, 1000 * sum(self._data.qpos[list(self._qpos_idx.values())]))

    def _snapshot(self):
        import numpy as np
        state = super()._snapshot()
        r = self._data.site_xmat[self._tcp].reshape(3, 3)
        roll = round(math.degrees(math.atan2(r[2, 1], r[2, 2])), 1)
        pitch = round(math.degrees(math.asin(np.clip(-r[2, 0], -1, 1))), 1)
        state["xyz_mm_rpy_deg"][3:5] = [0.0 if roll == 0.0 else roll, 0.0 if pitch == 0.0 else pitch]
        q_rad = self._data.qpos[self._q]
        state["joint_deg"] = np.degrees(q_rad).round(1).tolist()
        warns = self._joint_margin_warnings(q_rad)
        if warns:
            state["joint_margin_warn"] = ",".join(warns)
        return state

    def _step_gripper(self, *, half_open: float, ramp_steps: int = 100, settle_steps: int = 140) -> None:
        """Ramp only the finger actuators while holding the current arm joint targets fixed."""
        import numpy as np
        opening = self._data.ctrl[self._fingers].copy()
        steps = max(1, ramp_steps)
        for alpha in np.linspace(0.0, 1.0, steps):
            self._data.ctrl[self._fingers] = opening + alpha * (half_open - opening)
            self._mj.mj_step(self._model, self._data)
        self._mj.mj_step(self._model, self._data, nstep=settle_steps)

    def _step_to_target(
        self,
        *,
        tx: float,
        ty: float,
        tz: float,
        tyaw: float,
        half_open: float,
        ramp_steps: int,
        settle_steps: int,
        allow_yaw_relax: bool = True,
    ) -> dict[str, Any] | None:
        import numpy as np
        self._mj.mj_forward(self._model, self._data)
        p_start = self._data.site_xpos[self._tcp].copy()
        m_start = self._data.site_xmat[self._tcp].reshape(3, 3)
        yaw_start = _yaw_rad(m_start)
        cur_tilt = _tilt_deg(m_start)

        p_end = np.array([tx, ty, tz], dtype=float)
        dist = float(np.linalg.norm(p_end - p_start))
        dyaw = _wrap_angle(tyaw - yaw_start)

        max_tilt = (
            MAX_MOVE_TILT_DEG
            if allow_yaw_relax
            else yaw_rotation_tilt_limit(cur_tilt)
        )

        # Subdivide into Cartesian waypoints (~2 cm / 15 deg) to keep the path straight and joint-continuous.
        n_wp = max(
            1,
            min(
                MAX_WAYPOINTS,
                int(math.ceil(max(dist / WAYPOINT_STEP_M, abs(dyaw) / WAYPOINT_YAW_RAD))),
            ),
        )
        waypoints = [self._data.ctrl[self._arms].copy()]
        q_prev = self._data.qpos[self._q].copy()
        final_sol: IKSolution | None = None
        for i in range(1, n_wp + 1):
            a = i / n_wp
            p_wp = p_start + a * (p_end - p_start)
            y_wp = _wrap_angle(yaw_start + a * dyaw)
            sol = self._solve_hierarchical(
                p_wp,
                y_wp,
                q_prev,
                allow_yaw_relax=allow_yaw_relax,
                max_tilt_deg=max_tilt,
                enforce_continuity=True,
            )
            waypoints.append(sol.q)
            q_prev = sol.q
            final_sol = sol

        opening = self._data.ctrl[self._fingers].copy()
        steps_per_seg = max(10, ramp_steps // n_wp)
        total_steps = steps_per_seg * n_wp
        step_i = 0
        for seg in range(n_wp):
            q0, q1 = waypoints[seg], waypoints[seg + 1]
            for k in range(1, steps_per_seg + 1):
                step_i += 1
                a_seg = k / steps_per_seg
                a_tot = step_i / total_steps
                self._data.ctrl[self._arms] = q0 + a_seg * (q1 - q0)
                self._data.ctrl[self._fingers] = opening + a_tot * (half_open - opening)
                self._mj.mj_step(self._model, self._data)
        self._mj.mj_step(self._model, self._data, nstep=settle_steps)

        if final_sol is not None and (final_sol.mode != "strict" or final_sol.tilt_deg > 0.5):
            return {
                "ik_mode": final_sol.mode,
                "orientation_relaxed": {
                    "tilt_deg": round(final_sol.tilt_deg, 2),
                    "yaw_drift_deg": round(final_sol.yaw_err_deg, 2),
                },
            }
        return {"ik_mode": "strict"}
