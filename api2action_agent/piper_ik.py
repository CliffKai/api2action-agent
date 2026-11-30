"""Compute a local PiPER joint target from controller feedback. All angles in degrees."""
import numpy as np

LOWER_LIMITS = np.array([-150.0, 0.0, -170.0, -100.0, -65.0, -100.0])
UPPER_LIMITS = np.array([150.0, 180.0, 0.0, 100.0, 65.0, 130.0])
MAX_JOINT_STEP_DEG = 32.0


def pose_difference(target, source):
    delta = target - source
    delta[3:] = (delta[3:] + 180) % 360 - 180
    return delta


def _dls_step(jacobian: np.ndarray, error: np.ndarray, damping: float) -> np.ndarray:
    jjt = jacobian @ jacobian.T + (damping ** 2) * np.eye(jacobian.shape[0])
    return jacobian.T @ np.linalg.solve(jjt, error)


def _solve_dls(
    forward,
    start: np.ndarray,
    target: np.ndarray,
    *,
    relax_axes: tuple[int, ...] = (),
    damping: float = 0.05,
    max_iters: int = 120,
) -> np.ndarray:
    q = start.copy()
    low_b = np.maximum(LOWER_LIMITS, start - MAX_JOINT_STEP_DEG)
    high_b = np.minimum(UPPER_LIMITS, start + MAX_JOINT_STEP_DEG)
    relax = bool(relax_axes)
    weights = np.ones(6)
    for ax in relax_axes:
        weights[ax] = 0.05
    strict_axes = [i for i in range(6) if i not in relax_axes]
    for _ in range(max_iters):
        pose = forward(q)
        error = pose_difference(target, pose)
        if not relax and np.max(np.abs(error)) < 0.005:
            break
        if relax and np.max(np.abs(error[strict_axes])) < 0.05 and np.max(np.abs(error[list(relax_axes)])) < 0.2:
            break
        jacobian = np.column_stack([
            pose_difference(forward(q + step), pose) / 0.001
            for step in np.eye(6) * 0.001
        ])
        w_jac = jacobian * weights[:, None]
        w_err = error * weights
        damp = 0.15 if relax else damping
        step = _dls_step(w_jac, w_err, damping=damp)
        if relax:
            blocked = ((q >= high_b - 1e-6) & (step > 0)) | ((q <= low_b + 1e-6) & (step < 0))
            if np.any(blocked):
                active_jac = w_jac.copy()
                active_jac[:, blocked] = 0.0
                step = _dls_step(active_jac, w_err, damping=damp)
        q = q + step / max(1.0, np.max(np.abs(step)) / 2.0)
        if relax:
            q = np.clip(q, low_b, high_b)
    return q


def _diagnose_rejection(start: np.ndarray, q: np.ndarray, pose_err: np.ndarray) -> str:
    if not np.isfinite(q).all():
        return "IK diverged (non-finite joint target)"
    issues = []
    for i in range(6):
        if q[i] < LOWER_LIMITS[i]:
            margin = start[i] - LOWER_LIMITS[i]
            issues.append(f"J{i+1}={q[i]:.1f} deg < lower {LOWER_LIMITS[i]:.0f} deg (current {start[i]:.1f}, margin -{margin:.1f})")
        elif q[i] > UPPER_LIMITS[i]:
            margin = UPPER_LIMITS[i] - start[i]
            issues.append(f"J{i+1}={q[i]:.1f} deg > upper {UPPER_LIMITS[i]:.0f} deg (current {start[i]:.1f}, margin +{margin:.1f})")
        step = abs(q[i] - start[i])
        if step > MAX_JOINT_STEP_DEG:
            issues.append(f"J{i+1} step {step:.1f} deg > {MAX_JOINT_STEP_DEG:.0f} deg limit (near singularity)")
    if not issues:
        issues.append(f"pose residual xyz={np.max(np.abs(pose_err[:3])):.2f} mm, rpy={np.max(np.abs(pose_err[3:])):.2f} deg")
    return "No acceptable local joint target: " + "; ".join(issues)


def solve_relative_target(
    joints_deg,
    feedback_pose,
    delta_pose,
    *,
    max_rpy_relax_deg: float = 0.0,
) -> tuple[list[float], np.ndarray]:
    """Return (six joint angles, actual_delta_pose) for a base-XYZ and Euler-component increment."""
    from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics

    start, feedback, increment = map(
        lambda values: np.asarray(values, dtype=float),
        (joints_deg, feedback_pose, delta_pose),
    )
    if any(v.shape != (6,) or not np.isfinite(v).all() for v in (start, feedback, increment)):
        raise ValueError("Expected six finite values for joints, pose and increment")
    models = [C_PiperForwardKinematics(offset) for offset in (0, 1)]
    model = min(models, key=lambda m: np.linalg.norm(
        np.asarray(m.CalFK(np.radians(start))[-1])[:3] - feedback[:3]
    ))

    def forward(q):
        return np.asarray(model.CalFK(np.radians(q))[-1])

    initial_pose = forward(start)
    if np.max(np.abs(pose_difference(initial_pose, feedback))) > 1.5:
        raise ValueError("Forward model disagrees with controller feedback")
    target = initial_pose + increment

    q_strict = _solve_dls(forward, start, target)
    strict_err = pose_difference(target, forward(q_strict)) if np.isfinite(q_strict).all() else np.full(6, np.inf)
    if (
        np.isfinite(q_strict).all()
        and np.max(np.abs(strict_err)) <= 0.02
        and np.all(q_strict >= LOWER_LIMITS)
        and np.all(q_strict <= UPPER_LIMITS)
        and np.max(np.abs(q_strict - start)) <= MAX_JOINT_STEP_DEG
    ):
        return q_strict.tolist(), increment.copy()

    # Relax only unrequested RPY axes (all 3 for pure translation; off-axis RPY for single-axis rotation).
    relax_axes = tuple(ax for ax in (3, 4, 5) if abs(increment[ax]) < 1e-9)
    req_rpy_axes = [ax for ax in (3, 4, 5) if ax not in relax_axes]
    if max_rpy_relax_deg > 0 and relax_axes:
        q_relax = _solve_dls(forward, start, target, relax_axes=relax_axes)
        if np.isfinite(q_relax).all():
            final_pose = forward(q_relax)
            err_to_target = pose_difference(target, final_pose)
            pos_err = np.max(np.abs(err_to_target[:3]))
            req_rpy_err = np.max(np.abs(err_to_target[req_rpy_axes])) if req_rpy_axes else 0.0
            rpy_drift = np.max(np.abs(pose_difference(final_pose, initial_pose)[list(relax_axes)]))
            if (
                pos_err <= 0.5
                and req_rpy_err <= 0.5
                and rpy_drift <= max_rpy_relax_deg
                and np.all(q_relax >= LOWER_LIMITS)
                and np.all(q_relax <= UPPER_LIMITS)
                and np.max(np.abs(q_relax - start)) <= MAX_JOINT_STEP_DEG
            ):
                return q_relax.tolist(), pose_difference(final_pose, initial_pose)

    raise ValueError(_diagnose_rejection(start, q_strict, strict_err))


def relative_target(joints_deg, feedback_pose, delta_pose):
    """Return six joint angles for a base-XYZ and Euler-component increment."""
    q_list, _ = solve_relative_target(joints_deg, feedback_pose, delta_pose)
    return q_list
