"""Tilt limits for simulated PiPER motion, in degrees."""

MAX_MOVE_TILT_DEG = 55.0
MAX_YAW_ROT_TILT_GROWTH_DEG = 8.0


def yaw_rotation_tilt_limit(current_tilt_deg: float) -> float:
    """Allow up to eight additional degrees of tilt within the motion limit."""
    return min(MAX_MOVE_TILT_DEG, current_tilt_deg + MAX_YAW_ROT_TILT_GROWTH_DEG)
