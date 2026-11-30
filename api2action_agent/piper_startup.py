"""Enter low-speed CAN joint control while holding measured joint positions."""
import time


def enable_at_current_pose(sdk):
    deadline = time.monotonic() + 3
    target = None
    while time.monotonic() < deadline:
        joints = sdk.GetArmJointMsgs()
        status = sdk.GetArmStatus()
        if any(abs(time.time() - msg.time_stamp) > .3 for msg in (joints, status)):
            if target is not None:
                raise RuntimeError("使能期间 CAN 反馈中断")
            time.sleep(.02)
            continue

        arm = status.arm_status
        if (arm.ctrl_mode.value not in (0, 1) or arm.arm_status.value != 0
                or arm.teach_status.value != 0 or arm.err_code != 0):
            raise RuntimeError(f"当前控制器状态不允许自动使能: {arm}")
        current = tuple(getattr(joints.joint_state, f"joint_{i}") for i in range(1, 7))
        if target is not None and max(abs(a-b) for a, b in zip(current, target)) > 500:
            raise RuntimeError("使能期间关节偏移超过 0.5°，已停止连接")
        enabled = sdk.GetArmEnableStatus() == [True] * 6
        if arm.ctrl_mode.value == 1 and enabled:
            return
        if target is None:
            target = current
            sdk.ModeCtrl(1, 1, 5, 0)
            sdk.JointCtrl(*target)
        elif arm.ctrl_mode.value == 1 and not enabled:
            sdk.EnableArm(7)
        time.sleep(.05)
    raise RuntimeError("等待 CAN 控制模式和六轴使能超时")
