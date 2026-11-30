Summary: Recovery steps when PiPER hits wrist singularity, joint limits, endpoint tolerance errors, or workspace limits.

# Singularity & Boundary Recovery SOP

1. **Read the exact blocker**: Check `error`, `hint`, and `[TaskState]` `margin_warn` together with `state()` and `capture_views()`—do not repeat the failed motion.
2. **Respect joint limits (especially J5)**: If `error` or `margin_warn` shows J5 is near `+65` deg (e.g. `> 58` deg), do **not** force `up_cm` upward. Instead rotate `pitch_negative` or `pitch_positive` by `5-10` deg to free wrist margin, or step back slightly (`forward_cm=-2`).
3. **Cross J5=0 wrist singularity cleanly**: If `rotate(pitch_negative/pitch_positive)` fails with `J4 step > 32 deg` or `J6 step > 32 deg` while `J5` is near `0` deg (e.g. `-20` to `0` deg), call `move(up_cm=5)` or `move(up_cm=6)` first to carry `J5` across `0` deg with bounded orientation relaxation, then resume pitch rotation.
4. **Leave home/zero boundary in small steps**: When near `J2=0, J3=0` and outside the 2 deg `preset()` window, avoid large `forward_cm=8-10` moves (which trigger `J2 step > 32 deg`); use two smaller `move(forward_cm=4)` steps instead.
5. **Clearance retreat when margin allows**: Only lift (`up_cm=+2` to `+3`) when J5 has ample margin, or move toward the working center in small increments (`<= 2` cm).
6. **Avoid invalid preset()**: Remember `preset(center)` or `preset(home)` only works within 2 deg per joint; never call it mid-workspace.
7. **Escalate cleanly**: If 2 recovery adjustments still fail with joint-limit or tolerance errors, stop safely and report the exact pose and blocker to the user.
