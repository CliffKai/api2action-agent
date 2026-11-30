Summary: Step-by-step SOP for grasping thin or slender tabletop objects (e.g., chopsticks, pens) on PiPER.

# Grasp Slender Object SOP

1. **Approach high**: Start from `preset(center)` if near home, open jaws (`grip(action="open")` or `grip(action="half_open")` in tight spaces), and use `third_person` to position above the target with clear table margin.
2. **Pre-pitch before descending**: Apply small `pitch_negative` rotations (~30-35 deg total from center) while still high, checking clearance with `capture_views`.
3. **Wrist alignment**: Switch focus to the `wrist` camera. Use `wrist_positive`/`wrist_negative` (<=25 deg/step) so the finger gap is perpendicular to the slender axis, and make small XY corrections (<=2 cm) until the object sits centered between the jaws.
4. **Controlled descent**: Descend in 1-2 cm `up_cm` steps, checking `capture_views` before final contact to avoid pushing the object away.
5. **Close & verify**: Call `grip(action="close")`.
   - If `grasped=false` (`stalled=false` and `opening_mm < 1.5`), it is an empty grasp: reopen in place (`grip(action="half_open")` or `grip(action="open")`), realign visually, and retry.
   - Lift (`up_cm=+6`) ONLY after `grasped=true` (`stalled=true`) AND `wrist` view confirms the object is securely between the fingers.
