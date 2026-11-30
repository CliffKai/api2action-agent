Summary: Safe transport, descent, release, and retreat procedure after grasping an object.

# Place and Release SOP

1. **Confirm hold before transport**: Verify `third_person` and `wrist` views show the object lifted cleanly off the table.
2. **Coarse transit high**: Move horizontally (`forward_cm`, `left_cm`) at safe clearance height using `third_person` to hover above the target destination.
3. **Final alignment**: Call `capture_views` to confirm no obstacle lies under the held object and that placement position matches the user's spatial reference (e.g., left/right of another item).
4. **Gentle descent**: Lower in small `up_cm` steps (-2 cm to -3 cm) until the object lightly contacts or hovers ~1 cm above the table.
5. **Release & retreat**: Open jaws (`grip(action="open")`), lift straight up (`up_cm=+6`), then call `capture_views` to confirm the object stayed in place before claiming completion.
