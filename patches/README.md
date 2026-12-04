# Patches for the upstream submodules

`ros2_ws/third_party/reBotArmController_ROS2` and
`ros2_ws/third_party/reBotArm_control_py` point at the upstream
`Seeed-Projects` repositories.  The fixes below live in the local submodule
working trees but **cannot be pushed upstream** (no write access), so they are
kept here as patches.

After a fresh clone / `git submodule update --init`, apply them once:

```bash
bash patches/apply.sh
```

| Patch | What it fixes |
|---|---|
| `reBotArmController_ROS2.patch` | `joint_states` QoS `BEST_EFFORT → RELIABLE` (otherwise `robot_state_publisher` never updates TF and `base_link → end_link` freezes); URDF joint limits tightened to the verified safe range; SRDF `disable_collisions link2-link4/link2-link5`; move-group start-state collision handling; hardware YAML. |
| `reBotArm_control_py.patch` | matching URDF limits and DM config/actuator changes used by the driver. |

The patches are plain `git diff` output; `apply.sh` uses `git apply` from the
submodule root.  It skips a patch that is already applied, and refuses to
apply on top of unrelated local changes.
