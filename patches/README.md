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
| `reBotArmController_ROS2.patch` | Reliable joint-state QoS, DM joint limits and collision model, RS MoveIt wiring, driver feedback and trajectory validation, RS gripper limits and bounded control. |
| `reBotArm_control_py.patch` | Matching DM model/config limits and SDK actuator and end-pose control fixes. |

The patches are plain `git diff` output; `apply.sh` uses `git apply` from the
submodule root.  It skips a patch that is already applied, and refuses to
apply on top of unrelated local changes.
