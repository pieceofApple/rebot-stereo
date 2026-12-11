"""Close the RS gripper slowly with explicit MIT gains and a torque ceiling.

The SetGripper service ignores a requested effort and drives with the configured
MIT gains (kp=50, kd=4 for rs-00), so a 0.15 rad step commands roughly 7.5 N.m
before the motor's own current limit applies. This script streams MIT commands
with low gains, ramps the target position, and stops on contact.

Leaving low-level streaming stops the driver control loop, so the script calls
the enable service at the end to restore the normal end-position loop.
"""
import argparse
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rebotarm_msgs.msg import ArmStatus, JointMitCmd, JointMotorState
from std_srvs.srv import Trigger

TOPIC = "/rebotarm_rs/gripper/cmd/mit"
STATE_TOPIC = "/rebotarm_rs/gripper/state"
STATUS_TOPIC = "/rebotarm_rs/arm_status"
ENABLE_SERVICE = "/rebotarm_rs/enable"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=0.0,
                        help="final motor position, 0 is fully closed")
    parser.add_argument("--speed", type=float, default=0.15,
                        help="target ramp rate in rad/s")
    parser.add_argument("--kp", type=float, default=4.0)
    parser.add_argument("--kd", type=float, default=0.3)
    parser.add_argument("--tau-max", type=float, default=0.15,
                        help="measured torque ceiling in N.m")
    parser.add_argument("--settle", type=float, default=0.2,
                        help="seconds the torque must stay above the ceiling")
    parser.add_argument("--lag", type=float, default=0.12,
                        help="position lag in rad that indicates contact")
    parser.add_argument("--hold", type=float, default=1.0,
                        help="seconds to hold the final position before restoring control")
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = rclpy.create_node("rs_gripper_close")
    state = {}

    def on_gripper(msg):
        state["g"] = msg

    def on_status(msg):
        state["a"] = msg

    node.create_subscription(JointMotorState, STATE_TOPIC, on_gripper, qos_profile_sensor_data)
    node.create_subscription(ArmStatus, STATUS_TOPIC, on_status, qos_profile_sensor_data)
    publisher = node.create_publisher(JointMitCmd, TOPIC, 10)
    enable = node.create_client(Trigger, ENABLE_SERVICE)

    def poll(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    if not enable.wait_for_service(timeout_sec=10):
        raise SystemExit("REFUSE enable service unavailable")
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline and not ("g" in state and "a" in state):
        poll(0.05)
    if "g" not in state or "a" not in state:
        raise SystemExit("REFUSE missing gripper or arm feedback")
    if not state["a"].enabled or state["a"].state_machine != "IDLE":
        raise SystemExit(f"REFUSE arm not idle: {state['a'].state_machine}")

    start = state["g"].position
    target = max(0.0, min(args.target, start))
    print(f"start {start:.3f} target {target:.3f} kp {args.kp} kd {args.kd} "
          f"tau-max {args.tau_max} speed {args.speed}", flush=True)

    message = JointMitCmd()
    message.vel = 0.0
    message.kp = args.kp
    message.kd = args.kd
    message.tau = 0.0

    command = start
    over = 0.0
    reason = "reached target"
    peak = 0.0
    begin = time.monotonic()
    last = begin
    last_print = begin
    while True:
        now = time.monotonic()
        dt = now - last
        last = now
        command = max(target, command - args.speed * dt)
        message.pos = command
        message.stamp = node.get_clock().now().to_msg()
        publisher.publish(message)
        poll(0.03)

        measured = state["g"].position
        torque = state["g"].torque
        peak = max(peak, abs(torque))
        over = over + 0.03 if abs(torque) > args.tau_max else 0.0
        if now - last_print > 0.5:
            last_print = now
            print(f"t={now - begin:5.1f}s cmd {command:6.3f} pos {measured:6.3f} "
                  f"tau {torque:+.3f}", flush=True)

        if over >= args.settle:
            reason = f"torque above {args.tau_max:.2f} N.m"
            break
        if measured - command > args.lag:
            reason = "position lag indicates contact"
            break
        if command <= target + 1e-6 and measured <= target + 0.05:
            break
        if now - begin > 25.0:
            reason = "timeout"
            break

    print(f"stop {reason} pos {state['g'].position:.3f} tau {state['g'].torque:+.3f} "
          f"peak {peak:+.3f}", flush=True)

    hold_end = time.monotonic() + args.hold
    message.pos = state["g"].position
    while time.monotonic() < hold_end:
        message.stamp = node.get_clock().now().to_msg()
        publisher.publish(message)
        poll(0.03)

    future = enable.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=15)
    restored = future.done() and future.result().success
    print(f"control loop restored: {restored}", flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
