"""Build MoveIt parameters from rebot-mujoco and this workspace's B601-DM URDF."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

DEFAULT_URDF = (Path(__file__).resolve().parents[2] / "ros2_ws" / "third_party"
                / "reBotArm_control_py" / "urdf" / "DM" / "urdf" / "ReBot_Arm_DM.urdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Checkout of the rebot-mujoco branch")
    parser.add_argument("output", type=Path, help="Destination for the ROS 2 parameter file")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = parser.parse_args()

    cfg = args.reference / "rebot_moveit_config" / "config"
    params = yaml.safe_load((cfg / "moveit_params.yaml").read_text())["/**"]["ros__parameters"]
    robot = ET.parse(args.urdf).getroot()
    for mesh in robot.iter("mesh"):
        path = (args.urdf.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh.set("filename", path.as_uri())
    params["robot_description"] = ET.tostring(robot, encoding="unicode")
    srdf = ET.parse(cfg / "rebot.srdf").getroot()
    srdf.find("./group[@name='arm']/chain").set("tip_link", "end_link")
    params["robot_description_semantic"] = ET.tostring(srdf, encoding="unicode")
    # MoveIt supplies the plan. The simulation owns execution of arm waypoints.
    params.update(use_sim_time=False, moveit_manage_controllers=False, allow_trajectory_execution=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))


if __name__ == "__main__":
    main()
