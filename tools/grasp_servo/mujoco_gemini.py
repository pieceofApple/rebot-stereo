"""Add the Seeed reBot Gemini 2 wrist assembly to the B601-DM end frame."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ASSET_URDF = Path(__file__).with_name("assets") / "gemini2" / "urdf" / "gemini2.urdf"
GEMINI_VISUAL_GROUP = 4


def origin_transform(element):
    transform = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), "XYZ")
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, quat)
        transform[:3, :3] = matrix.reshape(3, 3)
    return transform


def add_gemini_assembly(spec):
    robot = ET.parse(ASSET_URDF).getroot()
    end = spec.body("end_link")
    joints = {
        joint.find("child").get("link"): joint
        for joint in robot.findall("joint")
    }

    def end_transform(link_name):
        # The shared camera URDF calls the B601 wrist flange gripper_end.
        if link_name == "gripper_end":
            return np.eye(4)
        joint = joints[link_name]
        return end_transform(joint.find("parent").get("link")) @ origin_transform(joint)

    # Optical-frame and depth-frame visuals duplicate the physical sensor meshes.
    surfaces = {
        "camera_link": [0.29, 0.32, 0.35, 1.0],
        "camera_mount_link": [0.20, 0.23, 0.26, 1.0],
        "camera_left_ir_frame": [0.07, 0.13, 0.16, 1.0],
        "camera_right_ir_frame": [0.07, 0.13, 0.16, 1.0],
        "camera_color_frame": [0.08, 0.14, 0.18, 1.0],
    }
    for link in robot.findall("link"):
        name = link.get("name")
        if name not in surfaces:
            continue
        for index, visual in enumerate(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            asset_path = (ASSET_URDF.parent / mesh.get("filename")).resolve(strict=True)
            geom_name = f"gemini2_{name}_{index}"
            spec.add_mesh(name=geom_name, file=str(asset_path),
                          scale=np.fromstring(mesh.get("scale", "1 1 1"), sep=" "))
            pose = end_transform(name) @ origin_transform(visual)
            end.add_geom(name=geom_name, type=mj.mjtGeom.mjGEOM_MESH, meshname=geom_name,
                         pos=pose[:3, 3], xyaxes=np.r_[pose[:3, 0], pose[:3, 1]],
                         rgba=surfaces[name], group=GEMINI_VISUAL_GROUP,
                         contype=4 if name in ("camera_link", "camera_mount_link") else 0,
                         conaffinity=0, mass=0)
    for eye in ("left", "right"):
        pose = end_transform(f"camera_{eye}_ir_optical_frame")
        end.add_camera(name=f"gemini2_cad_{eye}", pos=pose[:3, 3],
                       xyaxes=np.r_[pose[:3, 0], -pose[:3, 1]], fovy=60.)
