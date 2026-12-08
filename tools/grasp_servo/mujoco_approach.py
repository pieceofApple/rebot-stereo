"""Run the shared dual-NanoTrack loop against a simulated reBot wrist."""
import argparse
from dataclasses import dataclass
import json
import os
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from mujoco_gemini import GEMINI_VISUAL_GROUP, add_gemini_assembly
from mujoco_polyhedra import add_sort_zones, classify_color, estimate_side_grasp, populate
from mujoco_tool_observer import add_observation_rig, measure_tool
from visual_approach import R_EC, T_EC, StereoApproach

WIDTH, HEIGHT = 640, 360
BASELINE = 0.05996
STEREO_DISPARITIES = 160
FOV = 60.0
FOCAL = HEIGHT / (2 * np.tan(np.deg2rad(FOV / 2)))
START = [0.849, -0.872, -1.097, 1.175, 0.718, 0.947]
JOINTS = [f"joint{i}" for i in range(1, 7)]
WINDOW = "reBot B601-DM | Perception monitor"
SORT_RELEASE_CLEARANCE = 0.015
ROOT = Path(__file__).resolve().parents[2]
FINGERS = ("finger_left", "finger_right")
BALL_RADIUS = 0.025
B601_DM_URDF = (Path(__file__).resolve().parents[2] / "ros2_ws" / "third_party"
                / "reBotArm_control_py" / "urdf" / "DM" / "urdf" / "ReBot_Arm_DM.urdf")


def load_urdf(path):
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected a URDF robot description: {path}")
    # Retain the fixed end_link and load the original URDF mesh assets.
    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.attrib.update(fusestatic="false", discardvisual="false", strippath="false")
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((path.parent / mesh.attrib["filename"]).resolve(strict=True)))
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.group = 3
    return spec


def add_workbench(spec, target, dynamic=False, polyhedra_seed=None, camera_rotation=None, sorting=False):
    """Add scene assets in memory around the unmodified robot model."""
    # URDF collision meshes use bit 1, objects and pads use bit 2, and the
    # additional finger and camera shells use bit 4. The bench accepts all three.
    def material(name, texture, **kwargs):
        textures = [""] * int(mj.mjtTextureRole.mjNTEXROLE)
        textures[mj.mjtTextureRole.mjTEXROLE_RGB] = texture
        spec.add_material(name=name, textures=textures, **kwargs)

    # Fine, stretched noise in several scales gives the laminate visible grain.
    rng = np.random.default_rng(601)
    grain = cv2.resize(rng.normal(0, 1, (128, 10)), (256, 256),
                       interpolation=cv2.INTER_CUBIC)
    grain += 0.28 * rng.normal(0, 1, (256, 256))
    grain += 0.45 * np.sin(np.linspace(0, 18 * np.pi, 256))[:, None]
    wood = np.clip(np.array([156, 133, 108]) + 10 * grain[:, :, None],
                   0, 255).astype(np.uint8)
    spec.add_texture(name="bench_grain", type=mj.mjtTexture.mjTEXTURE_2D,
                     width=256, height=256, nchannel=3, data=wood.ravel())
    material("laminate", "bench_grain", texrepeat=[2, 2], specular=0.15, shininess=0.12)
    spec.add_texture(name="floor_tiles", type=mj.mjtTexture.mjTEXTURE_2D,
                     width=128, height=128, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.29, 0.32, 0.35], rgb2=[0.34, 0.37, 0.40],
                     mark=mj.mjtMark.mjMARK_EDGE, markrgb=[0.24, 0.27, 0.30])
    material("tiles", "floor_tiles", texrepeat=[3, 3], texuniform=True, specular=0.08)
    spec.add_texture(name="ball_panels", type=mj.mjtTexture.mjTEXTURE_CUBE,
                     width=128, height=128, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.96, 0.25, 0.06], rgb2=[0.82, 0.19, 0.04])
    material("ball_rubber", "ball_panels", specular=0.19, shininess=0.16)

    spec.add_texture(name="studio_background", type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                     width=256, height=256, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.36, 0.43, 0.51], rgb2=[0.17, 0.21, 0.26])

    world = spec.worldbody
    box = mj.mjtGeom.mjGEOM_BOX
    floor_z = -0.28
    loading_height = 0.035 if sorting else 0.
    top = float(target[2]) - BALL_RADIUS - loading_height
    cx, cy = map(float, target[:2])
    placements = None
    if polyhedra_seed is None:
        ball = world.add_body(name="target_body", pos=target)
        if dynamic:
            ball.add_freejoint()
        ball.add_geom(name="target", type=mj.mjtGeom.mjGEOM_SPHERE,
                      size=[BALL_RADIUS, 0, 0], material="ball_rubber", mass=0.04,
                      contype=2, conaffinity=7, friction=[1.3, 0.04, 0.005])
    else:
        placements = populate(spec, target, top, camera_rotation, polyhedra_seed, loading_height)
    if dynamic:
        spec.add_equality(name="grasp_hold", type=mj.mjtEq.mjEQ_WELD,
                          objtype=mj.mjtObj.mjOBJ_BODY, name1="end_link", name2="target_body",
                          active=False, solref=[0.012, 1.])
        # Use fingertip contact patches, since the convex hull of each composite
        # finger STL also encloses the open space around the rack.
        for name, sign in zip(FINGERS, (1, -1)):
            finger = spec.body(name + "_link")
            finger.mass = 0.0559
            finger.inertia = [0.00002, 0.00003, 0.00003]
            finger.explicitinertial = 1
            for geom in finger.geoms:
                geom.contype = geom.conaffinity = 0
            # The black finger body excludes the rack. Keep its mesh for
            # obstacle collisions and retain a separate force-bearing pad.
            shell = spec.geom(name + "_body")
            shell.contype = 4
            finger.add_geom(name=name + "_pad", type=box,
                            pos=[-0.052, sign * 0.005, 0], size=[0.013, 0.005, 0.018],
                            group=3, friction=[1.5, 0.05, 0.005], contype=2, conaffinity=2)
    # Leave room behind the sorting worktop for the elbow to pass.
    bench_x = cx + 0.077 if sorting else cx
    half_x = 0.208 if sorting else 0.28
    world.add_geom(name="worktop", type=box, pos=[bench_x, cy, top - 0.013],
                   size=[half_x, 0.31, 0.013], material="laminate", contype=2, conaffinity=7)
    leg_height = (top - 0.026 - floor_z) / 2
    for i, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        world.add_geom(name=f"bench_leg_{i}", type=box,
                       pos=[bench_x + x * (half_x - 0.04), cy + y * 0.27, floor_z + leg_height],
                       size=[0.019, 0.019, leg_height], rgba=[0.17, 0.20, 0.22, 1])
    world.add_geom(name="arm_pedestal", type=box, pos=[0, 0, floor_z / 2],
                   size=[0.13, 0.12, -floor_z / 2], rgba=[0.22, 0.25, 0.28, 1])
    world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, pos=[0, 0, floor_z],
                   size=[2, 2, 0.01], material="tiles")

    spec.visual.headlight.active = 0
    spec.visual.quality.shadowsize = 2048
    world.add_light(name="workbench_key", type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                    pos=[0.2, -0.6, 1.2], dir=[0.2, 0.55, -1],
                    ambient=[0.23, 0.22, 0.20], diffuse=[0.78, 0.69, 0.58],
                    specular=[0.35, 0.32, 0.29], castshadow=True)
    world.add_light(name="workbench_fill", type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                    pos=[0.8, 0.6, 0.65], dir=[-0.4, -0.5, -0.7],
                    ambient=[0.11, 0.13, 0.17], diffuse=[0.26, 0.32, 0.43],
                    specular=[0.12, 0.15, 0.18], castshadow=False)
    if sorting:
        world.add_geom(name="loading_stand", type=box, contype=2, conaffinity=7,
                       pos=[cx, cy, top + loading_height / 2], size=[0.021, 0.021, loading_height / 2],
                       rgba=[0.37, 0.37, 0.37, 1.])
    return top, placements, add_sort_zones(spec, target, top, loading_height) if sorting else {}, loading_height


class SimulatedArm(Node):
    def __init__(self, urdf_path, full_pick=False, filter_occlusion=True, observe_tool=False,
                 polyhedra_seed=None, min_depth=None, sorting=False):
        super().__init__("nanotrack_mujoco")
        spec = load_urdf(urdf_path)
        end = spec.body("end_link")
        for name, shift in (("left", 0.0), ("right", BASELINE)):
            end.add_camera(name=name, pos=T_EC + shift * R_EC[:, 0],
                           xyaxes=np.r_[R_EC[:, 0], -R_EC[:, 1]], fovy=FOV)
        # Use an initial FK pass to place the scene target in the observation volume.
        model = spec.compile()
        data = mj.MjData(model)
        for name, q in zip(JOINTS, START):
            data.joint(name).qpos[0] = q
        mj.mj_forward(model, data)
        end_data = data.body("end_link")
        end_rotation = end_data.xmat.reshape(3, 3)
        self.target = end_data.xpos + end_rotation @ [0.31, 0.025, 0.012]
        self.table_z, self.placements, self.sort_zones, self.loading_height = add_workbench(
            spec, self.target, full_pick, polyhedra_seed, end_rotation @ R_EC, sorting)
        self.min_depth = min_depth
        add_gemini_assembly(spec)
        if observe_tool:
            add_observation_rig(spec)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.dofs = [self.model.joint(name).dofadr[0] for name in JOINTS]
        self.addresses = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.limits = np.array([self.model.joint(name).range for name in JOINTS])
        self.data.qpos[self.addresses] = START
        self.finger_qpos = [self.model.joint(name).qposadr[0] for name in FINGERS]
        self.finger_dofs = [self.model.joint(name).dofadr[0] for name in FINGERS]
        self.data.qpos[self.finger_qpos] = [0.0285, -0.0285] if full_pick else [0., 0.]
        mj.mj_forward(self.model, self.data)
        self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.render_options = mj.MjvOption()
        self.render_options.geomgroup[3] = 0
        self.sensor_options = mj.MjvOption()
        self.sensor_options.geomgroup[3] = 0
        self.sensor_options.geomgroup[GEMINI_VISUAL_GROUP] = 0
        self.overview = mj.MjvCamera()
        self.overview.lookat[:] = [0.34, 0.02, 0.09]
        self.overview.distance = 1.24
        self.overview.azimuth = 145
        self.overview.elevation = -26
        self.tf = TransformBroadcaster(self)
        self.images = [self.create_publisher(
            Image, f"/stereo/{name}/image_raw", qos_profile_sensor_data
        ) for name in ("left", "right")]
        self.camera_info = self.create_publisher(
            CameraInfo, "/stereo/left/camera_info", qos_profile_sensor_data)
        self.gt_depth = self.create_publisher(Image, "/mujoco/depth", qos_profile_sensor_data)
        self.depth_vis = self.create_publisher(Image, "/stereo/depth_vis", qos_profile_sensor_data)
        self.seg_vis = self.create_publisher(Image, "/stereo/seg_vis", qos_profile_sensor_data)
        self.grasp_vis = self.create_publisher(Image, "/rebot_pick_place/hggd_vis", qos_profile_sensor_data)
        self.seg_overlay = self.grasp_overlay = None
        self.latest_disparity = None
        self.latest_gt = self.latest_stereo = None
        self.state_publisher = self.create_publisher(Float64MultiArray, "/mujoco/state", 10)
        self.mono = None
        self.depth = self.create_publisher(
            Image, "/stereo/depth_stereo", qos_profile_sensor_data)
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.filter_occlusion = filter_occlusion
        self.gripper_ids = np.flatnonzero(np.isin(self.model.geom_bodyid, [
            self.model.body(name).id for name in ("end_link", *(name + "_link" for name in FINGERS))
        ]))
        self.target_id = self.model.geom("target").id
        self.target_body_id = self.model.body("target_body").id
        self.table_id = self.model.geom("worktop").id
        self.zone_ids = {name: self.model.geom(f"sort_zone_{index}").id
                         for index, name in enumerate(self.sort_zones)}
        self.support_ids = {self.table_id, *self.zone_ids.values()}
        if self.sort_zones:
            self.support_ids.add(self.model.geom("loading_stand").id)
        self.object_ids = {self.target_id}
        if self.placements:
            self.object_ids.update(self.model.geom(item["name"]).id for item in self.placements)
        self.robot_collision_ids = set(np.flatnonzero(
            self.model.geom_contype & (1 | 4)))
        self.pad_ids = ({self.model.geom(name + "_pad").id for name in FINGERS}
                        if full_pick else set())
        self.robot_collision_ids.update(self.pad_ids)
        self.collision_data = mj.MjData(self.model)
        self.last_collision = None
        if self.placements:
            self.target = self.data.xpos[self.target_body_id].copy()
        self.latest_gripper_exclusion = np.zeros((HEIGHT, WIDTH), dtype=bool)
        stereo = dict(numDisparities=STEREO_DISPARITIES, blockSize=5,
                      P1=8 * 25, P2=32 * 25, uniquenessRatio=5)
        self.matcher = cv2.StereoSGBM_create(minDisparity=0, **stereo)
        if self.filter_occlusion:
            self.right_matcher = cv2.StereoSGBM_create(
                minDisparity=1 - STEREO_DISPARITIES, **stereo)

    def pose(self):
        body = self.data.body("end_link")
        return body.xmat.reshape(3, 3).copy(), body.xpos.copy()

    def overview_frame(self):
        self.renderer.update_scene(self.data, camera=self.overview, scene_option=self.render_options)
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

    def observe_tool(self, rotation):
        images = []
        for eye in ("left", "right"):
            self.renderer.update_scene(self.data, camera=f"tool_observer_{eye}",
                                       scene_option=self.sensor_options)
            images.append(self.renderer.render().copy())
        return measure_tool(images, rotation)

    def state_vector(self):
        return np.r_[self.data.time, self.data.qpos, self.data.qvel].tolist()

    def publish_state(self, values=None):
        self.state_publisher.publish(Float64MultiArray(
            data=self.state_vector() if values is None else values))

    def visible_geom_ids(self, camera):
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.sensor_options)
            segmentation = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        return np.where(segmentation[:, :, 1] == mj.mjtObj.mjOBJ_GEOM,
                        segmentation[:, :, 0], -1)

    def stereo_depths(self, frames):
        left, right = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames)
        raw = self.matcher.compute(left, right).astype(np.float32) / 16
        left_ids = self.visible_geom_ids("left")
        self.latest_visible_target = left_ids == self.target_id
        self.latest_gripper_exclusion = np.zeros_like(self.latest_visible_target)
        disparity = raw
        if self.filter_occlusion:
            from mono_fusion import left_right_consistency

            reverse = self.right_matcher.compute(right, left).astype(np.float32) / 16
            reverse[reverse < 1 - STEREO_DISPARITIES] = 0
            consistent = left_right_consistency(raw, reverse)
            disparity = np.where(consistent, raw, 0)
            right_ids = self.visible_geom_ids("right")
            kernel = np.ones((5, 5), np.uint8)
            left_mask, right_mask = (
                cv2.dilate(np.uint8(np.isin(ids, self.gripper_ids)), kernel)
                for ids in (left_ids, right_ids)
            )
            x, y = np.meshgrid(np.arange(WIDTH, dtype=np.float32),
                               np.arange(HEIGHT, dtype=np.float32))
            right_at_match = cv2.remap(right_mask, x - disparity, y, cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT)
            self.latest_gripper_exclusion = (left_mask != 0) | (right_at_match != 0)
            disparity[self.latest_gripper_exclusion] = 0

        def to_depth(d):
            depth = np.zeros_like(d)
            np.divide(FOCAL * BASELINE, d, out=depth, where=d > 0)
            return depth

        self.latest_disparity = disparity
        self.latest_raw_stereo = to_depth(raw)
        if self.min_depth is not None:
            disparity[disparity > FOCAL * BASELINE / self.min_depth] = 0
        return to_depth(disparity)

    def depth_metrics(self):
        gt = self.latest_gt
        target = self.latest_visible_target
        columns = np.arange(WIDTH) >= STEREO_DISPARITIES
        floor = max(self.min_depth or 0., FOCAL * BASELINE / (STEREO_DISPARITIES - 1))
        too_near = (gt < floor) & columns

        def metrics(depth):
            valid = depth > 0
            good = valid & target & (np.abs(depth - gt) <= 0.010)
            bad = valid & target & ~good
            return {
                "target_valid_pct": round(100 * np.count_nonzero(valid & target) / max(1, target.sum()), 2),
                "target_bad_over_10mm_pct": round(100 * np.count_nonzero(bad) / max(1, target.sum()), 2),
                "target_good_within_10mm_pct": round(100 * np.count_nonzero(good) / max(1, target.sum()), 2),
                "too_near_reporting_depth_pct": round(100 * np.count_nonzero(valid & too_near) /
                                                    max(1, too_near.sum()), 2),
            }

        return {"visible_target_px": int(target.sum()), "too_near_px": int(too_near.sum()),
                "baseline": metrics(self.latest_raw_stereo), "filtered": metrics(self.latest_stereo)}

    def publish(self):
        self.publish_state()
        frames = []
        for camera in ("left", "right"):
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.sensor_options)
            frames.append(cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR))
        stamp = self.get_clock().now().to_msg()

        def image(array, encoding, frame):
            msg = Image(height=HEIGHT, width=WIDTH, encoding=encoding,
                        step=array.strides[0], data=array.tobytes())
            msg.header.stamp = stamp
            msg.header.frame_id = frame
            return msg

        for pub, frame, name in zip(self.images, frames, ("left", "right")):
            pub.publish(image(frame, "bgr8", f"{name}_optical"))
        info = CameraInfo(width=WIDTH, height=HEIGHT,
                          k=[FOCAL, 0., WIDTH / 2, 0., FOCAL, HEIGHT / 2, 0., 0., 1.])
        info.header.stamp = stamp
        info.header.frame_id = "left_optical"
        self.camera_info.publish(info)

        depth = self.stereo_depths(frames)
        self.latest_stereo = depth
        self.depth.publish(image(depth, "32FC1", "left_optical"))
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.data, camera="left", scene_option=self.sensor_options)
            gt = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        self.latest_gt = gt
        self.gt_depth.publish(image(gt, "32FC1", "left_optical"))
        fused = self.fused_depth(frames[0]) if self.mono is not None else depth
        depth_color = cv2.applyColorMap(np.uint8(255 * (1 - np.clip(fused, 0, 1))),
                                       cv2.COLORMAP_TURBO)
        depth_color[fused <= 0] = 0
        self.depth_vis.publish(image(depth_color, "bgr8", "left_optical"))
        if self.seg_overlay is not None:
            self.seg_vis.publish(image(self.seg_overlay, "bgr8", "left_optical"))
        if self.grasp_overlay is not None:
            self.grasp_vis.publish(image(self.grasp_overlay, "bgr8", "left_optical"))

        rotation, pos = self.pose()
        quat = StereoApproach._quat_from_R(rotation)
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "base_link"
        tf.child_frame_id = "end_link"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, pos)
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, quat)
        self.tf.sendTransform(tf)
        joints = JointState(name=JOINTS + list(FINGERS),
                            position=self.data.qpos[self.addresses + self.finger_qpos].tolist())
        joints.header.stamp = stamp
        self.joints.publish(joints)

    def fused_depth(self, frame):
        from mono_fusion import refine_mono, robust_affine

        disparity = self.latest_disparity
        valid = disparity > 0
        relative = self.mono.infer(frame)
        scale, offset = robust_affine(relative, disparity, valid)
        refined = refine_mono(np.clip(scale * relative + offset, 0, STEREO_DISPARITIES - 1),
                              disparity, valid, STEREO_DISPARITIES)
        fused = np.where(valid, disparity, refined)
        fused[self.latest_gripper_exclusion] = 0
        depth = np.zeros_like(fused)
        np.divide(FOCAL * BASELINE, fused, out=depth, where=fused > 0)
        if self.min_depth is not None:
            depth[depth < self.min_depth] = 0
        return depth

    def solve_grasp_ik(self, pos, quat, seed=None):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        saved = self.data.qpos[self.addresses].copy()
        target_r = Rotation.from_quat(quat).as_matrix()
        limits = self.limits.T

        def residual(q):
            self.data.qpos[self.addresses] = q
            mj.mj_forward(self.model, self.data)
            rotation, current = self.pose()
            return np.r_[8 * (current - pos), Rotation.from_matrix(target_r @ rotation.T).as_rotvec()]

        try:
            nominal = [0.25, -1.9, -0.8, -1.1, 0.2, 0.0]
            seeds = [saved, nominal] if seed is None else [seed, nominal]
            for q in seeds:
                answer = least_squares(residual, np.clip(q, *limits), bounds=limits, max_nfev=85)
                if np.linalg.norm(answer.fun) < 0.008:
                    return answer.x
            return None
        finally:
            self.data.qpos[self.addresses] = saved
            mj.mj_forward(self.model, self.data)

    def attach_grasp(self):
        end = self.data.body("end_link")
        target = self.data.body(self.target_body_id)
        equation = self.model.equality("grasp_hold").id
        rel_position = end.xmat.reshape(3, 3).T @ (target.xpos - end.xpos)
        inverse = np.empty(4)
        rel_quat = np.empty(4)
        mj.mju_negQuat(inverse, end.xquat)
        mj.mju_mulQuat(rel_quat, inverse, target.xquat)
        self.model.eq_data[equation, :3] = 0  # Anchor at the target body origin.
        self.model.eq_data[equation, 3:6] = rel_position
        self.model.eq_data[equation, 6:10] = rel_quat
        self.data.eq_active[equation] = 1
        return rel_position

    def unexpected_contact(self, data, closing=False, ignore_unheld_target=False):
        """Find a penetrating scene contact, allowing support and the intended pinch."""
        environment = self.object_ids | self.support_ids
        carried = closing and bool(data.eq_active[self.model.equality("grasp_hold").id])
        finger_bodies = {self.model.body(name + "_link").id for name in FINGERS}
        for contact in data.contact:
            if contact.dist >= -0.0005:
                continue
            a, b = map(int, contact.geom)
            if b in self.robot_collision_ids or a == self.target_id:
                a, b = b, a
            if a in self.robot_collision_ids and b in environment:
                if ignore_unheld_target and not carried and b == self.target_id:
                    continue
                if (closing and b == self.target_id
                        and self.model.geom_bodyid[a] in finger_bodies):
                    continue
                return a, b, contact.dist
            if (carried and b == self.target_id
                    and (a in self.object_ids or a in self.support_ids and contact.dist < -0.0015)):
                return a, b, contact.dist
        return None

    def report_collision(self, collision):
        a, b, distance = collision
        names = [self.model.geom(i).name or self.model.body(self.model.geom_bodyid[i]).name
                 for i in (a, b)]
        self.last_collision = dict(parts=names, penetration_mm=float(-1000 * distance))
        print(f"COLLISION blocked {names[0]} / {names[1]} "
              f"({self.last_collision['penetration_mm']:.2f} mm penetration)", flush=True)

    def check_trajectory(self, samples, close, ignore_unheld_target=False):
        data = self.collision_data
        data.qpos[:] = self.data.qpos
        data.qvel[:] = 0
        data.eq_active[:] = self.data.eq_active
        if not close:
            data.qpos[self.finger_qpos] = [0.0285, -0.0285]
        equation = self.model.equality("grasp_hold").id
        for sample in samples:
            data.qpos[self.addresses] = sample
            if close and data.eq_active[equation]:
                mj.mj_kinematics(self.model, data)
                end = data.body("end_link")
                joint = self.model.body_jntadr[self.target_body_id]
                address = self.model.jnt_qposadr[joint]
                relative = self.model.eq_data[equation, 3:10]
                data.qpos[address:address + 3] = end.xpos + end.xmat.reshape(3, 3) @ relative[:3]
                mj.mju_mulQuat(data.qpos[address + 3:address + 7], end.xquat, relative[3:])
            mj.mj_forward(self.model, data)
            collision = self.unexpected_contact(data, close, ignore_unheld_target)
            if collision is not None:
                self.report_collision(collision)
                return False
        return True

    def step_grasp(self, hold_arm, seconds, close, attach=False, opening=None, on_motion=None):
        target_id = self.target_id
        pads = self.pad_ids
        bilateral_frames = 0
        state_kind = mj.mjtState.mjSTATE_INTEGRATION
        previous = np.empty(mj.mj_stateSize(self.model, state_kind))
        steps = round(seconds / self.model.opt.timestep)
        for step in range(steps):
            mj.mj_getState(self.model, self.data, previous, state_kind)
            self.data.qpos[self.addresses] = hold_arm
            self.data.qvel[self.dofs] = 0
            if close:
                desired = np.array([0.021, -0.021])
                error = desired - self.data.qpos[self.finger_qpos]
                damping = 2.5 * self.data.qvel[self.finger_dofs]
                self.data.qfrc_applied[self.finger_dofs] = np.clip(160 * error - damping, -1.2, 1.2)
            else:
                opened = np.array([0.0285, -0.0285])
                if opening is not None:
                    opened = opening + (opened - opening) * ((step + 1) / steps)
                self.data.qpos[self.finger_qpos] = opened
                self.data.qvel[self.finger_dofs] = 0
                self.data.qfrc_applied[self.finger_dofs] = 0
            mj.mj_step(self.model, self.data)
            collision = self.unexpected_contact(self.data, close or opening is not None)
            if collision is not None:
                mj.mj_setState(self.model, self.data, previous, state_kind)
                mj.mj_forward(self.model, self.data)
                self.report_collision(collision)
                return -1
            if on_motion is not None and step % 5 == 4:
                on_motion(self.model.opt.timestep * 5)
            if attach:
                touching = {int(g) for pair in self.data.contact.geom for g in pair if target_id in pair}
                bilateral_frames = bilateral_frames + 1 if pads <= touching else 0
                if bilateral_frames >= 3:
                    self.attach_grasp()
                    return 2
        self.data.qpos[self.addresses] = hold_arm
        self.data.qvel[self.dofs] = 0
        mj.mj_forward(self.model, self.data)
        touching = {int(g) for pair in self.data.contact.geom for g in pair if target_id in pair}
        return len(pads & touching)

    def bind_selected_object(self, mask):
        """Bind the vision selection to the physics body for contact and lift verification."""
        ids = self.visible_geom_ids("left")
        candidates = [self.model.geom(item["name"]).id for item in self.placements]
        counts = [np.count_nonzero(mask & (ids == geom)) for geom in candidates]
        index = int(np.argmax(counts))
        if counts[index] <= mask.sum() / 2:
            raise RuntimeError("Selected mask does not cover a workbench object")
        self.target_id = candidates[index]
        self.target_body_id = self.model.geom_bodyid[self.target_id]
        self.target = self.data.xpos[self.target_body_id].copy()
        self.model.eq_obj2id[self.model.equality("grasp_hold").id] = self.target_body_id
        return self.placements[index]

    def move(self, position, quaternion):
        """Apply a short pose increment using MuJoCo FK and bounded Jacobian IK."""
        start = self.data.qpos[self.addresses].copy()
        target_quat = np.roll(quaternion, 1)
        end_id = self.model.body("end_link").id
        for _ in range(100):
            rotation, pos = self.pose()
            current = np.roll(StereoApproach._quat_from_R(rotation), 1)
            inverse = np.empty(4)
            delta = np.empty(4)
            error_rot = np.empty(3)
            mj.mju_negQuat(inverse, current)
            mj.mju_mulQuat(delta, target_quat, inverse)
            mj.mju_quat2Vel(error_rot, delta, 1.)
            error_pos = position - pos
            if np.linalg.norm(error_pos) < 0.0005 and np.linalg.norm(error_rot) < 0.005:
                return True
            jp = np.zeros((3, self.model.nv))
            jr = np.zeros_like(jp)
            mj.mj_jacBody(self.model, self.data, jp, jr, end_id)
            jac = np.vstack((jp, jr))[:, self.dofs]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6),
                                         np.r_[error_pos, error_rot])
            q = self.data.qpos[self.addresses] + np.clip(dq, -0.10, 0.10)
            self.data.qpos[self.addresses] = np.clip(q, *self.limits.T)
            mj.mj_forward(self.model, self.data)
        self.data.qpos[self.addresses] = start
        mj.mj_forward(self.model, self.data)
        print("MuJoCo IK did not converge")
        return False

    def measure(self, tip_offset):
        rotation, pos = self.pose()
        vector = self.target - pos - tip_offset * rotation[:, 0]
        axial = float(vector @ rotation[:, 0])
        lateral = float(np.linalg.norm(vector - axial * rotation[:, 0]))
        return np.linalg.norm(vector), axial, lateral


@dataclass
class TargetMeasurement:
    bbox: tuple
    mask: np.ndarray
    rgb: np.ndarray
    fused_depth: np.ndarray
    stereo_depth: np.ndarray
    surface: float
    rotation: np.ndarray
    end: np.ndarray
    segmentation: np.ndarray



class SimServo(StereoApproach, Node):
    def __init__(self, sim, moveit=False, position_bias=None, refine_position=False):
        super().__init__("nanotrack_sim_servo")
        self.plan_client = None
        self.scene_ids = set()
        if moveit:
            from moveit_msgs.msg import PlanningSceneComponents
            from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPlanningScene
            self.plan_client = self.create_client(GetMotionPlan, "/plan_kinematic_path")
            if not self.plan_client.wait_for_service(timeout_sec=8.0):
                raise RuntimeError("MoveIt /plan_kinematic_path is unavailable")
            self.scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
            if not self.scene_client.wait_for_service(timeout_sec=4.0):
                raise RuntimeError("MoveIt /apply_planning_scene is unavailable")
            read_scene = self.create_client(GetPlanningScene, "/get_planning_scene")
            if not read_scene.wait_for_service(timeout_sec=4.0):
                raise RuntimeError("MoveIt /get_planning_scene is unavailable")
            request = GetPlanningScene.Request(components=PlanningSceneComponents(
                components=PlanningSceneComponents.WORLD_OBJECT_NAMES))
            future = read_scene.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=4.)
            if not future.done() or future.result() is None:
                raise RuntimeError("MoveIt did not return workbench object names")
            self.scene_ids = {obj.id for obj in future.result().scene.world.collision_objects
                              if obj.id.startswith("mujoco_workbench_")}
            self.destroy_client(read_scene)
        self.sim = sim
        self.min_stereo_depth = sim.min_depth
        self.position_bias = np.zeros(3) if position_bias is None else np.asarray(position_bias)
        self.refine_position = refine_position
        self.terminal_metrics = {}
        self.rgb = self.right = self.sd = self.K = None
        for topic, attr, dtype, channels in (
            ("/stereo/left/image_raw", "rgb", np.uint8, 3),
            ("/stereo/right/image_raw", "right", np.uint8, 3),
            ("/stereo/depth_stereo", "sd", np.float32, 1),
        ):
            def receive(msg, attr=attr, dtype=dtype, channels=channels):
                shape = (msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width)
                setattr(self, attr, np.frombuffer(msg.data, dtype=dtype).reshape(shape))
            self.create_subscription(Image, topic, receive, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/stereo/left/camera_info",
                                 self.camera_info, qos_profile_sensor_data)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.track_pub = self.create_publisher(String, "/servo/track", 10)
        self.trackr_pub = self.create_publisher(String, "/servo/track_r", 10)
        self.path = []
        self.on_move = None
        self.on_terminal_motion = None
        self.boxes = {}
        self.track_frames = {}
        for attr, topic in (("rgb", "/servo/track"), ("right", "/servo/track_r")):
            def receive_box(msg, attr=attr):
                self.boxes[attr] = tuple(round(float(v)) for v in msg.data.split(",")[1:])
                if getattr(self, attr) is not None:
                    self.track_frames[attr] = self.annotated(attr)
            self.create_subscription(String, topic, receive_box, 10)

    def camera_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def spin(self, seconds):
        rclpy.spin_once(self, timeout_sec=seconds)

    def refresh(self):
        self.rgb = self.right = self.sd = self.K = None
        for _ in range(10):
            self.sim.publish()
            for _ in range(8):
                self.spin(0.02)
            if all(value is not None for value in (self.rgb, self.right, self.sd, self.K)):
                return
        raise RuntimeError("MuJoCo stereo frames did not arrive on ROS 2")

    def end_pose(self):
        tf = self.tf.lookup_transform("base_link", "end_link", rclpy.time.Time()).transform
        q = tf.rotation
        quat = (q.x, q.y, q.z, q.w)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, np.roll(quat, 1))
        return rotation.reshape(3, 3), np.array([tf.translation.x, tf.translation.y, tf.translation.z]), quat

    def move_pose(self, position, quaternion):
        sim = self.sim
        start = sim.data.qpos[sim.addresses].copy()
        if not sim.move(position, quaternion):
            return False
        if sim.pad_ids:
            finish = sim.data.qpos[sim.addresses].copy()
            sim.data.qpos[sim.addresses] = start
            mj.mj_forward(sim.model, sim.data)
            if not self.grasp_move(finish, close=False, on_motion=self.on_terminal_motion):
                return False
        else:
            self.refresh()
        self.path.append(sim.measure(self.tip_offset))
        if self.on_move is not None:
            self.on_move()
        return True

    def annotated(self, attr):
        frame = getattr(self, attr).copy()
        if attr in self.boxes:
            x, y, w, h = self.boxes[attr]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        return frame

    def snapshot(self, output, attr):
        cv2.imwrite(str(output), self.annotated(attr))

    def observe(self, roi=None):
        from ultralytics import FastSAM

        if not hasattr(self, "fastsam"):
            self.fastsam = FastSAM(str(ROOT / "yolo/FastSAM-s.pt"))
        x, y, w, h = self.bbox(self.rgb) if roi is None else roi
        x1, y1 = min(WIDTH, x + w), min(HEIGHT, y + h)
        x, y = max(0, x), max(0, y)
        result = self.fastsam(self.rgb, retina_masks=True, imgsz=640,
                              conf=0.20, device="cpu", verbose=False)[0]
        if result.masks is None:
            raise RuntimeError("FastSAM returned no target masks")
        masks = result.masks.data.cpu().numpy() > 0.5
        target_pixels = np.zeros((HEIGHT, WIDTH), dtype=bool)
        target_pixels[y:y1, x:x1] = True
        overlaps = (masks & target_pixels).sum(axis=(1, 2))
        intersections = overlaps / np.maximum((masks | target_pixels).sum(axis=(1, 2)), 1)
        index = int(intersections.argmax())
        if intersections[index] < 0.25:
            raise RuntimeError(f"FastSAM could not isolate the target (IoU {intersections[index]:.2f})")
        self.target_mask = masks[index]
        self.sim.seg_overlay = self.rgb.copy()
        self.sim.seg_overlay[self.target_mask] = (
            0.55 * self.rgb[self.target_mask] + 0.45 * np.array([55, 216, 70])
        ).astype(np.uint8)
        cv2.putText(self.sim.seg_overlay, f"FastSAM target {index}", (18, 32), 0,
                    0.8, (55, 235, 90), 2, cv2.LINE_AA)
        print(f"OBSERVE / FastSAM: target={index} overlap={intersections[index]:.2f}", flush=True)
        self.sim.publish()
        return cv2.boundingRect(self.target_mask.astype(np.uint8))

    def measure_target(self, stage, roi=None):
        try:
            x, y, w, h = self.observe(roi)
        except RuntimeError as exc:
            print(f"TARGET DEPTH {stage}: {exc}", flush=True)
            return None
        mask = self.target_mask
        central = np.zeros_like(mask)
        central[y + h // 3:y + 2 * h // 3, x + w // 3:x + 2 * w // 3] = True
        fused = self.sim.fused_depth(self.rgb)
        measured = self.sim.latest_stereo if self.sim.filter_occlusion else fused
        valid = mask & (measured > 0)
        samples = measured[valid & central]
        coverage = float(valid.sum() / max(1, mask.sum()))
        print(f"TARGET DEPTH {stage}: coverage={coverage:.1%} central={samples.size}", flush=True)
        if samples.size < 20 or coverage < 0.25:
            return None
        rotation, end, _ = self.end_pose()
        return TargetMeasurement((x, y, w, h), mask.copy(), self.rgb.copy(), fused,
                                 self.sim.latest_stereo.copy(),
                                 float(np.median(samples)), rotation, end,
                                 self.sim.seg_overlay.copy())

    def pick_target(self, show_stage, output, target_roi=None, previous_measurement=None):
        from hggd_core import HGGD
        from stereo_hggd import draw_axes

        measurement = self.measure_target("near", target_roi)
        if measurement is None:
            measurement = previous_measurement
            if measurement is None:
                print("GRASP REFUSED: no reliable target depth")
                return False
            print("GRASP: using the last reliable observation from the open-gripper pose")
        x, y, w, h = measurement.bbox
        rgb, depth = measurement.rgb, measurement.fused_depth
        self.sim.seg_overlay = measurement.segmentation
        color = None
        if self.sim.sort_zones:
            color = classify_color(rgb, measurement.mask)
            if color is None:
                print("SORT stopped: target color could not be identified", flush=True)
                return False
            self.terminal_metrics["sort_color"] = color
            print(f"SORT classified target from masked wrist RGB as {color}", flush=True)
            show_stage(f"CLASSIFY | {color}")
        show_stage("HGGD | grasp candidates")
        detector = HGGD(str(ROOT / "tools/hggd/vendor/hggd_checkpoint.pth"))
        roi = (x - 35, y - 35, x + w + 35, y + h + 35)
        result = detector.run(rgb, depth * 1000, self.K, roi=roi, mask=measurement.mask,
                              z_min_mm=100, z_max_mm=500, topk=10)
        candidates = result["grasps6d"]
        print(f"HGGD: {len(candidates)} 6-DoF candidates, stats={result['stats']}", flush=True)
        cv2.imwrite(str(output / "fastsam.png"), self.sim.seg_overlay)
        model_overlay = draw_axes(rgb, candidates, self.K, limit=5)
        if candidates:
            self.sim.grasp_overlay = model_overlay
            cv2.imwrite(str(output / "hggd_grasps.png"), model_overlay)
            self.sim.publish()
        sim = self.sim
        rotation, end = measurement.rotation, measurement.end
        cam = rotation @ R_EC
        origin = rotation @ T_EC + end
        footprint_yaw = None
        if sim.placements:
            geometry = estimate_side_grasp(measurement.mask, measurement.stereo_depth, self.K,
                                           cam, origin, sim.table_z + (
                                               sim.loading_height if sim.target_id == sim.model.geom("target").id else 0.))
            if geometry is None:
                print("GRASP REFUSED: could not estimate the top surface from wrist stereo", flush=True)
                return False
            center, footprint_yaw = geometry
            print(f"GRASP stereo footprint center={center.round(4)}, "
                  f"yaw={np.rad2deg(footprint_yaw):.1f} deg", flush=True)
        else:
            ray = np.linalg.solve(self.K, [x + w / 2, y + h / 2, 1.0])
            center_cam = measurement.surface * ray + BALL_RADIUS * ray / np.linalg.norm(ray)
            center = origin + cam @ center_cam
            center[2] += 0.002  # Align the pad faces with the sphere equator.
            print(f"GRASP target from measured sphere depth={measurement.surface:.3f} "
                  f"center={center.round(4)}", flush=True)
        # The SDK meshes have the finger pads on local -X. Use a tabletop
        # side pinch with a closing direction ranked by HGGD.
        up = np.array([0., 0., 1.])
        closing = cam @ np.asarray(candidates[0]["rotation"])[:, 1] if candidates else rotation[:, 1]
        closing[2] = 0
        if np.linalg.norm(closing) < 0.05:
            closing = np.array([0., 1., 0.])
        closing /= np.linalg.norm(closing)
        print(f"GRASP wrist orientation ranking: {'HGGD' if candidates else 'tool-axis fallback'}", flush=True)
        target_truth = sim.data.xpos[sim.target_body_id]
        print(f"GRASP ground-truth center error={np.linalg.norm(center - target_truth) * 1000:.1f} mm",
              flush=True)
        baseline_z = target_truth[2]
        if sim.step_grasp(sim.data.qpos[sim.addresses].copy(), 0.15, close=False) < 0:
            return False
        show_stage("OPEN | gripper")
        pad_offset = 0.044 if color else 0.052
        # Approach above the table, then lower the horizontal finger pads.
        # Rank reachable tabletop orientations by the HGGD closing direction.
        angles = np.deg2rad([0, 15, -15, 30, -30, 45, -45])
        if footprint_yaw is not None:
            face_yaw = (footprint_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            angles = face_yaw + np.deg2rad([0, 10, -10])
        axes = [np.array([np.cos(a), np.sin(a), 0.]) for a in angles]
        if color and footprint_yaw is not None:
            axes[1:] = sorted(axes[1:], key=lambda axis: -abs(float(np.cross(up, axis) @ closing)))
        else:
            axes.sort(key=lambda axis: -abs(float(np.cross(up, axis) @ closing)))
        for axis in axes:
            yaw = np.cross(up, axis)
            grip = center + axis * pad_offset
            pre = grip + up * 0.055
            quat = StereoApproach._quat_from_R(np.column_stack((axis, yaw, up)))
            correction = np.zeros(3)
            q_pre = sim.solve_grasp_ik(pre, quat)
            if q_pre is None:
                continue
            q_grip = sim.solve_grasp_ik(grip, quat, seed=q_pre)
            if q_grip is None or not sim.check_trajectory([q_pre, q_grip], close=False):
                continue
            if color is not None:
                offset = np.r_[sim.sort_zones[color] - center[:2],
                               0. if sim.target_id == sim.model.geom("target").id else sim.loading_height]
                destination = grip + offset
                q_transfer = sim.solve_grasp_ik(destination + 0.050 * up, quat, seed=q_grip)
                q_release = sim.solve_grasp_ik(destination + SORT_RELEASE_CLEARANCE * up, quat, seed=q_transfer)
                if (q_transfer is None or q_release is None
                        or not sim.check_trajectory([q_transfer, q_release], close=False, ignore_unheld_target=True)):
                    continue
            show_stage("PRE-GRASP | moving above the target")
            if self.terminal_move(pre, quat, close=False, solution=q_pre):
                break
        else:
            print("PRE_GRASP failed: no reachable collision-free grasp orientation")
            return False
        print("PRE_GRASP object", sim.data.xpos[sim.target_body_id].round(4), flush=True)
        show_stage("PRE-GRASP | above target")
        if self.refine_position:
            rotation = np.column_stack((axis, yaw, up))
            correction = self.refine_terminal_position(pre, quat, rotation, show_stage)
            if correction is None:
                return False
        show_stage("APPROACH | lowering the open gripper")
        if not self.lower_or_lift(grip, quat, close=False, correction=correction,
                                  solution=q_grip, straight=color is not None):
            print("APPROACH failed")
            return False
        grip_error = float(np.linalg.norm(sim.pose()[1] - grip) * 1000)
        self.terminal_metrics["grasp_position_error_mm"] = grip_error
        print(f"TERMINAL ground-truth grasp error={grip_error:.1f} mm", flush=True)
        print("APPROACH object", sim.data.xpos[sim.target_body_id].round(4),
              "pads", [sim.data.geom(name + "_pad").xpos.round(4).tolist() for name in FINGERS], flush=True)
        show_stage("CLOSE | closing the finger pads")
        bilateral = sim.step_grasp(sim.data.qpos[sim.addresses].copy(), 0.45, close=True, attach=True,
                                   on_motion=self.on_terminal_motion)
        self.refresh()
        if bilateral < 0:
            return False
        show_stage(f"CLOSE | {bilateral}/2 finger contacts")
        print(f"CLOSE contacts={bilateral}/2 fingers={sim.data.qpos[sim.finger_qpos].round(4)} "
              f"object={sim.data.xpos[sim.target_body_id].round(4)}", flush=True)
        equation = sim.model.equality("grasp_hold").id
        if bilateral != 2 or not sim.data.eq_active[equation]:
            return False
        print("ATTACH MuJoCo weld activated after bilateral pad contact", flush=True)
        show_stage("LIFT | raising the object")
        if not self.lower_or_lift(grip + up * 0.05, quat, close=True, correction=correction,
                                  straight=color is not None):
            print("LIFT failed")
            return False
        contacts = sim.step_grasp(sim.data.qpos[sim.addresses].copy(), 0.45, close=True)
        if contacts < 0:
            return False
        self.refresh()
        lift = sim.data.xpos[sim.target_body_id, 2] - baseline_z
        show_stage(f"VERIFY | object lifted {lift * 1000:.1f} mm")
        self.terminal_metrics.update(lift_mm=float(lift * 1000), bilateral_contacts=contacts)
        print(f"VERIFY lift={lift:.4f} m contacts={contacts}/2", flush=True)
        end_r, end_pos = sim.pose()
        rel_pos = end_r.T @ (sim.data.xpos[sim.target_body_id] - end_pos)
        drift = np.linalg.norm(rel_pos - sim.model.eq_data[equation, 3:6])
        self.terminal_metrics["grasp_frame_drift_mm"] = float(drift * 1000)
        print(f"VERIFY grasp-frame displacement={drift:.4f} m", flush=True)
        if lift < 0.035 or drift > 0.01:
            return False
        if color is None:
            return True
        return self.place_sorted(color, quat, correction, destination, q_transfer, q_release, show_stage)

    def place_sorted(self, color, quat, correction, destination, q_transfer, q_release, show_stage):
        sim = self.sim
        up = np.array([0., 0., 1.])
        above = destination + 0.050 * up
        place = destination + SORT_RELEASE_CLEARANCE * up
        show_stage(f"TRANSFER | carrying to the {color} zone")
        if not self.terminal_move(above, quat, close=True, correction=correction,
                                  solution=q_transfer if not self.refine_position else None):
            return False
        show_stage("PLACE | lowering the held object")
        if not self.lower_or_lift(place, quat, close=True, correction=correction, solution=q_release, straight=True):
            return False
        show_stage("RELEASE | opening the gripper")
        sim.data.eq_active[sim.model.equality("grasp_hold").id] = 0
        hold = sim.data.qpos[sim.addresses].copy()
        opening = sim.data.qpos[sim.finger_qpos].copy()
        if sim.step_grasp(hold, 0.40, close=False, opening=opening, on_motion=self.on_terminal_motion) < 0:
            return False
        show_stage("RETREAT | lifting the empty gripper")
        if not self.lower_or_lift(above, quat, close=False, correction=correction, solution=q_transfer, straight=True):
            return False
        target_position = sim.data.xpos[sim.target_body_id].copy()
        zone = sim.sort_zones[color]
        dx, dy = target_position[:2] - zone
        on_zone = any(set(contact.geom) == {sim.zone_ids[color], sim.target_id} for contact in sim.data.contact)
        inside = max(abs(dx), abs(dy)) <= 0.021
        self.terminal_metrics.update(sort_zone_center_m=zone.tolist(), sorted_object_position_m=target_position.tolist(),
                                     sorted_object_on_zone=bool(on_zone), sorted_in_zone=bool(inside))
        print(f"SORT VERIFY zone={color} center error={np.hypot(dx, dy)*1000:.1f} mm "
              f"inside={inside} zone_contact={on_zone}", flush=True)
        if inside and on_zone:
            show_stage(f"VERIFIED | object released in the {color} zone")
        return inside and on_zone

    def lower_or_lift(self, position, quat, close, correction, solution=None, straight=False):
        if not straight or self.refine_position or np.any(self.position_bias):
            return self.terminal_move(position, quat, close, correction,
                                      solution=solution if not self.refine_position else None)
        sim = self.sim
        _, start = sim.pose()
        seed = sim.data.qpos[sim.addresses].copy()
        count = max(1, int(np.ceil(np.linalg.norm(position - start) / 0.004)))
        waypoints = []
        for fraction in np.linspace(0, 1, count + 1)[1:]:
            seed = sim.solve_grasp_ik(start + (position - start) * fraction, quat, seed=seed)
            if seed is None:
                print("TERMINAL Cartesian segment has an unreachable waypoint", flush=True)
                return False
            waypoints.append(seed)
        return self.grasp_move(waypoints[-1], close, on_motion=self.on_terminal_motion, waypoints=waypoints)

    def terminal_move(self, position, quat, close, correction=None, solution=None):
        """Apply the experiment's translation bias after computing a command."""
        command = position if correction is None else position + correction
        sim = self.sim
        nominal = solution if solution is not None else sim.solve_grasp_ik(command, quat)
        if nominal is None:
            return False
        physical = None
        if np.any(self.position_bias):
            physical = sim.solve_grasp_ik(command + self.position_bias, quat, seed=nominal)
            if physical is None:
                print("TERMINAL injected position is outside the reachable workspace")
                return False
        return self.grasp_move(nominal, close, applied_finish=physical, on_motion=self.on_terminal_motion)

    def refine_terminal_position(self, desired, quat, rotation, show_stage):
        correction = np.zeros(3)
        residuals = []
        self.terminal_metrics["pregrasp_optical_error_mm"] = residuals
        for attempt in range(4):
            measured = self.sim.observe_tool(rotation)
            if measured is None:
                print("REFINE stopped: overhead markers missing or inconsistent")
                return None
            delta = desired - measured
            error_mm = float(np.linalg.norm(delta) * 1000)
            residuals.append(error_mm)
            print(f"REFINE camera residual {attempt}: {error_mm:.1f} mm, "
                  f"XYZ correction needed {(delta * 1000).round(1).tolist()}", flush=True)
            show_stage(f"REFINE | optical error {error_mm:.1f} mm")
            if error_mm <= 3.:
                return correction
            if attempt == 3:
                break
            correction += delta * min(1., 0.020 / np.linalg.norm(delta))
            if np.linalg.norm(correction) > 0.040:
                print("REFINE stopped: correction exceeds 40 mm")
                return None
            if not self.terminal_move(desired, quat, close=False, correction=correction):
                return None
        print("REFINE stopped: camera residual did not reach 3 mm")
        return None

    def plan(self, start, finish):
        from moveit_msgs.msg import Constraints, JointConstraint
        from moveit_msgs.srv import GetMotionPlan

        sim = self.sim
        if not self.sync_planning_scene():
            return None
        request = GetMotionPlan.Request()
        motion = request.motion_plan_request
        motion.group_name = "arm"
        motion.pipeline_id = "ompl"
        motion.num_planning_attempts = 3
        motion.allowed_planning_time = 3.0
        motion.max_velocity_scaling_factor = 0.3
        motion.max_acceleration_scaling_factor = 0.25
        motion.start_state.joint_state.name = JOINTS + list(FINGERS)
        motion.start_state.joint_state.position = np.r_[start, sim.data.qpos[sim.finger_qpos]].tolist()
        motion.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(val),
                            tolerance_above=0.001, tolerance_below=0.001, weight=1.)
            for name, val in zip(JOINTS, finish)
        ])]
        future = self.plan_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.)
        if not future.done() or future.result() is None:
            print("MOVEIT no motion plan response", flush=True)
            return None
        response = future.result().motion_plan_response
        if response.error_code.val != 1:
            print(f"MOVEIT planning failed ({response.error_code.val}): {response.error_code.message}",
                  flush=True)
            return None
        trajectory = response.trajectory.joint_trajectory
        order = [trajectory.joint_names.index(name) for name in JOINTS]
        print(f"MOVEIT planned {len(trajectory.points)} points", flush=True)
        return [np.array(point.positions)[order] for point in trajectory.points]

    def sync_planning_scene(self, clear=False):
        from moveit_msgs.msg import CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene
        from mujoco_planning_scene import collision_objects

        sim = self.sim
        # MuJoCo controls contact with the selected object and the carried body.
        objects = [] if clear else list(collision_objects(sim, (sim.object_ids - {sim.target_id}) | sim.support_ids))
        current = {obj.id for obj in objects}
        objects.extend(CollisionObject(id=name, operation=CollisionObject.REMOVE)
                       for name in sorted(self.scene_ids - current))
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        request.scene.world.collision_objects = objects
        future = self.scene_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=4.)
        if not future.done() or future.result() is None or not future.result().success:
            print("MOVEIT failed to synchronize workbench geometry", flush=True)
            return False
        self.scene_ids = current
        return True

    def grasp_move(self, finish, close, applied_finish=None, on_motion=None, waypoints=None):
        sim = self.sim
        start = sim.data.qpos[sim.addresses].copy()
        if waypoints is None:
            waypoints = self.plan(start, finish) if self.plan_client is not None else [finish]
        if not waypoints:
            return False
        if applied_finish is not None:
            offset = applied_finish - waypoints[-1]
            waypoints = [point + offset * fraction for point, fraction in
                         zip(waypoints, np.linspace(0, 1, len(waypoints) + 1)[1:])]
            lower, upper = sim.limits.T
            if np.any(np.asarray(waypoints) < lower - 1e-4) or np.any(np.asarray(waypoints) > upper + 1e-4):
                print("TERMINAL injected trajectory exceeds the joint limits")
                return False
        samples = []
        for waypoint in waypoints:
            steps = max(1, int(np.ceil(np.max(np.abs(waypoint - start)) / 0.010)))
            for ratio in np.linspace(0, 1, steps + 1)[1:]:
                samples.append(start + ratio * (waypoint - start))
            start = waypoint
        if not sim.check_trajectory(samples, close):
            return False
        for i, sample in enumerate(samples):
            if sim.step_grasp(sample, 0.012, close) < 0:
                self.refresh()
                return False
            if on_motion is not None:
                on_motion(0.012)
            elif i % 6 == 0:
                sim.publish_state()
        self.refresh()
        return True

    def bbox(self, frame):
        # Seed once per stage from the visible orange object, like bbox mode.
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                           (0, 140, 65), (24, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count <= 1:
            raise RuntimeError("Target is outside the camera image")
        return tuple(stats[1 + stats[1:, 4].argmax(), :4])


class SimulationWindow:
    def __init__(self, servo, terminal_slowdown=1.):
        self.servo = servo
        self.frames = []
        self.closed = False
        self.terminal_slowdown = terminal_slowdown
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1100, 655)

    @staticmethod
    def depth_panel(depth, excluded=None):
        if depth is None:
            return None
        # Match the valid left-image search area used by SGBM. Keep the ROS
        # depth messages in full native coordinates for the vision pipeline.
        roi = depth[:, STEREO_DISPARITIES:]
        finite = np.nan_to_num(roi, nan=0., posinf=1., neginf=0.)
        color = cv2.applyColorMap(np.uint8(255 * (1 - np.clip(finite, 0, 1))),
                                  cv2.COLORMAP_TURBO)
        color[finite <= 0.] = (14, 14, 14)
        if excluded is not None:
            color[excluded[:, STEREO_DISPARITIES:]] = (105, 105, 105)
        return color

    def show(self, stage):
        if self.closed:
            return
        sim = self.servo.sim
        distance, axial, lateral = sim.measure(self.servo.tip_offset)
        tiles = (
            ("FastSAM | selected mask", sim.seg_overlay),
            ("HGGD | 6-DoF grasp candidates", sim.grasp_overlay),
            ("NanoTrack | left eye", self.servo.track_frames.get("rgb", self.servo.rgb)),
            ("NanoTrack | right eye", self.servo.track_frames.get("right", self.servo.right)),
            (f"MuJoCo GT depth | x >= {STEREO_DISPARITIES} px | 0-1 m", self.depth_panel(sim.latest_gt)),
            (f"SGBM | x >= {STEREO_DISPARITIES} | gray: gripper",
             self.depth_panel(sim.latest_stereo, sim.latest_gripper_exclusion)),
        )
        w, h, header, footer = 560, 315, 40, 85
        depth_height = round(w * HEIGHT / (WIDTH - STEREO_DISPARITIES))
        depth_y = 2 * (h + header)
        layout = np.full((depth_y + depth_height + header + footer, w * 2, 3),
                         (30, 28, 25), dtype=np.uint8)
        for i, (name, frame) in enumerate(tiles):
            is_depth = i >= 4
            tile_h = depth_height if is_depth else h
            interpolation = cv2.INTER_NEAREST if is_depth else cv2.INTER_AREA
            x, y = (i % 2) * w, (i // 2) * (h + header)
            cv2.putText(layout, name, (x + 14, y + 27), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, (240, 240, 240), 1, cv2.LINE_AA)
            if frame is not None:
                layout[y + header:y + header + tile_h, x:x + w] = cv2.resize(
                    frame, (w, tile_h), interpolation=interpolation)
        y = depth_y + depth_height + header
        cv2.putText(layout, stage, (16, y + 29), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (239, 239, 239), 1, cv2.LINE_AA)
        cv2.putText(layout, f"Distance {distance * 1000:.1f} mm   Axis {axial * 1000:.1f} mm   "
                    f"Lateral {lateral * 1000:.1f} mm    |    R: replay   Q: close",
                    (16, y + 63), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
        self.frames.append((layout, sim.state_vector(), 400))
        self.present(layout, 250)

    def terminal_motion(self, seconds):
        if self.closed:
            return
        frame = self.frames[-1][0]
        sim = self.servo.sim
        state = sim.state_vector()
        delay = max(1, round(seconds * self.terminal_slowdown * 1000))
        sim.publish_state(state)
        self.frames.append((frame, state, delay))
        self.present(frame, delay)

    def present(self, frame, delay):
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(delay)
        self.closed = (key in (ord("q"), 27)
                       or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1)
        return key

    def hold(self, publish=None):
        last_publish = 0
        while not self.closed and rclpy.ok():
            if publish is not None and time.monotonic() - last_publish > 1:
                publish()
                last_publish = time.monotonic()
            if self.present(self.frames[-1][0], 80) in (ord("r"), ord("R")):
                for frame, state, delay in self.frames:
                    self.servo.sim.publish_state(state)
                    self.present(frame, delay)
                    if self.closed:
                        break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=B601_DM_URDF,
                        help="Path to the reBot B601-DM URDF")
    parser.add_argument("--output", type=Path, default=Path("out/mujoco_b601_dm"))
    parser.add_argument("--right-init", choices=("image", "nominal"), default="image",
                        help="Seed the right tracker from its image or the original fixed depth")
    parser.add_argument("--moveit", action="store_true", help="Plan arm waypoints via MoveIt 2")
    parser.add_argument("--full-pick", action="store_true", help="Run observation, FastSAM, NanoTrack, HGGD, and grasp")
    parser.add_argument("--ik-bias-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        default=(0., 0., 0.), help="Fixed Cartesian position error injected at terminal execution")
    parser.add_argument("--visual-refine", action="store_true",
                        help="Correct pre-grasp position using an overhead stereo measurement")
    parser.add_argument("--baseline-depth", action="store_true", help="Use the original stereo pipeline for comparison")
    parser.add_argument("--gui", action="store_true", help="Show the live simulation and keep it open for replay")
    parser.add_argument("--polyhedra-seed", type=int, help="Run a workbench scene with four randomized polyhedra")
    parser.add_argument("--sort-color", action="store_true", help="After picking, place the object in its color zone")
    parser.add_argument("--terminal-slowdown", type=float, default=1.,
                        help="Wall-clock slowdown for terminal movement and replay in GUI mode")
    parser.add_argument("--min-depth-mm", type=float, help="Apply a minimum optical depth to simulated wrist stereo")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--select-target", action="store_true",
                        help="Draw a left-eye rectangle, then let FastSAM select the target mask")
    selection.add_argument("--target-box", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                           help="Run the same FastSAM mask selection with a supplied left-eye rectangle")
    args = parser.parse_args()
    if args.target_box is not None:
        x, y, w, h = args.target_box
        if not (args.full_pick and 0 <= x < x + w <= WIDTH and 0 <= y < y + h <= HEIGHT):
            parser.error("--target-box requires --full-pick and a rectangle inside the 640x360 image")
    if args.select_target and not (args.gui and args.full_pick):
        parser.error("--select-target requires --gui and --full-pick")
    if not np.all(np.isfinite(args.ik_bias_mm)) or np.max(np.abs(args.ik_bias_mm)) > 20:
        parser.error("--ik-bias-mm must be finite and within ±20 mm on each axis")
    if (args.visual_refine or np.any(args.ik_bias_mm)) and not args.full_pick:
        parser.error("Position bias and visual refinement require --full-pick")
    if args.moveit and not args.full_pick:
        parser.error("--moveit is supported with --full-pick")
    if args.polyhedra_seed is not None and (args.polyhedra_seed < 0 or not args.full_pick):
        parser.error("--polyhedra-seed requires a nonnegative seed and --full-pick")
    if args.sort_color and args.polyhedra_seed is None:
        parser.error("--sort-color requires --polyhedra-seed")
    if not (np.isfinite(args.terminal_slowdown) and args.terminal_slowdown >= 1):
        parser.error("--terminal-slowdown must be finite and at least 1")
    if args.min_depth_mm is not None and not (np.isfinite(args.min_depth_mm) and args.min_depth_mm > 0):
        parser.error("--min-depth-mm must be finite and positive")
    if not args.urdf.is_file():
        parser.error(f"URDF not found: {args.urdf}. Initialize the reBotArm_control_py submodule.")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Robot URDF: {args.urdf.resolve()}")
    cv2.setNumThreads(2)
    rclpy.init()
    sim = servo = None
    try:
        sys.path.insert(0, str(ROOT / "depth"))
        sim = SimulatedArm(args.urdf, args.full_pick, not args.baseline_depth,
                           args.visual_refine or np.any(args.ik_bias_mm),
                           args.polyhedra_seed, None if args.min_depth_mm is None else args.min_depth_mm / 1000,
                           args.sort_color)
        if args.gui:
            model_file = args.output / "scene.mjb"
            mj.mj_saveModel(sim.model, str(model_file), None)
        servo = SimServo(sim, args.moveit, np.array(args.ik_bias_mm) / 1000, args.visual_refine)
        print(f"TERMINAL injected XYZ bias (mm)={args.ik_bias_mm}; visual refinement={args.visual_refine}")
        if args.full_pick:
            sys.path.insert(0, str(ROOT / "tools" / "hggd"))
            import torch
            torch.set_num_threads(4)
            from mono_fusion import MonoDepth
            sim.mono = MonoDepth(str(ROOT / "depth/models/depth_anything_v2_small.onnx"), side=224)
        servo.refresh()
        window = SimulationWindow(servo, args.terminal_slowdown) if args.gui else None
        stage = "Approach | 100 mm"
        if window is not None:
            window.show("Initial observation")
            servo.on_move = lambda: window.show(stage)
        initial = sim.measure(servo.tip_offset)
        servo.path.append(initial)
        servo.snapshot(args.output / "initial_left.png", "rgb")
        print("Ground truth initial distance, axial, lateral:", initial)

        selected = args.target_box
        if args.select_target:
            selector = "Draw a box around the target | Enter to confirm"
            selected = tuple(cv2.selectROI(selector, servo.rgb, showCrosshair=True, fromCenter=False))
            cv2.destroyWindow(selector)
            if selected[2] <= 0 or selected[3] <= 0:
                print("Target selection cancelled")
                return 1

        def seed_right(left_roi):
            if selected is not None:
                x, y, w, h = left_roi
                disparity = sim.latest_disparity[max(0, y):y + h, max(0, x):x + w]
                samples = disparity[disparity > 2]
                if samples.size < 12:
                    raise RuntimeError("Selected target has too few stereo matches to seed the right tracker")
                return max(0, int(x - np.median(samples))), y, w, h
            return servo.bbox(servo.right) if args.right_init == "image" else None

        initial_bbox = servo.observe(selected) if args.full_pick else servo.bbox(servo.rgb)
        if sim.placements:
            target = sim.bind_selected_object(servo.target_mask)
            layout = dict(seed=args.polyhedra_seed, target=target["name"], min_depth_mm=args.min_depth_mm,
                          objects=sim.placements)
            cv2.imwrite(str(args.output / "initial_scene.png"), sim.overview_frame())
            print(f"WORKBENCH seed={args.polyhedra_seed}, selected={target['shape']}", flush=True)
        if window is not None and args.full_pick:
            window.show("OBSERVE | FastSAM selected target")
        approach = servo.approach_dist(initial_bbox, hold=0,
                                       right_bbox=seed_right(initial_bbox))
        after_approach = sim.measure(servo.tip_offset)
        print("Ground truth after approach:", after_approach)
        stages_metrics = {"approach": sim.depth_metrics()}
        previous_measurement = None
        if approach and args.full_pick and not args.baseline_depth:
            roi = servo.boxes.get("rgb") if selected is not None else None
            previous_measurement = servo.measure_target("open-gripper", roi)
        stage = "Align | 50 mm"
        aligned = False
        if approach:
            if window is not None and args.terminal_slowdown > 1:
                window.show(stage)
                servo.on_terminal_motion = window.terminal_motion
            align_box = servo.observe(servo.boxes.get("rgb", initial_bbox)) if selected is not None else servo.bbox(servo.rgb)
            aligned = servo.align_dist(align_box, hold=0, right_bbox=seed_right(align_box))
        for _ in range(4):
            servo.spin(0.02)
        stages_metrics["aligned"] = sim.depth_metrics()
        distance, axial, lateral = sim.measure(servo.tip_offset)
        print(f"Ground truth final distance={distance:.4f} m axial={axial:.4f} m lateral={lateral:.4f} m")
        np.savetxt(args.output / "ground_truth.csv", servo.path, delimiter=",",
                   header="distance_m,axial_m,lateral_m", comments="")
        servo.snapshot(args.output / "final_left.png", "rgb")
        servo.snapshot(args.output / "final_right.png", "right")
        cv2.imwrite(str(args.output / "final_scene.png"), sim.overview_frame())
        approach_ok = abs(after_approach[0] - 0.10) <= 0.025 and after_approach[2] <= 0.025
        alignment_ok = abs(axial - 0.05) <= 0.025 and lateral <= 0.025
        passed = approach and approach_ok and aligned and alignment_ok
        if args.full_pick and passed:
            if window is not None:
                servo.on_terminal_motion = window.terminal_motion
            passed = servo.pick_target(lambda label: window.show(label) if window is not None else None,
                                       args.output,
                                       servo.boxes.get("rgb") if selected is not None else None,
                                       previous_measurement)
            cv2.imwrite(str(args.output / "final_scene.png"), sim.overview_frame())
            servo.snapshot(args.output / "final_left.png", "rgb")
            servo.snapshot(args.output / "final_right.png", "right")
        stages_metrics["final"] = sim.depth_metrics()
        if sim.placements:
            for item in sim.placements:
                item["final_position_m"] = sim.data.body(item["name"] + "_body").xpos.tolist()
            (args.output / "workbench.json").write_text(json.dumps(layout, indent=2) + "\n")
        if args.full_pick:
            terminal = dict(servo.terminal_metrics, passed=bool(passed),
                            injected_bias_mm=list(args.ik_bias_mm), visual_refine=args.visual_refine,
                            last_blocked_collision=sim.last_collision,
                            terminal_slowdown=args.terminal_slowdown if args.gui else 1.)
            (args.output / "terminal_metrics.json").write_text(json.dumps(terminal, indent=2) + "\n")
        (args.output / "depth_metrics.json").write_text(json.dumps(stages_metrics, indent=2) + "\n")
        np.savez_compressed(args.output / "final_depth.npz", gt_m=sim.latest_gt,
                            stereo_m=sim.latest_stereo, baseline_m=sim.latest_raw_stereo,
                            gripper_exclusion=sim.latest_gripper_exclusion)
        print("Simulation acceptance:", "PASS" if passed else "FAIL")
        if window is not None:
            status = "Completed" if passed else "Stopped before reaching target"
            if not passed and sim.last_collision:
                status = "Collision blocked | " + " / ".join(sim.last_collision["parts"])
            window.show(status)
            cv2.imwrite(str(args.output / "monitor.png"), window.frames[-1][0])
            window.hold(sim.publish_state)
        return 0 if passed else 1
    finally:
        if servo is not None:
            if servo.scene_ids and rclpy.ok():
                servo.sync_planning_scene(clear=True)
            servo.destroy_node()
        if sim is not None:
            sim.renderer.close()
            sim.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
