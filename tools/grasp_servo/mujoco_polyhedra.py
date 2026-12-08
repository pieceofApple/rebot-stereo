"""Seeded workbench objects and stereo geometry for the MuJoCo grasp demo."""
import cv2
import mujoco as mj
import numpy as np


def populate(spec, anchor, table_z, camera_rotation, seed, loading_height=0.):
    world = spec.worldbody
    rng = np.random.default_rng(seed)
    right = camera_rotation[:2, 0].copy()
    right /= np.linalg.norm(right)
    forward = np.array([-right[1], right[0]])
    if forward @ camera_rotation[:2, 2] < 0:
        forward *= -1

    # Leave space between footprints and between the target and its neighbors
    # for the open gripper. Jitter both position and orientation within each area.
    regions = [(0.0, 0.0), (-0.104, -0.058), (0.106, -0.046), (0.042, -0.145)]
    if loading_height:
        # Keep the loading side of the table and both destination areas clear.
        regions = [(0., 0.), (0.020, 0.168), (0.010, -0.208), (0.145, -0.183)]
        right, forward = np.eye(2)
    colors = ([0.13, 0.54, 0.37, 1], [0.41, 0.25, 0.80, 1], [0.16, 0.50, 0.93, 1])
    shapes = list(zip((3, 5, 6), colors))
    rng.shuffle(shapes)
    placements = []
    for index, (lateral, depth) in enumerate(regions):
        lateral_noise, depth_noise = rng.uniform(-1, 1, size=2) * (0.006 if index == 0 else 0.010)
        xy = anchor[:2] + (lateral + lateral_noise) * right + (depth + depth_noise) * forward
        yaw = rng.uniform(-0.14, 0.14) if index == 0 else rng.uniform(-np.pi, np.pi)
        half_height = 0.025 if index == 0 else rng.uniform(0.017, 0.031)
        name = "target" if index == 0 else f"polyhedron_{index}"
        pos = [*xy, table_z + half_height + (loading_height if index == 0 else 0.)]
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        body = world.add_body(name=name + "_body", pos=pos, quat=quat)
        body.add_freejoint()
        contact = dict(name=name, mass=0.04, contype=2, conaffinity=7, friction=[1.3, 0.04, 0.005])
        if index == 0:
            body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.024, 0.024, half_height],
                          material="ball_rubber", **contact)
            shape = "box"
        else:
            sides, color = shapes[index - 1]
            angles = np.arange(sides) * (2 * np.pi / sides)
            ring = rng.uniform(0.027, 0.034) * np.column_stack((np.cos(angles), np.sin(angles)))
            vertices = np.vstack([np.column_stack((ring, np.full(sides, z)))
                                  for z in (-half_height, half_height)])
            faces = []
            for vertex in range(1, sides - 1):
                faces.extend([(0, vertex + 1, vertex), (sides, sides + vertex, sides + vertex + 1)])
            for vertex in range(sides):
                next_vertex = (vertex + 1) % sides
                faces.extend([(vertex, next_vertex, next_vertex + sides),
                              (vertex, next_vertex + sides, vertex + sides)])
            spec.add_mesh(name=name, uservert=vertices.ravel(), userface=np.ravel(faces))
            body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, rgba=color, **contact)
            shape = {3: "triangular prism", 5: "pentagonal prism", 6: "hexagonal prism"}[sides]
        placements.append(dict(name=name, shape=shape, position_m=pos, yaw_deg=float(np.rad2deg(yaw))))
    return placements


def add_sort_zones(spec, anchor, table_z, height):
    zones = {
        "orange": (anchor[:2] + [0.018, -0.103], [0.66, 0.53, 0.42, 1.]),
        "blue-green-purple": (anchor[:2] + [0.144, 0.104], [0.28, 0.41, 0.68, 1.]),
    }
    for index, (xy, color) in enumerate(zones.values()):
        spec.worldbody.add_geom(
            name=f"sort_zone_{index}", type=mj.mjtGeom.mjGEOM_BOX, contype=2, conaffinity=7,
            pos=[*xy, table_z + height / 2], size=[0.046, 0.046, height / 2], rgba=color)
    return {name: xy for name, (xy, _) in zones.items()}


def classify_color(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    hue = hsv[mask & (hsv[:, :, 1] >= 125) & (hsv[:, :, 2] >= 55), 0]
    if hue.size < 50:
        return None
    orange = np.mean((hue <= 24) | (hue >= 174))
    cool = np.mean((hue >= 38) & (hue <= 155))
    if max(orange, cool) < 0.75:
        return None
    return "orange" if orange > cool else "blue-green-purple"


def estimate_side_grasp(mask, stereo_depth, intrinsics, camera_rotation, camera_origin, table_z):
    """Estimate the footprint center from the visible top surface in wrist stereo."""
    interior = cv2.erode(np.uint8(mask), np.ones((3, 3), np.uint8)).astype(bool)
    rows, cols = np.where(interior & (stereo_depth > 0))
    if len(rows) < 40:
        return None
    rays = np.linalg.solve(intrinsics, np.stack([cols, rows, np.ones_like(rows)]))
    points = (camera_rotation @ (rays * stereo_depth[rows, cols])).T + camera_origin
    points = points[(points[:, 2] > table_z + 0.010) & (points[:, 2] < table_z + 0.100)]
    if len(points) < 40:
        return None
    top_z = np.quantile(points[:, 2], 0.85)
    top = points[np.abs(points[:, 2] - top_z) < 0.005]
    if len(top) < 30:
        return None
    median_xy = np.median(top[:, :2], axis=0)
    top = top[np.linalg.norm(top[:, :2] - median_xy, axis=1) < 0.037]
    if len(top) < 30:
        return None
    (x, y), (width, length), angle = cv2.minAreaRect(np.float32(top[:, :2]))
    if min(width, length) < 0.013 or max(width, length) > 0.075:
        return None
    return np.array([x, y, (top_z + table_z) / 2]), np.deg2rad(angle)
