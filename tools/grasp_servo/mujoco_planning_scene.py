"""Mirror MuJoCo workbench collision geometry into MoveIt."""
import mujoco as mj
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive


def collision_objects(sim, geom_ids):
    model, data = sim.model, sim.data
    for geom_id in sorted(geom_ids):
        geom = model.geom(geom_id)
        obj = CollisionObject(id="mujoco_workbench_" + geom.name, operation=CollisionObject.ADD)
        obj.header.frame_id = "base_link"
        obj.pose.orientation.w = 1.
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, data.geom_xpos[geom_id])
        quaternion = data.xquat[0].copy()
        mj.mju_mat2Quat(quaternion, data.geom_xmat[geom_id])
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z = quaternion.tolist()
        if geom.type[0] == mj.mjtGeom.mjGEOM_BOX:
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=(2 * geom.size).tolist())]
            obj.primitive_poses = [pose]
        else:
            mesh = model.mesh(int(geom.dataid[0]))
            vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
            faces = model.mesh_face[mesh.faceadr[0]:mesh.faceadr[0] + mesh.facenum[0]]
            obj.meshes = [Mesh(
                vertices=[Point(x=float(x), y=float(y), z=float(z)) for x, y, z in vertices],
                triangles=[MeshTriangle(vertex_indices=face.tolist()) for face in faces])]
            obj.mesh_poses = [pose]
        yield obj
