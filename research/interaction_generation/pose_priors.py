"""Anatomical soft targets and interpretable pose measurements."""
import numpy as np
from scipy.spatial.transform import Rotation


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def body_axes(joints):
    up = unit(joints[:,12]-joints[:,0])
    side = unit(joints[:,17]-joints[:,16])
    forward = unit(np.cross(up,side))
    side = unit(np.cross(forward,up))
    return side,forward,up


def arm_vectors(joints,side):
    upper = joints[:,18+side]-joints[:,16+side]
    lower = joints[:,20+side]-joints[:,18+side]
    return upper,lower


def seated_recline_residual(joints):
    """Discourage extreme unsupported recline in the pelvis heading."""
    hips = joints[:,2]-joints[:,1]
    forward = unit(np.column_stack((-hips[:,1],hips[:,0],np.zeros(len(joints)))))
    torso = unit(joints[:,12]-joints[:,0])
    sagittal = np.sum(torso*forward,axis=1)
    return (.85*np.maximum(-sagittal-np.sin(np.deg2rad(12.)),0))[:,None]


_FREE_ARM_VARIANTS = (
    # Total lowering, forward swing, collar contribution, humeral axial roll, in degrees.
    (43., 4., 1., 5.), (43., 8., 1., 0.), (43., 8., 3., 0.), (41., 4., 1., 0.),
    (43., 8., 1., 5.), (41., 4., 3., 0.), (43., 12., 1., 0.), (43., 12., 3., 0.),
)
# Rotate each native rest forearm towards the anterior tangent of its humerus
# at 18 degrees. The halfway rotations of the two audited shapes handle the
# asymmetric native rest bone directions without changing body-model geometry.
_RELAXED_ELBOW = np.array(((.0122998, -.1654803, -.3622353),
                          (-.0118389, .2749852, .1144635)))


def relaxed_arm_pose(q,side,variant,hand_mean=None,seated=False,elevated_support=False):
    """Seed a lowered arm with coupled collar, shoulder and slight geometric elbow flexion."""
    s = (-1,1)[side]
    # Start slightly farther forward when the feet are supported above the floor.
    start = int(elevated_support and not seated)
    lower,forward,collar,axial = _FREE_ARM_VARIANTS[(variant+start)%len(_FREE_ARM_VARIANTS)]
    q[13+side] = (Rotation.from_euler("y",s*3.,degrees=True)
                  * Rotation.from_euler("z",s*collar,degrees=True)).as_rotvec()
    q[16+side] = (Rotation.from_euler("y",s*forward,degrees=True)
                  * Rotation.from_euler("z",s*(lower-collar),degrees=True)
                  * Rotation.from_euler("x",s*axial,degrees=True)).as_rotvec()
    q[18+side] = _RELAXED_ELBOW[side]
    q[20+side] = np.deg2rad([s*1.,s*4.,s*3.])
    if hand_mean is not None:
        a = side*15
        q[25+a:40+a] = .25*hand_mean[a:a+15]


def supportive_posture_residual(q,joints):
    """Control gratuitous side bend, axial twist and crouching in standing support."""
    sideways,forward,up = body_axes(joints)
    hips_side = unit(joints[:,2]-joints[:,1])
    feet_side = unit(joints[:,8]-joints[:,7])
    # Side bend is measured in the posed hip frame rather than camera yaw.
    side_bend = np.einsum("ij,ij->i",up,hips_side)
    twist = np.einsum("ij,ij->i",forward,hips_side)
    hip_level = hips_side[:,2]
    shoulder_level = sideways[:,2]
    knees = joints[:,[4,5]]
    hips = joints[:,[1,2]]
    ankles = joints[:,[7,8]]
    inward_direction = np.einsum("bij,bj->bi",knees-(hips+ankles)*.5,feet_side)
    valgus = inward_direction*np.array([1.,-1.])
    bend = np.arccos(np.clip(np.sum(unit(knees-hips)*unit(ankles-knees),axis=-1),-1.,1.))
    return np.concatenate([
        np.maximum(np.abs(side_bend)-.047,0)[:,None]*.36,
        np.maximum(np.abs(twist)-.08,0)[:,None]*.23,
        np.maximum(np.abs(hip_level)-.072,0)[:,None]*.22,
        np.maximum(np.abs(shoulder_level)-.085,0)[:,None]*.16,
        np.maximum(valgus-.016,0)*.64,
        np.maximum(bend-np.deg2rad(31.),0)*.095,
        np.maximum(np.abs(q[:,[3,6,9],1])-.10,0)*.08,
        np.maximum(np.abs(q[:,[3,6,9],2])-.08,0)*.10,
    ],axis=1)


def shoulder_metrics(joints):
    side,forward,up = body_axes(joints)
    hip_axis = unit(joints[:,2]-joints[:,1])
    tilt = np.rad2deg(np.arcsin(np.clip(np.sum(up*hip_axis,axis=1),-1.,1.)))
    twist = np.rad2deg(np.arcsin(np.clip(np.sum(forward*hip_axis,axis=1),-1.,1.)))
    floor_angle,knee_angles,outboard,elbow_back,flex = [],[],[],[],[]
    for i,s in enumerate((-1,1)):
        upper,lower = arm_vectors(joints,i)
        floor_angle.append(np.rad2deg(np.arccos(np.clip(-unit(upper)[:,2],-1.,1.))))
        outboard.append(1000*s*np.sum(upper*side,axis=1))
        elbow_back.append(1000*np.sum(lower*forward,axis=1))
        flex.append(np.rad2deg(np.arccos(np.clip(np.sum(unit(upper)*unit(lower),axis=1),-1,1))))
        thigh = joints[:,4+i]-joints[:,1+i]
        calf = joints[:,7+i]-joints[:,4+i]
        knee_angles.append(np.rad2deg(np.arccos(np.clip(np.sum(unit(thigh)*unit(calf),axis=1),-1,1))))
    return [
        dict(upper_arm_from_down_deg=list(map(float,angles)),
             max_elbow_outboard_mm=float(max(outside)),elbow_outboard_mm=list(map(float,outside)),
             elbow_behind_wrist_mm=list(map(float,back)),elbow_flex_deg=list(map(float,elbows)),
             torso_side_bend_deg=float(bend),torso_twist_deg=float(roll),knee_bend_deg=list(map(float,knees)))
        for angles,outside,back,elbows,bend,roll,knees in zip(
            np.column_stack(floor_angle),np.column_stack(outboard),np.column_stack(elbow_back),
            np.column_stack(flex),tilt,twist,np.column_stack(knee_angles),strict=True)
    ]
