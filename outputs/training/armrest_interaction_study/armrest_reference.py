"""Build and measure physically checked reference interactions for the armrest pilot."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE.with_name("multifurniture_study")))
import furniture
from azimuth.body import BodyModel, MODEL_TO_CHAIR, load_pose, save_pose
from azimuth.collision import assess_mesh
from azimuth.expanded_poses import fk, rodrigues


SIDES = {"left": -1, "right": 1}  # chair x, from the sitter's perspective
ACTIONS = ("neutral", "left_rest", "right_rest", "left_reach", "right_reach")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unit(v):
    return v / np.linalg.norm(v)


def make_asset(level):
    asset = deepcopy(furniture.chair())
    asset.update(id="armchair_" + level, kind="armchair", mesh="furniture.obj", armrests={})
    for part in asset["collision_boxes"]:
        part.setdefault("material","wood")
    top = {"low": .215, "high": .265}[level]
    for side, sign in SIDES.items():
        x = sign * .252
        support = dict(x=[x - .036, x + .036], y=[-.154, .154], z=top)
        asset["armrests"][side] = support
        def part(name, low, high):
            asset["collision_boxes"].append(dict(name=name, min=low, max=high, material="wood"))
        part("armrest_" + side, [support["x"][0], support["y"][0], top - .024],
             [support["x"][1], support["y"][1], top])
        for name, y in (("rear", -.126), ("front", .122)):
            part(f"{side}_{name}_armrest_post", [min(x, sign * .221) - .006, y-.012, -.014],
                 [max(x, sign * .221) + .006, y+.012, top - .024])
    return asset


def palm_regions(body):
    """Select three palmar surface patches of the fixed template near wrist/MCP joints."""
    rest = body.template.detach().cpu().numpy()
    joints = body.rest_joints.detach().cpu().numpy()
    result = {}
    for side, sign in SIDES.items():
        wrist, index, pinky = (20,25,31) if side == "left" else (21,40,46)
        w, i, p = joints[[wrist, index, pinky]]
        targets = {"heel": w + .38 * (.18*i+.82*p-w),
                   "radial": w+.68*(.78*i+.22*p-w),
                   "ulnar": w+.70*(.22*i+.78*p-w)}
        result[side] = {}
        for name, xyz in targets.items():
            planar = np.linalg.norm(rest[:, [0,2]] - xyz[[0,2]], axis=1)
            nearby = np.flatnonzero((planar <= .023) & (-sign * rest[:,0] > .60))
            bottom_y = np.quantile(rest[nearby, 1], .12)
            score = planar[nearby]**2 + 2.0 * (rest[nearby,1]-bottom_y)**2
            result[side][name] = nearby[np.argsort(score)[:4]]
    return result


def measure_palms(vertices, asset, regions):
    vertices = np.asarray(vertices)
    result = {}
    for side, patches in regions.items():
        support = asset["armrests"][side]
        centers = {key: vertices[ids].mean(axis=0) for key,ids in patches.items()}
        inside = {k: (support["x"][0] <= p[0] <= support["x"][1] and
                      support["y"][0] <= p[1] <= support["y"][1]) for k,p in centers.items()}
        gaps = {k: float((p[2]-support["z"])*1000) for k,p in centers.items()}
        normal = unit(np.cross(centers["radial"]-centers["heel"], centers["ulnar"]-centers["heel"]))
        down = float(-normal[2]*SIDES[side])
        near = sum(bool(inside[k] and -.1 <= val <= 10.) for k,val in gaps.items())
        result[side] = dict(region_gap_mm=gaps, regions_inside=int(sum(inside.values())),
            regions_near=near, contact=bool(near >= 2 and down > .5),
            palm_z_m=float(np.mean([p[2] for p in centers.values()])), normal_down=down)
    return result


def global_rotations(body, pose):
    rotations = [rodrigues(pose[0])]
    for i,parent in enumerate(body.parents,1):
        rotations.append(rotations[parent] @ rodrigues(pose[i]))
    return rotations


def axis_angle(mat):
    angle = np.arccos(np.clip((np.trace(mat)-1.)/2., -1., 1.))
    skew = np.array([mat[2,1]-mat[1,2], mat[0,2]-mat[2,0], mat[1,0]-mat[0,1]])
    if angle < 1e-6:
        return .5 * skew
    if np.pi-angle < 1e-4:
        vals, vec = np.linalg.eigh((mat+mat.T)/2)
        axis = vec[:, np.argmax(vals)]
        return angle*(axis if axis@skew >= 0 else -axis)
    return (angle/(2*np.sin(angle))) * skew


def basis(first, second):
    a = unit(first)
    b = unit(second-a*(a@second))
    return np.stack((a,b,np.cross(a,b)),axis=1)


def place_arm(body, initial, translation, side, wrist_target, pitch=0., roll=0.):
    """Offline two-bone construction, native elbow hinge and independently oriented wrist."""
    pose = initial.copy()
    sign = SIDES[side]
    shoulder,elbow,wrist = (16,18,20) if side=="left" else (17,19,21)
    rest = body.rest_joints.numpy().astype(float)
    upper = rest[elbow]-rest[shoulder]
    fore = rest[wrist]-rest[elbow]
    joints = fk(body,initial,translation)
    offset = wrist_target-joints[shoulder]
    distance = np.linalg.norm(offset)
    upper_len,fore_len = np.linalg.norm(upper),np.linalg.norm(fore)
    if not abs(upper_len-fore_len) < distance < upper_len+fore_len:
        raise ValueError("Unreachable wrist target")
    along = unit(offset)
    along_len = (upper_len**2+distance**2-fore_len**2)/(2*distance)
    bend = np.array([sign*.35,-1.,-.15])
    elbow_offset = along*along_len + np.sqrt(upper_len**2-along_len**2)*unit(bend-along*(along@bend))
    fore_target = offset-elbow_offset
    desired = unit(elbow_offset)@unit(fore_target)
    low, high = .015, 2.50
    for _ in range(32):
        angle = (low+high)/2
        rot = rodrigues(np.array([0.,sign*angle,0.]))
        if unit(upper) @ unit(rot@fore) > desired:
            low = angle
        else:
            high = angle
    pose[elbow] = [0.,sign*angle,0.]
    shoulder_global = MODEL_TO_CHAIR.T @ basis(elbow_offset,fore_target) @ basis(upper,rot@fore).T
    parent_global = global_rotations(body,initial)[body.parents[shoulder-1]]
    pose[shoulder] = axis_angle(parent_global.T@shoulder_global)
    # Both sets of fingers face forward, palm down, thumb toward the midline.
    orientation = np.array([[0.,0.,-sign],[-sign,0.,0.],[0.,1.,0.]])
    orientation = rodrigues(np.array([pitch,0.,0.])) @ rodrigues(np.array([0.,roll,0.])) @ orientation
    fore_global = shoulder_global @ rot
    pose[wrist] = axis_angle(fore_global.T @ MODEL_TO_CHAIR.T @ orientation)
    return pose


def mesh(body,q,t):
    with torch.no_grad():
        v,j = body(torch.from_numpy(q),torch.from_numpy(t))
    return v.numpy(), j.numpy()


def physical_pass(geometry):
    gaps = [x for x in geometry["seat_gap_mm"].values() if x is not None]
    return bool(gaps and -.1 <= min(gaps) <= 5. and geometry["ground_penetration_mm"] <= .1
                and geometry["maximum_sampled_penetration_mm"] <= .1
                and not any(geometry["intersecting_triangles_by_component"].values())
                and not geometry["components_enclosed_by_human_mesh"])


def resting_pose(body,q,t,asset,side,regions):
    support = asset["armrests"][side]
    xx = np.mean(support["x"])
    hand_parts = np.flatnonzero(body.weights[:,20 if side=="left" else 21].numpy() > .015)
    for yy in (.073,.055,.082,.095):
        for pitch in (.10,.04,.18,-.06):
            for local_roll in (-.28,-.36,-.20,0.,.15):
                roll = -SIDES[side] * local_roll
                wrist = np.array([xx,yy,support["z"]+.031])
                for _ in range(3):
                    out = place_arm(body,q,t,side,wrist,pitch,roll)
                    v,j = mesh(body,out,t)
                    part = v[hand_parts]
                    mask = ((abs(part[:,0]-xx) < .037) &
                            (part[:,1]>=support["y"][0]-.001) & (part[:,1] <= support["y"][1]+.002))
                    wrist[2] += support["z"] + .001 - part[mask,2].min()
                out = place_arm(body,q,t,side,wrist,pitch,roll)
                v,j = mesh(body,out,t)
                palm = measure_palms(v,asset,regions)[side]
                if not palm["contact"]:
                    continue
                geo = assess_mesh(v,body.faces,asset,body.template)
                if physical_pass(geo):
                    return out
    raise ValueError(f"No valid supported palm {side} {asset['id']}; last={palm}")


def build():
    torch.set_num_threads(3)
    body = BodyModel(ROOT/"model/smplx/SMPLX_NEUTRAL.npz")
    qseed,translation = load_pose(ROOT/"model/seated_pose.npz")
    # All offline examples share this 1-mm clearance allowance for SMPL-X pose blendshapes.
    translation[1] += .001
    regions = palm_regions(body)
    write(HERE/"references/palm_regions.json",{side:{k:ids.tolist() for k,ids in patches.items()}
                                              for side,patches in regions.items()})
    rows = []
    geometries = {}
    for level in ("low","high"):
        asset = make_asset(level)
        folder = HERE/"furniture"/asset["id"]
        write(folder/"furniture.json",asset)
        verts,faces=furniture.parts_mesh(asset["collision_boxes"])
        lines=["# Azimuth parametric armchair, metres"]
        lines.extend("v %.9f %.9f %.9f"%tuple(v) for v in verts)
        lines.extend("f "+" ".join(str(i+1) for i in face) for face in faces)
        (folder/"furniture.obj").write_text("\n".join(lines)+"\n",encoding="ascii")
        furniture.geometry(folder)
        geometries[level] = asset
    for family_number in (1,2):
        family = f"pilot_{family_number:02d}"
        q = qseed.copy()
        # Upper spine and neck differ between families. Feet and pelvis remain in support.
        if family_number == 2:
            q[9,1] += .12
            q[12,0] += .07
            q[15,1] -= .06
        for level,asset in geometries.items():
            for action in ACTIONS:
                qfit=q.copy()
                if action != "neutral":
                    side,motion=action.split("_")
                    if motion == "rest":
                        qfit = resting_pose(body,q,translation,asset,side,regions)
                    else:
                        target=np.array([SIDES[side]*(.124+.012*family_number),
                                         .439+.007*family_number,.443+.010*family_number])
                        qfit = place_arm(body,q,translation,side,target)
                v,j=mesh(body,qfit,translation)
                geo=assess_mesh(v,body.faces,asset,body.template)
                palms=measure_palms(v,asset,regions)
                correct = all(value["contact"] == (action == side+"_rest") for side,value in palms.items())
                if not (physical_pass(geo) and correct):
                    raise RuntimeError(f"{family} {level} {action} failed: {geo} {palms}")
                name=f"{family}_{level}_{action}"
                folder=HERE/"references/cases"/name/"reference"
                folder.mkdir(exist_ok=True,parents=True)
                save_pose(folder/"pose.npz",qfit,translation)
                np.savez_compressed(folder/"mesh.npz",vertices=v,faces=body.faces,joints=j)
                write(folder/"checks.json",dict(physics=geo,palms=palms))
                rows.append(dict(id=name,family=family,action=action,furniture=asset["id"],
                                 pose_file=(folder/"pose.npz").relative_to(HERE).as_posix()))
                print(name, flush=True)
    write(HERE/"references/pilot.json",dict(examples=rows,units="m",source="engineered Blender-compatible SMPL-X poses"))


if __name__ == "__main__":
    build()
