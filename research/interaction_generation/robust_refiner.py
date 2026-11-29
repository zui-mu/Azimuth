"""Two-stage coarse-pose refinement using witnesses on the unchanged original meshes."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .acceptance import CONTACT_GAP_M, GROUND_HEIGHT_M
from .coarse_foundation_retry import retry_foundation
from .geometry import SURFACE_EPS_M, _triangle_relation
from .hand_seed import dress_hands
from .pose_priors import body_axes, unit
from .seated_foundation import find_foundations
from .solver_core import SparseSkin, sample_atlas, separating_directions
from .thigh_contact import THIGH_SURFACES, THIGH_TOUCH_GAP_M, seed_thigh_hands


_LOWER = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_UPPER = (13, 14, 16, 17, 18, 19, 20, 21)
_MICRO = (1, 2, 4, 5, 7, 8, 10, 11)
_ARM_LINKS = np.array(((16, 18), (18, 20), (17, 19), (19, 21)))
_VIEW = dict(pose_observations=[], view_axes=np.array([[1., 0., 0.], [0., 0., -1.]]))


@dataclass(frozen=True)
class RefinementConfig:
    stage_a_rounds: int = 6
    stage_b_rounds: int = 11
    inner_steps: int = 9
    max_active_cad_pairs: int = 90
    max_active_self_pairs: int = 72
    root_limit_m: float = .16
    stage_a_joint_deg: float = 20.
    stage_b_arm_deg: float = 24.
    stage_b_micro_deg: float = 3.
    seat_fallback_starts: int = 4
    directional_retry_rounds: int = 4


def _split_contacts(contacts):
    return [edge for edge in contacts if edge["role"]=="support"]


def _bounds(stage, config, arm_support):
    if stage=="A":
        joints = _LOWER + (_UPPER if arm_support else ())
        limit = np.full(len(joints),config.stage_a_joint_deg)
        return joints, np.deg2rad(limit), config.root_limit_m
    joints = _UPPER + _MICRO
    limit = [config.stage_b_arm_deg if i in _UPPER else config.stage_b_micro_deg for i in joints]
    return joints, np.deg2rad(limit), 0.


def _project_ball(x, limits):
    magnitude = np.linalg.norm(x,axis=-1)
    return x*np.minimum(1.,limits/np.maximum(magnitude,1e-16))[...,None]


def _triangle_gap(first, second, axis):
    return (second*axis[...,None,:]).sum(-1).min(-1)-(first*axis[...,None,:]).sum(-1).max(-1)


def _spread(rows, limit):
    if len(rows)<=limit:
        return rows
    return rows[np.linspace(0,len(rows)-1,limit,dtype=int)]


def _decode(body, q, t):
    with torch.inference_mode():
        v,j = body(torch.as_tensor(q,dtype=torch.float32),torch.as_tensor(t,dtype=torch.float32))
    return v.numpy(),j.numpy()


def _directions(joints):
    segments = joints[..., _ARM_LINKS[:,1], :] - joints[..., _ARM_LINKS[:,0], :]
    return segments/np.maximum(1e-9,np.linalg.norm(segments,axis=-1,keepdims=True))


def _arm_frame(joints):
    """Limb directions and elbow poles in the sagittal frame of each torso."""
    axes = np.stack(body_axes(joints),axis=-1)
    directions = _directions(joints) @ axes
    upper = joints[:,[18,19]]-joints[:,[16,17]]
    reach = unit(joints[:,[20,21]]-joints[:,[16,17]])
    radial = upper - (upper*reach).sum(-1,keepdims=True)*reach
    reliable = np.clip(np.linalg.norm(radial,axis=-1)/.045,0.,1.)
    poles = unit(radial) @ axes
    outboard = directions[:,[0,2],0]*np.array([-1.,1.])
    return directions,poles,outboard,reliable


def _coarse_upper_seed(base,coarse):
    """Bind the same local arm rotations to the certified base's parent frames."""
    q = base.copy()
    slots = [*_UPPER,*range(25,55)]
    q[slots] = coarse[slots]
    return q


def _part_labels(labels):
    # Treat the separately articulated finger phalanges as part of each hand.
    labels = np.asarray(labels).copy()
    labels[(labels>=25)&(labels<40)] = 20
    labels[labels>=40] = 21
    return labels


def _grouped_pairs(mesh, faces, pairs, labels, limit):
    """Take deepest pairs round-robin over anatomical groups, including distal feet."""
    p = np.asarray(pairs,dtype=int).reshape(-1,2)
    if not len(p):
        return p,np.empty(0)
    classes = np.sort(_part_labels(labels)[p],axis=1)
    _, ids = np.unique(classes,axis=0,return_inverse=True)
    groups = [np.flatnonzero(ids==key) for key in np.unique(ids)]
    tri = mesh[faces[p]]
    axes = separating_directions(tri)
    depths = -_triangle_gap(tri[:,0],tri[:,1],axes)
    groups = [group[np.argsort(-depths[group],kind="stable")] for group in groups]
    groups.sort(key=lambda group:-depths[group[0]])
    selected = []
    for rank in range(max(map(len,groups))):
        selected.extend(group[rank] for group in groups if rank<len(group))
        if len(selected)>=limit:
            break
    selected = selected[:limit]
    totals = np.bincount(ids[selected],minlength=len(groups))
    return p[selected],np.minimum(1.,np.sqrt(6./totals[ids[selected]]))


def _positions(body, cad, mesh, report, config, *, face_labels=None):
    """Bind exact failure witnesses. All indices refer to the original arrays."""
    faces = body.faces
    cad_report = report["cad"]
    crossed = _spread(np.asarray(cad_report["surface_pairs"],dtype=int).reshape(-1,2), config.max_active_cad_pairs)
    all_self = report["self_intersection"]["new_pairs"]
    if face_labels is None:
        self_pairs = _spread(np.asarray(all_self,dtype=int).reshape(-1,2),config.max_active_self_pairs)
        self_weights = np.ones(len(self_pairs))
    else:
        self_pairs,self_weights = _grouped_pairs(mesh,faces,all_self,face_labels,config.max_active_self_pairs)
    body_inside = np.asarray(cad_report["inside_body_ids"],dtype=int)
    # Keep the deepest sampled vertices as well as representatives across the surface.
    if len(body_inside):
        depth = cad.nearest(mesh[body_inside]).distance_m
        order = np.argsort(-depth,kind="stable")
        body_inside = np.unique(np.r_[body_inside[order[:60]],_spread(body_inside,60)])
    ground = np.empty(0,dtype=int)
    if report["ground_min_mm"]<0.:
        below = np.flatnonzero(mesh[:,2]<GROUND_HEIGHT_M+.001)
        rank = np.argsort(mesh[below,2],kind="stable")
        ground = np.unique(np.r_[below[rank[:40]], _spread(below,40)])
    reverse = np.empty(0,dtype=int)
    reverse_points = np.empty((0,3))
    if cadence := cad_report["inside_cad_ids"]:
        import igl
        reverse_points = cad.vertices[_spread(np.asarray(cadence,dtype=int),30)]
        _,rev_id,_ = igl.point_mesh_squared_distance(reverse_points,mesh.astype(float),faces.astype(np.int64))
        reverse = faces[rev_id]
    else:
        reverse = reverse.reshape(0,3)
    return (faces[crossed[:,0]],cad.triangles[crossed[:,1]],faces[self_pairs],
            body_inside,ground,reverse,reverse_points,self_weights)


def _body_side_ids(body, part):
    labels = body.weights.numpy().argmax(axis=1)
    side = int(part.startswith("right"))
    if part.endswith(("_palm","_elbow")):
        return np.flatnonzero(np.isin(labels,[18+side,20+side,*range(25+15*side,40+15*side)]))
    if part.endswith("_sole"):
        return np.flatnonzero(np.isin(labels,[4+side,7+side,10+side]))
    if part == "pelvis":
        return np.flatnonzero(np.isin(labels,[0,1,2]))
    if part in {"back","upper_torso"}:
        return np.flatnonzero(np.isin(labels,[3,6,9,12]))
    return np.empty(0,dtype=int)


def _support_guards(body,cad,mesh,contacts,inside,*,directional):
    """Known bearing faces define an outward side even when the nearest face is an underside."""
    witnesses = []
    for edge in contacts:
        region = edge["surface"]
        selected = edge["role"]=="support" or (
            directional and edge["role"]=="touch" and edge["body_part"].endswith("_palm"))
        if not selected or region=="ground" or region in THIGH_SURFACES:
            continue
        members = _body_side_ids(body,edge["body_part"])
        if not len(members):
            continue
        ids = np.unique(np.r_[_spread(members,80),np.intersect1d(inside,members),edge["samples"]])
        found = cad.nearest(mesh[ids],region)
        displacement = mesh[ids]-found.closest_m
        height = (displacement*found.normal).sum(-1)
        tangent = displacement-height[:,None]*found.normal
        visible = (found.normal[:,2]>.8)
        if directional and edge["body_part"] in {"back","upper_torso"}:
            visible = abs(found.normal[:,2])<.30
        valid = visible & (np.linalg.norm(tangent,axis=-1)<.008) & (abs(height)<.11)
        if valid.any():
            witnesses.append((ids[valid],found.closest_m[valid],found.normal[valid]))
    if not witnesses:
        return np.empty(0,dtype=int),np.empty((0,3)),np.empty((0,3))
    return tuple(np.concatenate(values) for values in zip(*witnesses,strict=True))


class _Problem:
    def __init__(self,body,verifier,cad,atlas,contacts,report,mesh,q,t,origin_q,origin_t,
                 raw_directions,stage,config,arm_support,*,directional=False,arm_frame=None,
                 contact_scale=1.):
        self.cad,self.atlas,self.contacts = cad,verifier.thigh_atlas,contacts
        self.origin_q,self.origin_t = origin_q,origin_t
        self.raw_directions = raw_directions
        self.stage = stage
        self.directional = directional
        self.arm_frame = arm_frame
        self.contact_scale = contact_scale
        self.joints,self.limits,self.root_limit = _bounds(stage,config,arm_support)
        self.axes = [(i,k) for i in self.joints for k in range(3) if i not in (4,5) or k==0]
        self.row,self.col = np.asarray(self.axes).T
        self.length = len(self.axes)
        self.size = self.length+(3 if self.root_limit else 0)
        face_labels = verifier.face_labels if stage=="B" else None
        cbody,cad_faces,self_orig,inside,ground,reverse,reverse_points,self.self_weights = _positions(
            body,cad,mesh,report,config,face_labels=face_labels)
        active = np.union1d(inside,cbody) if directional else inside
        guards, self.guard_plane, self.guard_normal = _support_guards(
            body,cad,mesh,contacts,active,directional=directional)
        if directional:
            # When two corners already have a supported exterior half-space, a
            # shortest triangle SAT move towards the underside would compete.
            # The original faces remain present in the exact verifier.
            other = np.isin(cbody,guards).sum(axis=1)<2
            cbody,cad_faces = cbody[other],cad_faces[other]
        contact_orig = [np.asarray(edge["samples"],dtype=int) for edge in contacts]
        attached = {edge["surface"] for edge in contacts if edge["surface"] in THIGH_SURFACES}
        self.thigh_faces = {name: body.faces[self.atlas.face_ids(name)] for name in sorted(attached)}
        broad = np.unique(np.r_[atlas["collision"],ground])
        nearest = np.setdiff1d(broad,guards)
        # For a guarded point the intended outward side supersedes the local nearest-side proxy.
        inside = np.setdiff1d(inside,guards)
        ids = np.unique(np.concatenate([broad,guards,cbody.ravel(),self_orig.ravel(),inside,reverse.ravel(),
                                     *contact_orig,*(f.ravel() for f in self.thigh_faces.values())]))
        self.skin = SparseSkin(body,ids)
        self.contact_ids = [np.searchsorted(ids,v) for v in contact_orig]
        self.thigh_slots = {k:np.searchsorted(ids,v) for k,v in self.thigh_faces.items()}
        self.broad = np.searchsorted(ids,broad)
        self.nearest = np.searchsorted(ids,nearest)
        self.guards = np.searchsorted(ids,guards)
        self.inside = np.searchsorted(ids,inside)
        self.cad_slots = np.searchsorted(ids,cbody)
        self.self_slots = np.searchsorted(ids,self_orig)
        self.reverse_slots = np.searchsorted(ids,reverse)
        self.reverse_points = reverse_points
        self.cad_faces = cad_faces
        self.cad_axis = separating_directions(np.stack((mesh[cbody],cad_faces),axis=1)) if len(cbody) else None
        self.self_axis = separating_directions(mesh[self_orig]) if len(self_orig) else None
        self.current_q = q
        self.current_t = t

    def unpack(self,x):
        q = np.broadcast_to(self.current_q,(len(x),55,3)).astype(float,copy=True)
        t = np.broadcast_to(self.current_t,(len(x),3)).astype(float,copy=True)
        q[:,self.row,self.col] = self.origin_q[self.row,self.col]+x[:,:self.length]
        if self.root_limit:
            t[:] = self.origin_t+x[:,self.length:]
        return q,t

    def variables(self):
        rotation = (self.current_q-self.origin_q)[self.row,self.col]
        return np.r_[rotation,self.current_t-self.origin_t] if self.root_limit else rotation.astype(float)

    def clip(self,x):
        full = np.zeros((55,3))
        full[self.row,self.col] = x[:self.length]
        full[list(self.joints)] = _project_ball(full[list(self.joints)],self.limits)
        t = _project_ball(x[self.length:],self.root_limit) if self.root_limit else np.empty(0)
        return np.r_[full[self.row,self.col],t]

    def correspondence(self,v):
        entries = []
        for edge,slots in zip(self.contacts,self.contact_ids,strict=True):
            points = v[slots]
            region = edge["surface"]
            attached = None
            if region=="ground":
                nearest = points.copy()
                nearest[:,2] = GROUND_HEIGHT_M
                normals = np.broadcast_to([0.,0.,1.],points.shape)
            elif region in self.thigh_slots:
                hit = self.atlas.nearest_triangles(region,v[self.thigh_slots[region]],points)
                nearest,normals = hit.closest_m,hit.normal
                indices = np.searchsorted(self.atlas.face_ids(region),hit.face_id)
                attached = (self.thigh_slots[region][indices],hit.barycentric)
            else:
                hit = self.cad.nearest(points,region)
                nearest,normals = hit.closest_m,hit.normal
            n = len(slots)
            fraction = .25 if edge["role"]=="support" else .08
            count = min(n,max(3,int(np.ceil(n*fraction))))
            selected = np.argsort(np.linalg.norm(points-nearest,axis=1),kind="stable")[:count]
            entries.append((nearest,normals,attached,selected))
        broad = self.cad.nearest(v[self.nearest]) if len(self.nearest) else None
        inside = self.cad.nearest(v[self.inside]) if len(self.inside) else None
        return entries,broad,inside

    def residual(self,x,decoded,state):
        q,_,v,j = decoded
        n = len(x)
        entries,broad,inside = state
        out = []
        for edge,slots,(closest,normal,attached,selected) in zip(self.contacts,self.contact_ids,entries,strict=True):
            if attached is not None:
                slots_tri,bary = attached
                tri = v[:,slots_tri]
                closest = np.einsum("bnkc,nk->bnc",tri,bary)
                normal = np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0])
                normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-12)
            delta = v[:,slots]-closest
            signed = (delta*normal).sum(-1)
            tangent = delta - signed[...,None]*normal
            distance = np.linalg.norm(delta,axis=-1)
            if edge["role"]=="clearance":
                value = signed if edge["surface"]=="ground" else distance
                out.append(np.maximum(float(edge.get("min_gap_m",CONTACT_GAP_M))+.001-value,0.)*3.)
                continue
            window = THIGH_TOUCH_GAP_M if attached is not None else CONTACT_GAP_M
            gap = .45*min(window,float(edge.get("max_gap_m",window)))
            weight = (7. if edge["role"]=="support" else 5.)/np.sqrt(len(selected))
            if edge["role"]=="touch":
                weight *= self.contact_scale
            out.append((signed[:,selected]-gap)*weight)
            out.append((tangent[:,selected]*weight*.78).reshape(n,-1))
            out.append(np.minimum(signed-.001,0.)*(3./np.sqrt(len(slots))))
        broad_point = v[:,self.broad]
        if broad is not None:
            broad_gap = ((v[:,self.nearest]-broad.closest_m)*broad.normal).sum(-1)
            out.append(1.2*np.minimum(broad_gap-.0015,0.))
        out.append(4.*np.minimum(broad_point[:,:,2]-(GROUND_HEIGHT_M+.0013),0.))
        if len(self.guards):
            guard_gap = ((v[:,self.guards]-self.guard_plane)*self.guard_normal).sum(-1)
            out.append((8. if self.directional else 4.)*np.minimum(guard_gap-.0012,0.))
        if len(self.inside):
            signed = ((v[:,self.inside]-inside.closest_m)*inside.normal).sum(-1)
            out.append(6.*np.minimum(signed-.0012,0.))
        if len(self.cad_slots):
            gap = _triangle_gap(v[:,self.cad_slots],self.cad_faces,self.cad_axis)
            out.append(10.*np.minimum(gap-.00045,0.))
        if len(self.self_slots):
            first,second = v[:,self.self_slots[:,0]], v[:,self.self_slots[:,1]]
            gap = _triangle_gap(first,second,self.self_axis)
            out.append(28.*self.self_weights*np.minimum(gap-.00050,0.))
        if len(self.reverse_slots):
            tri = v[:,self.reverse_slots]
            normal = np.cross(tri[:,:,1]-tri[:,:,0],tri[:,:,2]-tri[:,:,0])
            normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-12)
            signed = ((self.reverse_points-tri[:,:,0])*normal).sum(-1)
            out.append(5.*np.minimum(signed-.0005,0.))
        # Keep coarse motion and limb direction. Avoid applying the standing bilateral
        # hands prior to poses whose support graph explicitly seats the pelvis.
        regularizer = np.full(self.length,.050)
        regularizer[np.isin(self.row,_UPPER)] = .075 if self.stage=="A" else .045
        if self.stage=="B":
            regularizer[np.isin(self.row,_MICRO)] = .17
            # The coarse limb direction and elbow pole have separate anchors.
            # Wrist and forearm twists may still move to clear the skin.
            regularizer[np.isin(self.row,(18,19,20,21))] = .023
        out.append(x[:,:self.length]*regularizer)
        if self.root_limit:
            out.append(.09*x[:,self.length:])
        if self.arm_frame is not None:
            directions,poles,outboard,_ = _arm_frame(j)
            coarse_dirs,coarse_poles,coarse_out,coarse_reliability = self.arm_frame
            out.append((.073*(directions-coarse_dirs)).reshape(n,-1))
            out.append((.044*coarse_reliability[...,None]*(poles-coarse_poles)).reshape(n,-1))
            outer = np.maximum(coarse_out+.075,np.sin(np.deg2rad(24.)))
            out.append(.16*np.maximum(outboard-outer,0.))
        elif any(i in _UPPER for i in self.joints):
            out.append((.014*(_directions(j)-self.raw_directions)).reshape(n,-1))
        out.append(.11*np.minimum(q[:,[4,5],0]+.10,0.))
        return np.concatenate(out,axis=1)

    def decode(self,x):
        q,t = self.unpack(x)
        v,j = self.skin.evaluate(q,t)
        return q,t,v,j

    def solve(self,steps):
        x = self.clip(self.variables())
        decoded = self.decode(x[None])
        state = self.correspondence(decoded[2][0])
        residual = self.residual(x[None],decoded,state)[0]
        cost = float(residual@residual)
        damping = .003
        for _ in range(steps):
            step = 1.5e-4
            probes = np.vstack((x,x+step*np.eye(self.size)))
            # All forward differences have the same nominal evaluation point.
            trial_res = self.residual(probes,self.decode(probes),state)
            jac = ((trial_res[1:]-trial_res[0])/step).T
            delta = -np.linalg.solve(jac.T@jac+damping*np.eye(self.size),jac.T@residual)
            limit = np.r_[np.full(self.length,.045), np.full(self.size-self.length,.013)]
            delta /= max(1.,float(np.max(np.abs(delta)/limit)))
            if np.linalg.norm(delta)<2e-6:
                break
            for scale in (1.,.5,.25):
                trial = self.clip(x+scale*delta)
                expanded = self.decode(trial[None])
                new_state = self.correspondence(expanded[2][0])
                error = self.residual(trial[None],expanded,new_state)[0]
                value = float(error@error)
                if value<cost-1e-11:
                    x,decoded,state,residual,cost = trial,expanded,new_state,error,value
                    damping = max(.0002,damping*.6)
                    break
            else:
                damping *= 5.
        q,t = decoded[:2]
        return q[0].astype(np.float32),t[0].astype(np.float32),cost


def _summary(report):
    return dict(status=report["status"],checks=report["checks"],
                cad_pairs=report["cad"]["surface_pair_count"], inside_body=report["cad"]["inside_body_vertices"],
                inside_cad=report["cad"]["inside_cad_vertices"],
                blocking_self=report["self_intersection"]["new_pair_count"],
                ground_min_mm=report["ground_min_mm"],
                contact_rows=[{key:row[key] for key in ("body_part","surface","status","min_distance_mm")}
                              for row in report["contacts"]])


def _dist(a,b):
    delta = Rotation.from_rotvec(a).inv()*Rotation.from_rotvec(b)
    return float(np.rad2deg(np.sqrt(np.mean(delta.magnitude()**2))))


def _rank(report,q,t,coarse_q,coarse_t):
    v = _summary(report)
    gaps = sum(max(0.,c["min_distance_mm"]-5.) for c in report["contacts"] if c["status"]!="pass")
    count = v["cad_pairs"]+v["inside_body"]+v["inside_cad"]
    physical = (v["checks"]["support"]!="pass") + sum(c["status"]!="pass" for c in report["contacts"])
    floor = max(0.,-v["ground_min_mm"])
    return (report["status"]!="pass",
            int(count>0)+int(v["blocking_self"]>0)+int(floor>1000*SURFACE_EPS_M)+physical,
            2*physical+.22*np.sqrt(count)+.45*np.sqrt(v["blocking_self"])+.1*floor+.013*gaps,
            _dist(q,coarse_q)+55.*np.linalg.norm(t-coarse_t))


def _supports_held(report):
    return (report["support"]["status"]=="pass"
            and all(row["status"]=="pass" for row in report["contacts"] if row["role"]=="support")
            and report["ground_min_mm"] >= -1000.*SURFACE_EPS_M)


def _can_seat(edges):
    return {(e["body_part"],e["surface"]) for e in edges if e["body_part"].endswith("_sole")}=={
        ("left_sole","ground"),("right_sole","ground")
    } and len(edges)==3 and any(e["body_part"]=="pelvis" and e["surface"]!="ground" for e in edges)


def _small_search(body,verifier,cad,contacts,q,t,report,anchor,config,stage):
    """Rank small changes on the actual blocking pair vertices, then verify at most four."""
    all_pairs = report["self_intersection"]["new_pairs"]
    cad_report = report["cad"]
    cad_pairs = cad_report["surface_pairs"]
    if (not (all_pairs or cad_pairs) or len(cad_pairs)>10 or not _supports_held(report)
            or cad_report["inside_body_vertices"] or cad_report["inside_cad_vertices"]
            or cad_report["status"]=="uncertain"):
        return None
    if len(all_pairs)<=36 and stage=="A":
        pairs,weights = all_pairs,np.ones(len(all_pairs))
    else:
        mesh,_ = _decode(body,q,t)
        pairs,weights = _grouped_pairs(mesh,body.faces,all_pairs,verifier.face_labels,config.max_active_self_pairs)
    triangles = body.faces[np.asarray(pairs,dtype=int).reshape(-1,2)]
    scene_triangles = np.asarray(cad_pairs,dtype=int).reshape(-1,2)
    scene_body = body.faces[scene_triangles[:,0]]
    scene_target = cad.triangles[scene_triangles[:,1]]
    ids = np.unique(np.r_[triangles.ravel(),scene_body.ravel()])
    slots = np.searchsorted(ids,triangles)
    scene_slots = np.searchsorted(ids,scene_body)
    joints,limits,_ = _bounds(stage,config,arm_support=True)
    axis = [(i,k) for i in joints for k in range(3) if i not in (4,5) or k==0]
    candidates = []
    for magnitude in (1.,2.,3.):
        for (joint,k) in axis:
            for sign in (-1.,1.):
                modified = q.copy()
                modified[joint,k] += np.deg2rad(sign*magnitude)
                modified[list(joints)] = anchor[list(joints)] + _project_ball(
                    modified[list(joints)]-anchor[list(joints)],limits)
                candidates.append(modified)
    proposals = np.stack(candidates)
    skin = SparseSkin(body,ids)
    evaluated,_ = skin.evaluate(proposals,np.broadcast_to(t,(len(proposals),3)))
    old,_ = skin.evaluate(q[None],t[None])
    a,b = evaluated[:,slots[:,0]],evaluated[:,slots[:,1]]
    actual = evaluated[:,scene_slots]
    gaps = np.concatenate((
        _triangle_gap(a,b,separating_directions(old[0,slots])) if len(slots) else np.empty((len(proposals),0)),
        _triangle_gap(actual,scene_target,separating_directions(
            np.stack((old[0,scene_slots],scene_target),axis=1))) if len(scene_slots)
        else np.empty((len(proposals),0)),
    ),axis=1)
    weights = np.r_[weights,np.ones(len(cad_pairs))]
    merit = ((gaps<=SURFACE_EPS_M)+50.*np.maximum(-gaps,0.)) @ weights
    best = None
    checked = 0
    for idx in np.argsort(merit,kind="stable")[:12]:
        if checked==4 or (best is not None and best[2]["status"]=="pass"):
            break
        pair_count = sum(_triangle_relation(first,second)[0] for first,second in zip(a[idx],b[idx],strict=True))
        scene_count = sum(_triangle_relation(first,second)[0] for first,second in
                          zip(actual[idx],scene_target,strict=True))
        if pair_count+scene_count>=len(pairs)+len(cad_pairs):
            continue
        candidate = proposals[idx]
        full = verifier.evaluate(candidate,t,cad,contacts)
        checked += 1
        cert = _summary(full)
        if (_supports_held(full) and cert["cad_pairs"]<=len(cad_pairs)
                and cert["blocking_self"]<=len(all_pairs) and not (cert["inside_body"] or cert["inside_cad"])
                and cert["cad_pairs"]+cert["blocking_self"]<len(cad_pairs)+len(all_pairs)
                and (best is None or _rank(full,candidate,t,q,t)<_rank(best[2],*best[:2],q,t))):
            best = candidate,t,full
    return best


def _unreachable_palms(body,verifier,cad,q,t,contacts):
    """Conservative geometric reach check. An exhausted solver is not evidence of impossibility."""
    mesh,joints = _decode(body,q,t)
    rest = body.rest_joints.numpy()
    template = body.template.numpy()
    issues = []
    for edge in contacts:
        part,region = edge["body_part"],edge["surface"]
        if edge["role"]!="touch" or part not in {"left_palm","right_palm"}:
            continue
        side = int(part=="right_palm")
        elbow,wrist = 18+side,20+side
        shoulder = joints[16+side][None]
        limb = (np.linalg.norm(rest[elbow]-rest[16+side])+np.linalg.norm(rest[wrist]-rest[elbow]))
        pad = np.linalg.norm(template[edge["samples"]]-rest[wrist],axis=1).max()
        shoulder_displacement = 2.*np.linalg.norm(rest[16+side]-rest[13+side])
        # Include possible collar motion, posedirs and the frozen contact window.
        bound = float(shoulder_displacement+limb+pad+.03)
        if region in THIGH_SURFACES:
            hit = verifier.thigh_atlas.nearest(mesh,region,shoulder)
        elif region=="ground":
            distance = float(abs(shoulder[0,2]-GROUND_HEIGHT_M))
            if distance>bound:
                issues.append(dict(body_part=part,surface=region,distance_m=distance,reach_m=bound))
            continue
        else:
            hit = cad.nearest(shoulder,region)
        distance = float(hit.distance_m[0])
        if distance>bound:
            issues.append(dict(body_part=part,surface=region,distance_m=distance,reach_m=bound))
    return issues


def _upper_rank(report):
    """Order rejected outputs on the supported coarse-arm trajectory."""
    cad = report["cad"]
    gaps = [edge["min_distance_mm"] for edge in report["contacts"]
            if edge["role"]!="support" and edge["status"]!="pass"]
    crossings = report["self_intersection"]["new_pair_count"]
    return (report["status"]!="pass", not _supports_held(report), cad["status"]!="pass",
            .22*sum(gaps)+2.*np.sqrt(crossings)+9.*len(gaps))


def _coarse_projection(verifier,cad,contacts,base_q,t,coarse_q):
    """Backtrack along coarse-to-foundation arm arcs without recomputing the arm IK."""
    slots = [*_UPPER,*range(25,55)]
    base = Rotation.from_rotvec(base_q[slots])
    delta = (base.inv()*Rotation.from_rotvec(coarse_q[slots])).as_rotvec()
    options = []
    for portion in (.75,.55,.35):
        q = base_q.copy()
        q[slots] = (base*Rotation.from_rotvec(portion*delta)).as_rotvec()
        report = verifier.evaluate(q,t,cad,contacts)
        if _supports_held(report):
            options.append((q,t,report,portion))
    return min(options,key=lambda choice:_upper_rank(choice[2]),default=None)


def refine(body,verifier,cad,q,t,contacts,*,config=RefinementConfig()):
    """Refine known contacts and certify the candidate independently with the caller's verifier."""
    q,t = np.asarray(q,dtype=np.float32),np.asarray(t,dtype=np.float32)
    if q.shape!=(55,3) or t.shape!=(3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ValueError("Expected finite native q[55,3] and t[3].")
    if verifier.body is not body or not contacts:
        raise ValueError("The exact body verifier and a resolved contact graph are required.")
    started = perf_counter()
    atlas = sample_atlas(body)
    graph = [{**edge,"samples":edge["samples"] if "samples" in edge else atlas[edge["body_part"]].tolist()}
             for edge in contacts]
    available = set(cad.regions) | {"ground"}
    if verifier.thigh_atlas is not None:
        available.update(THIGH_SURFACES)
    missing = sorted({edge["surface"] for edge in graph} - available)
    if missing:
        raise ValueError(f"Unbound explicit original CAD or attached surface: {missing}")
    if any(edge["role"] not in {"support","touch","clearance"} for edge in graph):
        raise ValueError("Unknown role in the resolved contact graph.")
    bearing = _split_contacts(graph)
    raw = verifier.evaluate(q,t,cad,graph)
    trace = []
    base = None
    base_route = "direct"
    upper_init = None

    def save(oq,ot,receipt,reason):
        return dict(status=receipt["status"],q=oq,t=ot,report=receipt,raw_report=raw,trace=trace,
                    stage_a_passed=base is not None,reason=reason,wall_s=perf_counter()-started,
                    upper_init=upper_init,
                    foundation=None if base is None else dict(q=base[0],t=base[1],route=base_route),
                    cad_binding=dict(original_array_sha256=cad.sha256,indexed_closed=cad.closed,
                                     scope="explicit_finite_regions_on_original_mesh"))

    if raw["status"]=="pass":
        return save(q,t,raw,"verified_input_preserved")
    if not cad.closed or not bearing:
        return save(q,t,raw,"missing_verified_cad_or_bearing_graph")
    coarse_joints = _decode(body,q,t)[1]
    coarse_directions = _directions(coarse_joints)
    current = q,t,(raw if len(graph)==len(bearing) else verifier.evaluate(q,t,cad,bearing))
    best = current
    arms_needed = any(edge["body_part"].endswith(("_palm","_elbow")) for edge in bearing)
    for outer in range(config.stage_a_rounds):
        if current[2]["status"]=="pass":
            base = current
            break
        cq,ct,check = current
        mesh,_ = _decode(body,cq,ct)
        # Reserve clearance DOFs for an upper-body witness or a load-bearing palm.
        arm_witness = (outer>=1 and
                       (check["self_intersection"]["new_pair_count"] or check["cad"]["surface_pair_count"]))
        local = _Problem(body,verifier,cad,atlas,bearing,check,mesh,cq,ct,q,t,
                         coarse_directions,"A",config,arms_needed or bool(arm_witness))
        nq,nt,cost = local.solve(config.inner_steps)
        check = verifier.evaluate(nq,nt,cad,bearing)
        trace.append(dict(stage="A",round=outer,cost=cost,certificate=_summary(check)))
        current = nq,nt,check
        if outer in (1,config.stage_a_rounds-1):
            micro = _small_search(body,verifier,cad,bearing,*current,q,config,"A")
            if micro is not None:
                current = micro
                trace.append(dict(stage="A",route="active_pair_micro_search",certificate=_summary(micro[2])))
        if _rank(current[2],*current[:2],q,t)<_rank(best[2],*best[:2],q,t):
            best = current
    if current[2]["status"]=="pass":
        base = current
    if base is None and config.directional_retry_rounds:
        current = best
        for outer in range(config.directional_retry_rounds):
            cq,ct,check = current
            mesh,_ = _decode(body,cq,ct)
            local = _Problem(body,verifier,cad,atlas,bearing,check,mesh,cq,ct,q,t,
                             coarse_directions,"A",config,True,directional=True)
            nq,nt,cost = local.solve(config.inner_steps)
            check = verifier.evaluate(nq,nt,cad,bearing)
            current = nq,nt,check
            trace.append(dict(stage="A",route="directed_surface_retry",round=outer,
                              cost=cost,certificate=_summary(check)))
            if _rank(check,nq,nt,q,t)<_rank(best[2],*best[:2],q,t):
                best = current
            if check["status"]=="pass":
                base = current
                break
        if base is None:
            micro = _small_search(body,verifier,cad,bearing,*best,q,config,"A")
            if micro is not None:
                best = micro
                trace.append(dict(stage="A",route="directed_pair_micro_search",certificate=_summary(micro[2])))
                if micro[2]["status"]=="pass":
                    base = micro
    if base is None and len(graph)==len(bearing):
        def make_problem(cq,ct,report,*,directional):
            mesh,_ = _decode(body,cq,ct)
            return _Problem(body,verifier,cad,atlas,bearing,report,mesh,cq,ct,q,t,
                            coarse_directions,"A",config,True,directional=directional)

        improved,extra = retry_foundation(verifier,cad,bearing,q,t,best,make_problem=make_problem)
        trace.extend(extra)
        if improved is not None:
            if improved[2]["status"]=="pass":
                base = improved
            elif _rank(improved[2],*improved[:2],q,t)<_rank(best[2],*best[:2],q,t):
                best = improved
    if base is None and _can_seat(bearing) and config.seat_fallback_starts:
        alternative = find_foundations(body,verifier,cad,bearing,max_starts=config.seat_fallback_starts)
        trace.append(dict(stage="A",route="contact_seeded_fallback",attempts=alternative["starts_used"],
                          qualified=len(alternative["solutions"])))
        if alternative["solutions"]:
            selected = min(alternative["solutions"],key=lambda item:_dist(item.q,q)+55.*np.linalg.norm(item.t-t))
            base = selected.q,selected.t,selected.report
            base_route = "contact_seeded_fallback"
    if base is None:
        nq,nt,_ = best
        receipt = verifier.evaluate(nq,nt,cad,graph) if len(graph)!=len(bearing) else best[2]
        return save(nq,nt,receipt,"bearing_stage_unresolved")
    aq,at,_ = base
    if len(graph)==len(bearing):
        return save(aq,at,base[2],"bearing_and_full_intent_certified")
    full = verifier.evaluate(aq,at,cad,graph)
    if full["status"]=="pass":
        return save(aq,at,full,"bearing_and_full_intent_certified")
    safe_base = aq,at,full
    upper_anchor = _coarse_upper_seed(aq,q)
    upper_init = "coarse"
    unreachable = _unreachable_palms(body,verifier,cad,upper_anchor,at,graph)
    if unreachable:
        external = [edge for edge in graph if edge["surface"] not in THIGH_SURFACES]
        upper_anchor = dress_hands(body,cad,external,_VIEW,upper_anchor,at,variant=0)
        if len(external)!=len(graph):
            upper_anchor = seed_thigh_hands(body,verifier.thigh_atlas,upper_anchor,at,graph,observations=_VIEW)
        upper_init = "analytic_fallback"
    upper_frame = _arm_frame(coarse_joints[None])
    initial = verifier.evaluate(upper_anchor,at,cad,graph)
    trace.append(dict(stage="B",route="upper_seed",upper_init=upper_init,
                      unreachable=unreachable,certificate=_summary(initial)))
    current = upper_anchor,at,initial
    best = current if _supports_held(initial) else None
    if initial["status"]=="pass":
        return save(*current,"upper_seed_certified")
    for outer in range(config.stage_b_rounds):
        cq,ct,check = current
        if outer==3 and upper_init=="coarse" and check["self_intersection"]["new_pair_count"]:
            projection = _coarse_projection(verifier,cad,graph,aq,at,upper_anchor)
            if projection is not None and _upper_rank(projection[2])<_upper_rank(check):
                cq,ct,check,portion = projection
                upper_anchor = cq
                trace.append(dict(stage="B",route="coarse_geodesic_backtrack",coarse_fraction=portion,
                                  certificate=_summary(check)))
                if check["status"]=="pass":
                    return save(cq,ct,check,"coarse_projection_certified")
        mesh,_ = _decode(body,cq,ct)
        charge = .55 if outer<2 and check["self_intersection"]["new_pair_count"] else 1.
        local = _Problem(body,verifier,cad,atlas,graph,check,mesh,cq,ct,upper_anchor,at,
                         coarse_directions,"B",config,False,directional=True,
                         arm_frame=upper_frame,contact_scale=charge)
        nq,nt,cost = local.solve(config.inner_steps)
        check = verifier.evaluate(nq,nt,cad,graph)
        held = _supports_held(check)
        trace.append(dict(stage="B",round=outer,cost=cost,retained_bearing=held,
                          contact_weight_scale=charge,active_self_pairs=len(local.self_slots),
                          certificate=_summary(check)))
        current = nq,nt,check
        if outer in (2,5,8,config.stage_b_rounds-1):
            micro = _small_search(body,verifier,cad,graph,*current,upper_anchor,config,"B")
            if micro is not None:
                current = micro
                trace.append(dict(stage="B",route="active_pair_micro_search",certificate=_summary(micro[2])))
        if _supports_held(current[2]) and (best is None or _upper_rank(current[2])<_upper_rank(best[2])):
            best = current
        if current[2]["status"]=="pass":
            return save(*current,"full_intent_certified")
    return save(*(best if best is not None else safe_base),"upper_intent_unresolved")
