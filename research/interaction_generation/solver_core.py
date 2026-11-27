"""Sparse pose mechanics and residuals for furniture-conditioned search."""
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation


PALM_SITES = {
    "left_palm": (4869, 4734, 4868, 4629, 4689, 4661, 4620, 4664, 4666, 5394, 5391, 4692),
    "right_palm": (7605, 7470, 7604, 7588, 7425, 7397, 7356, 7400, 7402, 8128, 8125, 7403),
}
# Lower posterior pelvis landmarks on licensed SMPL-X topology.
PELVIS_SITES = (4093, 4094, 6837, 6838)
PATCH_LINKS = {
    "torso": (0, 12), "left_thigh": (1, 4), "right_thigh": (2, 5),
    "left_shin": (4, 7), "right_shin": (5, 8),
    "left_upper_arm": (16, 18), "right_upper_arm": (17, 19),
    "left_forearm": (18, 20), "right_forearm": (19, 21),
    "left_foot": (7, 10), "right_foot": (8, 11),
    "shoulders": (16, 17), "hips": (1, 2),
}
# Selected disjoint limbs. Adjacent hinges and physiological close contacts are omitted.
CAPSULES = (
    (9,12,.095), (0,9,.090), (16,18,.040), (17,19,.040),
    (18,20,.035), (19,21,.035), (1,4,.075), (2,5,.075), (4,7,.055), (5,8,.055),
)
PAIR_IDS = np.array([(0,2),(0,3),(1,2),(1,3),(0,4),(0,5),(1,4),(1,5),(2,3),(2,5),(3,4),(4,5),
                     (2,7),(3,6),(4,6),(4,7),(5,6),(5,7),(6,7),(6,9),(7,8),(8,9)])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def segment_distance(a, b, c, d):
    """Shortest segment–segment distance for batched, possibly parallel segments."""
    u, v, w = b-a, d-c, a-c
    uu, vv, uv = ((u*u).sum(axis=-1), (v*v).sum(axis=-1), (u*v).sum(axis=-1))
    uw, vw = (u*w).sum(axis=-1), (v*w).sum(axis=-1)
    uu, vv = np.maximum(uu, 1e-16), np.maximum(vv, 1e-16)
    den = uu*vv-uv*uv
    s = np.clip(np.divide(uv*vw-vv*uw, den, out=np.zeros_like(den), where=den>1e-14), 0, 1)
    t = np.clip((uv*s+vw)/vv, 0, 1)
    s = np.clip((uv*t-uw)/uu, 0, 1)
    t = np.clip((uv*s+vw)/vv, 0, 1)
    return np.linalg.norm(w+s[...,None]*u-t[...,None]*v,axis=-1)


def separating_directions(triangles):
    """Shortest nondegenerate separating axes for sparse triangle witness pairs."""
    first, second = triangles[:,0],triangles[:,1]
    ea,eb = np.roll(first,-1,axis=1)-first,np.roll(second,-1,axis=1)-second
    axes = np.concatenate((np.cross(ea[:,0],ea[:,1])[:,None],
                           np.cross(eb[:,0],eb[:,1])[:,None],
                           np.cross(ea[:,:,None],eb[:,None,:]).reshape(-1,9,3)),axis=1)
    lengths = np.linalg.norm(axes,axis=-1)
    axes = unit(axes)
    a = np.einsum("ntc,nkc->nkt",first,axes)
    b = np.einsum("ntc,nkc->nkt",second,axes)
    a_before_b,b_before_a = b.min(axis=-1)-a.max(axis=-1),a.min(axis=-1)-b.max(axis=-1)
    separation = np.maximum(a_before_b,b_before_a)
    separation[lengths<1e-9] = -np.inf
    axis_id = np.argmax(separation,axis=1)
    rows = np.arange(len(axes))
    sign = np.where(a_before_b[rows,axis_id]>=b_before_a[rows,axis_id],1.,-1.)
    return sign[:,None]*axes[rows,axis_id]


def _spread(ids, count):
    return ids[np.linspace(0, len(ids)-1, min(count,len(ids))).astype(int)]


def sample_atlas(body):
    """Derive shape-aware anatomical point sets without a fitted pose or CAD target."""
    v = body.template.numpy().astype(float) @ body.model_to_chair.numpy().T
    w = body.weights.numpy()
    sites = {"pelvis":np.array(PELVIS_SITES)}
    extremal = []
    for side, label in enumerate(("left","right")):
        ids = np.flatnonzero(w[:,[7+side,10+side]].sum(axis=1) > .5)
        # Preserve the sole rather than sampling dorsal skin from rolled feet.
        sites[f"{label}_sole"] = ids[v[ids,2] <= v[ids,2].min()+.016]
        extremal.append(_spread(sites[f"{label}_sole"],42))
        wrist = 20+side
        hand = w[:,25+15*side:40+15*side].sum(axis=1)
        points = np.array(PALM_SITES[f"{label}_palm"])
        center = v[points].mean(axis=0)
        rest_wrist = body.rest_joints.numpy()[wrist] @ body.model_to_chair.numpy().T
        normal = np.linalg.svd(v[points] - center, full_matrices=False)[2][-1]
        normal *= np.sign(normal @ (center-rest_wrist))
        ids = np.flatnonzero((w[:,wrist]>hand)&(w[:,wrist]+hand>.5))
        signed = (v[ids]-rest_wrist)@normal
        accepted = ids[(signed>=.003)&(np.linalg.norm(v[ids]-center,axis=1)<.08)]
        sites[f"{label}_palm"] = np.unique(np.r_[points,accepted])
        fingers = np.flatnonzero(hand>.5)
        deep = (v[fingers]-rest_wrist)@normal
        extremal.append(fingers[np.argsort(deep)[-32:]])
    for i,name in ((4,"left_knee"),(5,"right_knee"),(18,"left_elbow"),(19,"right_elbow")):
        ids = np.flatnonzero(w[:,i]>.35)
        landmark = body.rest_joints.numpy()[i] @ body.model_to_chair.numpy().T
        sites[name] = ids[np.argsort(np.linalg.norm(v[ids]-landmark,axis=1))[:16]]
    torso = np.flatnonzero(w[:,[6,9,12,13,14]].sum(axis=1)>.6)
    back_layers = np.array_split(torso[np.argsort(v[torso,2])],5)
    sites["back"] = np.concatenate([layer[np.argsort(v[layer,1])[:4]] for layer in back_layers])
    extremal.append(torso[np.argsort(v[torso,1])[:54]])
    # Reproducible sparse clearance samples per articulated body region.
    labels = w.argmax(axis=1)
    sites["collision"] = np.unique(np.concatenate(
        [_spread(np.flatnonzero(labels==i), 16 if i<22 else 3) for i in range(w.shape[1])]+extremal))
    return sites


class SparseSkin:
    """Batched evaluation of only selected vertices using the exact SMPL-X equations."""

    def __init__(self,body,ids):
        self.parents = body.parents
        self.rest = body.rest_joints.numpy().astype(float)
        self.offsets = body.joint_offsets.numpy().astype(float)
        self.axes = body.model_to_chair.numpy().astype(float)
        self.template = body.template.numpy()[ids].astype(float)
        self.basis = np.ascontiguousarray(body.pose_basis.numpy().reshape(-1,3,486)[ids].reshape(-1,486),
                                           dtype=float)
        self.weights = np.ascontiguousarray(body.weights.numpy()[ids], dtype=float)

    def evaluate(self,q,t):
        q,t = np.asarray(q,dtype=float),np.asarray(t,dtype=float)
        b = len(q)
        local = Rotation.from_rotvec(q.reshape(-1,3)).as_matrix().reshape(b,55,3,3)
        global_m = local.copy()
        joints = np.empty((b,55,3))
        joints[:,0] = self.rest[0]
        for i,p in enumerate(self.parents,1):
            global_m[:,i] = global_m[:,p] @ local[:,i]
            joints[:,i] = joints[:,p]+global_m[:,p]@self.offsets[i-1]
        feature = (local[:,1:]-np.eye(3)).reshape(b,-1)
        corrected = self.template+(feature@self.basis.T).reshape(b,-1,3)
        return self._finish(corrected,global_m,joints,t)

    def _finish(self,corrected,global_m,joints,t):
        b = len(t)
        corrected = corrected.reshape(b,len(self.template),3)
        delta = joints-(global_m@self.rest[...,None]).squeeze(-1)
        blended = (self.weights @ global_m.reshape(b,55,9)).reshape(b,-1,3,3)
        result = (blended@corrected[...,None]).squeeze(-1)+self.weights@delta
        return (result+t[:,None,:])@self.axes.T, (joints+t[:,None,:])@self.axes.T


def natural_residual(q,joints,active):
    """Quiet shoulders and relaxed free arms, expressed in the posed body frame."""
    z = unit(joints[:,12]-joints[:,0])
    x = unit(joints[:,17]-joints[:,16])
    y = unit(np.cross(z,x))
    values = []
    for side,name in enumerate(("left_palm","right_palm")):
        sign = (-1,1)[side]
        u = unit(joints[:,18+side]-joints[:,16+side])
        f = unit(joints[:,20+side]-joints[:,18+side])
        spread = np.sum(u*x,axis=-1)*sign
        elevation = np.sum(u*z,axis=-1)
        back = np.sum(u*y,axis=-1)
        if name not in active:
            preferred_upper = unit(-z+.82*sign*x+.13*y)
            preferred_lower = unit(-z+.36*sign*x+.63*y)
            values.extend(((u-preferred_upper)*.05,(f-preferred_lower)*.035))
            values.append(np.maximum(.45-spread,0)[:,None]*.13)
        else:
            bend = np.rad2deg(np.arccos(np.clip(np.sum(u*f,axis=1),-1.,1.)))
            values.extend((np.maximum(spread-.70,0)[:,None]*.050,
                           np.maximum(elevation-.15,0)[:,None]*.05,
                           np.maximum(-back-.40,0)[:,None]*.04,
                           np.maximum(bend-113,0)[:,None]*.0030))
        values.append(q[:,13+side]*.028)
    return np.concatenate(values,axis=1)


class LocalModel:
    """Own sparse points and BVH correspondences for the trust-region inner loop."""

    def __init__(self,body,cad,atlas,contacts,observations,view_axes,q,t,ledger,refine_incumbent=False,
                 translation_only=False,polish=False,triangle_pairs=None):
        self.cad,self.q,self.t,self.ledger = cad,q.copy(),t.copy(),ledger
        self.contact = contacts
        self.active = {c["body_part"] for c in contacts if c["role"] in {"touch","support"}}
        self.raised_soles = sum(c["body_part"].endswith("_sole") and c["surface"]!="ground"
                               and c["role"]=="support" for c in contacts)==2
        self.observations,self.axes = observations,view_axes
        self.incumbent = refine_incumbent
        self.polish = polish
        sparse = [_spread(np.asarray(c["samples"]), 32) for c in contacts]
        collision_ids = np.asarray(atlas["collision"])
        pairs = np.asarray(triangle_pairs or [],dtype=int).reshape(-1,2)
        involved = body.faces[pairs]
        ids = np.unique(np.concatenate([collision_ids,*sparse,involved.ravel()]))
        self.layout = [np.searchsorted(ids,part) for part in sparse]
        self.collision = np.searchsorted(ids,collision_ids)
        self.triangles = np.searchsorted(ids,involved)
        self.skin = SparseSkin(body,ids)
        self.rotation_ids = np.array(
            [(i,j) for i in (0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,20,21)
             for j in ((0,) if i in (4,5) else (0,1,2))]+([(22,0),(22,1)] if polish else []),dtype=int)
        if translation_only:
            self.rotation_ids = self.rotation_ids[:0]
        self.lower_count = len(self.rotation_ids)
        self.free_rotations = np.isin(self.rotation_ids[:,0],
            [joint for side,name in enumerate(("left_palm","right_palm")) if name not in self.active
             for joint in (16+side,18+side,20+side)])
        self.dim = self.lower_count+3
        self.cap = np.array(CAPSULES)
        self.last_proxy = None
        self.best_gap = None

    def unpack(self,x):
        q = np.broadcast_to(self.q,(len(x),55,3)).copy()
        i,j = self.rotation_ids.T
        q[:,i,j] += x[:,:self.lower_count]
        return q, self.t+x[:,self.lower_count:]

    def decode(self,x):
        start = perf_counter()
        q,t = self.unpack(x)
        v,j = self.skin.evaluate(q,t)
        self.ledger["sparse_skin_s"] += perf_counter()-start
        self.ledger["sparse_batches"] += 1
        self.ledger["sparse_evaluations"] += len(x)
        return q,t,v,j

    def correspondence(self,vertices):
        started = perf_counter()
        entries = []
        for edge,ids in zip(self.contact,self.layout,strict=True):
            p = vertices[ids]
            if edge["surface"] == "ground":
                closest = p.copy()
                closest[:,2] = 0
                normal = np.broadcast_to([0.,0.,1.],p.shape)
            else:
                query = self.cad.nearest(p,edge["surface"])
                closest,normal = query.closest_m,query.normal
                self.ledger["bvh_points"] += len(p)
            entries.append((closest,normal))
        points = vertices[self.collision]
        scene = self.cad.nearest(points)
        self.ledger["bvh_points"] += len(points)
        self.ledger["bvh_s"] += perf_counter()-started
        directions = separating_directions(vertices[self.triangles]) if len(self.triangles) else None
        return entries,scene.closest_m,scene.normal,directions

    def residual(self,x,state,decoded=None):
        q,t,v,j = self.decode(x) if decoded is None else decoded
        entries,closest,normal,directions = state
        n = len(x)
        values = []
        measures = []
        for edge,ids,(targets,norm) in zip(self.contact,self.layout,entries,strict=True):
            p = v[:,ids]
            diff = p-targets
            gap = (diff*norm).sum(axis=-1)
            tangent = diff-gap[...,None]*norm
            distances = np.linalg.norm(diff,axis=-1)
            if edge["role"] == "clearance":
                distance = gap if edge["surface"] == "ground" else distances
                values.append((np.maximum(.014-distance,0)*2.).reshape(n,-1))
                continue
            attr = np.argsort(np.linalg.norm(diff[0],axis=1))[:max(3,int(np.ceil(len(ids)*.36)))]
            normal_error = gap[:,attr]-.0042
            values.extend((normal_error*2.0,tangent[:,attr,:].reshape(n,-1)*.65))
            values.append(np.minimum(gap-.0017,0)*3.2)
            measures.append(np.mean(np.abs(normal_error),axis=1))
        samples = v[:,self.collision]
        signed = ((samples-closest)*normal).sum(axis=-1)
        values.append(np.minimum(signed-.002,0)*2.35)
        values.append(np.minimum(samples[:,:,2]-.0015,0)*3.5)
        start = perf_counter()
        caps = self.cap[:,:2].astype(int)
        a,b = j[:,caps[:,0]].copy(),j[:,caps[:,1]]
        a[:,2:4] = a[:,2:4]*.62+b[:,2:4]*.38
        i,k = PAIR_IDS.T
        depth = self.cap[i,2]+self.cap[k,2]-segment_distance(a[:,i],b[:,i],a[:,k],b[:,k])
        values.append(np.maximum(depth-.010,0)*1.1)
        if directions is not None:
            patch = np.einsum("bnstc,nc->bnst",v[:,self.triangles],directions)
            gap = patch[:,:,1].min(axis=-1)-patch[:,:,0].max(axis=-1)
            values.append(np.maximum(.00060-gap,0)*38.)
        self.ledger["self_proxy_s"] += perf_counter()-start
        self.ledger["self_proxy_evaluations"] += n
        values.append(natural_residual(q,j,self.active))
        lateral = unit(j[:,2]-j[:,1])
        knee_separation = np.sum((j[:,5]-j[:,4])*lateral,axis=-1)
        values.append(np.maximum(.183-knee_separation,0)[:,None]*1.6)
        values.append(np.maximum(np.abs(q[:,[1,2],1])-.26,0)*.085)
        if self.raised_soles and "pelvis" not in self.active:
            values.append(np.maximum(q[:,[4,5],0]-1.32,0)*.145)
            values.append(np.maximum(.80-q[:,[4,5],0],0)*.040)
        for obs in self.observations:
            if obs["segment"] in PATCH_LINKS:
                a,b = PATCH_LINKS[obs["segment"]]
                project = unit((j[:,b]-j[:,a]) @ self.axes.T)
                confidence = obs.get("confidence",.75)
                values.append((project-obs["direction_xy"])*.078*confidence)
        if "left_palm" in self.active and "right_palm" in self.active:
            direction = unit(j[:,12]-j[:,0])
            lean_floor = .29 if any(o["segment"]=="torso" for o in self.observations) else .13
            values.append(np.minimum(direction[:,1:2]-lean_floor,0)*.14)
        regularizer = np.full(self.lower_count,.036 if self.incumbent else .014)
        regularizer[np.all(self.rotation_ids==[0,1],axis=1)] = .065
        if not self.incumbent:
            regularizer[self.free_rotations] = .105
        if self.polish:
            regularizer *= 2.
        values.append(x[:,:self.lower_count]*regularizer)
        values.append(x[:,self.lower_count:]*(.15 if self.incumbent else .025))
        for knee in (4,5):
            values.append(np.minimum(q[:,knee,0:1]-.01,0)*.09)
        return np.concatenate(values,axis=1)
