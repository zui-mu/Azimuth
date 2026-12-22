"""Frozen v2 mesh-geometry functions, with numerical operations preserved.

Provenance at the research package extraction. These files are not loaded at runtime.
- code/blender/audit_pose_surfaces.py
  SHA-256 b9abe4b340e724083675b5b79c46ebd8e3e982d00e5f9a327cac6904fd7bfc44
- outputs/training/armrest_interaction_study/furniture_visual_anchor_study/evidence/measure_thigh_contact.py
  SHA-256 c6ac59f8b1db05e5498c612ac0905297af5ce955f84ec325d1a224cefa52a999
- outputs/training/armrest_interaction_study/support_surface_study/evaluation/hand_geometry.py
  SHA-256 0469c820595f67dae45abebfcfc63d6f715f95bb0e13a30293cb8ed5223086da
"""

import numpy as np

def triangle_pairs_intersect(first, second, tolerance=1e-8):
    """Separating-axis test including coplanar triangle edge normals."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 3 or first.shape[1:] != (3, 3):
        raise ValueError("Expected matching N x 3 x 3 triangle arrays")
    if not len(first):
        return np.empty(0, dtype=bool)
    edges_a = np.roll(first, -1, axis=1) - first
    edges_b = np.roll(second, -1, axis=1) - second
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    axes = np.concatenate((normal_a[:, None], normal_b[:, None],
                           np.cross(edges_a[:, :, None], edges_b[:, None]).reshape(-1, 9, 3),
                           np.cross(edges_a, normal_a[:, None]),
                           np.cross(edges_b, normal_b[:, None])), axis=1)
    lengths = np.linalg.norm(axes, axis=-1, keepdims=True)
    axes = axes / np.maximum(lengths, 1e-15)
    projected_a = np.einsum("nvc,nac->nva", first, axes)
    projected_b = np.einsum("nvc,nac->nva", second, axes)
    overlap = ((projected_a.min(axis=1) <= projected_b.max(axis=1) + tolerance)
               & (projected_b.min(axis=1) <= projected_a.max(axis=1) + tolerance))
    return overlap.all(axis=1)


REGIONS = {
    "torso": [0, 3, 6, 9, 12, 13, 14],
    "left_upper_arm": [16], "left_forearm": [18], "left_hand": [20, *range(25, 40)],
    "right_upper_arm": [17], "right_forearm": [19], "right_hand": [21, *range(40, 55)],
    "left_thigh": [1], "left_calf": [4], "left_foot": [7, 10],
    "right_thigh": [2], "right_calf": [5], "right_foot": [8, 11],
    "head": [15, 22, 23, 24],
}


def checked_region_pairs():
    pairs = set()
    for side, other in (("left", "right"), ("right", "left")):
        for part in ("forearm", "hand"):
            a = f"{side}_{part}"
            targets = ["torso", "left_thigh", "right_thigh", "left_calf", "right_calf"]
            targets += [f"{other}_{other_part}" for other_part in ("upper_arm", "forearm", "hand")]
            for b in targets:
                pairs.add(tuple(sorted((a, b))))
        for a in ("thigh", "calf", "foot"):
            for b in ("thigh", "calf", "foot"):
                pairs.add(tuple(sorted((f"{side}_{a}", f"{other}_{b}"))))
    return pairs


def nearest(point, triangles):
    """Min point-to-closed-triangle distance, checking interiors and all edges."""
    a,b,c=np.moveaxis(triangles,1,0)
    u,v,w=b-a,c-a,point-a
    uv=(u*v).sum(1)
    uu=(u*u).sum(1)
    vv=(v*v).sum(1)
    wu=(w*u).sum(1)
    wv=(w*v).sum(1)
    den=uu*vv-uv*uv
    ok=den>1e-20
    s=np.divide(vv*wu-uv*wv,den,out=np.zeros_like(den),where=ok)
    t=np.divide(uu*wv-uv*wu,den,out=np.zeros_like(den),where=ok)
    inside=ok & (s>=0) & (t>=0) & (s+t<=1)
    interior=np.linalg.norm(w[inside]-s[inside,None]*u[inside]-t[inside,None]*v[inside],axis=1)
    distances=list(interior)
    for start,end in ((a,b),(b,c),(c,a)):
        line=end-start
        ll=(line*line).sum(1)
        fraction=np.clip(np.divide(((point-start)*line).sum(1),ll,out=np.zeros_like(ll),where=ll>0),0,1)
        distances.append(np.linalg.norm(point-start-fraction[:,None]*line,axis=1).min())
    return float(min(distances))


def column_hits(xy,triangles):
    a,b,c=np.moveaxis(triangles.astype(float),1,0)
    u,v,w=b-a,c-a,xy-a[:,:2]
    cross=lambda x,y: x[:,0]*y[:,1]-x[:,1]*y[:,0]
    den=cross(u,v)
    valid=abs(den)>1e-10
    p=np.divide(cross(w,v),den,out=np.zeros_like(den),where=valid)
    q=np.divide(cross(u,w),den,out=np.zeros_like(den),where=valid)
    hit=valid & (p>=0) & (q>=0) & (p+q<=1)
    heights=np.sort((a[:,2]+p*u[:,2]+q*v[:,2])[hit])
    return heights[np.r_[True,np.diff(heights)>1e-6]] if len(heights) else heights


class HandGeometry:
    def __init__(self, face, weights, regions):
        self.face=face
        self.regions=regions
        self.thigh={}
        self.hand={}
        for idx,side in enumerate(("left","right")):
            legweight=weights[:,[1+idx,4+idx]].sum(1)
            self.thigh[side]=face[(legweight[face]>.35).all(1)]
            columns=[20+idx,*range(25+15*idx,40+15*idx)]
            self.hand[side]=np.flatnonzero(weights[:,columns].sum(1)>.5)

    @staticmethod
    def scan_hand(hand,tri):
        a,b,c=tri.transpose(1,0,2)
        u,v=b-a,c-a
        denom=u[:,0]*v[:,1]-u[:,1]*v[:,0]
        face_ok=np.abs(denom)>1e-10
        inv=np.divide(1.,denom,out=np.zeros_like(denom),where=face_ok)
        inside=unknown=0
        max_depth=0.
        # Traverse all associated hand vertices. Only evaluate inside a triangle's projected column.
        coarse_lo=tri.min((0,1)); coarse_hi=tri.max((0,1))
        candidates=hand[np.all((hand[:,:2]>=coarse_lo[:2]) & (hand[:,:2]<=coarse_hi[:2]),axis=1)]
        for start in range(0,len(candidates),64):
            h=candidates[start:start+64]
            wx=h[:,0,None]-a[:,0]; wy=h[:,1,None]-a[:,1]
            p=(wx*v[:,1]-wy*v[:,0])*inv
            q=(u[:,0]*wy-u[:,1]*wx)*inv
            i,j=np.nonzero((p>=0)&(q>=0)&(p+q<=1)&face_ok)
            z=a[j,2]+p[i,j]*u[j,2]+q[i,j]*v[j,2]
            for k in np.unique(i):
                hts=np.sort(z[i==k])
                hts=hts[np.r_[True,np.diff(hts)>1e-6]]
                if len(hts)%2:
                    unknown+=1
                    continue
                level=h[k,2]
                n=np.searchsorted(hts,level)
                if n%2:
                    inside+=1
                    max_depth=max(max_depth,min(level-hts[n-1],hts[n]-level))
        return {"inside_vertices":inside,"unknown_columns":unknown,"max_vertical_inside_mm":float(1000*max_depth),
                "hand_vertex_count":len(hand)}

    def score(self,vertices,asset,rail):
        scores={}
        for side in ("left","right"):
            tri=vertices[self.thigh[side]].astype(float)
            surf=asset["armrests"][side]
            lo=np.array([surf["x"][0],surf["y"][0]])
            hi=np.array([surf["x"][1],surf["y"][1]])
            pts={}
            for region,ids in self.regions[side].items():
                point=vertices[ids].mean(0).astype(float)
                hz=column_hits(point[:2],tri)
                dz=float((point[2]-hz[-1])*1000) if len(hz) else None
                closest=np.r_[np.clip(point[:2],lo,hi),surf["z"]]
                pts[region]=dict(thigh_gap_mm=dz,thigh_distance_mm=nearest(point,tri)*1000,
                                 rail_distance_mm=float(np.linalg.norm(point-closest)*1000))
            valid=[x["thigh_gap_mm"] for x in pts.values() if x["thigh_gap_mm"] is not None]
            min_gap=min(valid,default=None)
            min_sep=min(min(x["thigh_distance_mm"],x["rail_distance_mm"]) for x in pts.values())
            scan=self.scan_hand(vertices[self.hand[side]].astype(float),tri)
            lap=len(valid)>=2 and -.1<=min_gap<=10.
            rail_hit=bool(rail[side]["contact"])
            scores[side]=dict(rail=rail_hit,thigh=bool(lap and not rail_hit),
                thigh_generator_tolerance=bool(len(valid)>=2 and 1.<=min_gap<=5.),
                free=bool(not rail_hit and not lap and min_sep>=15.),
                self_clear=scan["max_vertical_inside_mm"]<=2., thigh_coverage=len(valid),
                min_vertical_gap_mm=min_gap, min_clearance_mm=min_sep,patches=pts,**scan)
        return scores
