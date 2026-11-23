"""Cross-check furniture-derived floor estimates with the real RGB-D background."""

import argparse
from statistics import mean

import numpy as np

from prepare_behave import ROOT, CALIBS, read_json, write_json


def fit_background_plane():
    path = CALIBS/"Date03/background/background.ply"
    with path.open("rb") as stream:
        header = []
        for line in stream:
            if line == b"end_header\n":
                break
            header.append(line)
        if header[:2] != [b"ply\n",b"format binary_little_endian 1.0\n"] or header[-7:] != [
            b"property float x\n",b"property float y\n",b"property float z\n",
            b"property uchar red\n",b"property uchar green\n",b"property uchar blue\n",b"property uchar alpha\n"]:
            raise ValueError("Unexpected official Date03 point-cloud format")
        pc = np.memmap(path,dtype=[("point","<f4",3),("rgba","u1",4)],offset=stream.tell(),mode="r")["point"][::50]
    x,y,z = pc.T
    # Crop to the bottom part of the furnished capture space. In the k1 RGB frame,
    # y points down and the person/chair recordings sit two to three metres ahead.
    candidates = pc[(np.abs(x)<2.5) & (y>.8) & (y<1.8) & (z>1.1) & (z<4.) & np.isfinite(pc).all(axis=1)]
    rng = np.random.default_rng(101)
    best = None
    for _ in range(300):
        p,q,r = candidates[rng.choice(len(candidates),size=3,replace=False)]
        n = np.cross(q-p,r-p)
        if np.linalg.norm(n) < 1e-8:
            continue
        n /= np.linalg.norm(n)
        n *= -np.sign(n[1])
        if n[1] > -.96:
            continue
        close = np.abs((candidates-p) @ n) <= .020
        count = int(close.sum())
        if best is None or count > best[0]:
            best = (count,close)
    if best is None or best[0] < 100 or best[0] < len(candidates)*.3:
        raise ValueError("Unable to identify a well-supported horizontal floor")
    points = candidates[best[1]]
    center = points.mean(0)
    _,_,basis = np.linalg.svd(points-center,full_matrices=False)
    n = basis[-1] * -np.sign(basis[-1,1])
    rms = float(np.sqrt(np.mean(((points-center) @ n)**2)))
    return n, float(n @ center), rms, len(points), len(candidates)


def evaluate(stage, seed):
    n, origin, residual, inliers, total = fit_background_plane()
    details = {}
    for folder in sorted((ROOT/"behave_cases").glob("behave_Date03_*")):
        alignment = read_json(folder/"alignment.json")
        asset = read_json(folder/"furniture/furniture.json")
        m = np.asarray(alignment["world_from_furniture"])
        p = m[:3,:3] @ np.array([0.,0.,asset["floor_z"]]) + m[:3,3]
        row = dict(proxy_floor_origin_gap_mm=1000*float(n @ p-origin),
                   estimated_normal_angle_deg=float(np.rad2deg(np.arccos(np.clip(n @ m[:3,2],-1,1)))),
                   meshes={})
        for path in sorted(folder.glob(f"mesh_*_{seed}_{stage}.npz")):
            mode = path.stem.split("_")[1]
            with np.load(path,allow_pickle=False) as mesh:
                world = mesh["vertices"] @ m[:3,:3].T + m[:3,3]
            row["meshes"][mode] = float((world @ n-origin).min()*1000)
        details[folder.name] = row
    for requested in details.values():
        assert requested["meshes"]
    summary = {mode:dict(penetration_over_5_mm=sum(v["meshes"][mode]<-5 for v in details.values()),
                         mean_penetration_mm=mean(max(0.,-v["meshes"][mode]) for v in details.values()))
               for mode in next(iter(details.values()))["meshes"]}
    result = dict(stage=stage,seed=seed,plane_normal=n.tolist(),plane_offset_m=origin,
                  inlier_rmse_mm=1000*residual,inliers=inliers,candidates=total,
                  summary=summary,details=details)
    write_json(ROOT/f"behave_{stage}_background_floor.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("frozen","pilot","formal"))
    parser.add_argument("--seed",type=int,default=343702)
    args=parser.parse_args()
    evaluate(args.stage,args.seed)
