"""Author a reviewable Node B fixture bank from audited CAD and weak cues.

The generator consumes only Node A CAD receipts and OBJ bytes. All changed
dimensions and observations are explicit author choices. A separate review
and freeze step owns admission to a solver replay.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from itertools import product
import json
from math import cos, radians, sin
from pathlib import Path

import numpy as np

from .geometry import OriginalMesh, self_crossings
from .sketch import validate_sketch


_FAMILIES = ("chair", "bench", "table")
_SHAPES = ("neutral", "shaped")
_AXES = [[0, 1, 0], [0, 0, -1]]
_TRANSFER = {
    "min_torso_lean_deg": 15,
    "min_palm_load_each": .06,
    "min_elbow_flex_difference_deg": 10,
}
_MAIN_REGION = {"chair": "seat", "bench": "bench_top", "table": "table_top"}
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_OUTWARD = (
    ((0, 0, -1), (3, 2, 1, 0)), ((0, 0, 1), (4, 5, 6, 7)),
    ((0, -1, 0), (0, 1, 5, 4)), ((1, 0, 0), (1, 2, 6, 5)),
    ((0, 1, 0), (2, 3, 7, 6)), ((-1, 0, 0), (3, 0, 4, 7)),
)


def _obj_arrays(blob):
    vertices, faces = [], []
    for line in blob.decode("ascii").splitlines():
        values = line.partition("#")[0].split()
        if not values:
            continue
        kind, *coords = values
        if len(coords) != 3 or kind not in {"v", "f"}:
            raise ValueError("Expected the audited plain vertex and triangle OBJ format.")
        if kind == "v":
            vertices.append(tuple(map(float, coords)))
        else:
            faces.append(tuple(int(i)-1 for i in coords))
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _asset(blob, regions, prior=None):
    vertices, faces = _obj_arrays(blob)
    cad = OriginalMesh(vertices, faces, regions)
    raw_hash = sha256(blob).hexdigest()
    if prior is not None and (raw_hash != prior["file_sha256"] or cad.sha256 != prior["mesh_sha256"]
                              or len(vertices) != prior["vertices"] or len(faces) != prior["triangle_count"]):
        raise ValueError("Audited CAD SHA-256 or topology mismatch.")
    if not cad.closed or self_crossings(vertices, faces)["count"]:
        raise ValueError("Fixture CAD must be closed and free of original triangle self-intersections.")
    volume = float(np.einsum("ij,ij->i",cad.triangles[:,0],
                            np.cross(cad.triangles[:,1],cad.triangles[:,2])).sum()/6)
    if volume <= 0:
        raise ValueError("Expected outward original CAD winding.")
    return dict(sha256=raw_hash, mesh_sha256=cad.sha256,
                regions={k:list(ids) for k,ids in cad.regions.items()},
                bounds_m=[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()],
                region_bounds_m={name:[points.min(axis=0).tolist(),points.max(axis=0).tolist()]
                                 for name,ids in cad.regions.items()
                                 if len(points := cad.triangles[list(ids)].reshape(-1,3))},
                vertices=len(vertices), triangles=len(faces), closed=True,
                exact_self_intersection_pairs=0)


def _read_baseline(base_dir):
    manifest = (base_dir / "inputs.json").read_bytes()
    original = json.loads(manifest.decode("utf-8-sig"))["cad"]
    assets, blobs = {}, {}
    for family in _FAMILIES:
        prior = original[family]
        name = prior["file"]
        path = (base_dir / name).resolve()
        if path.parent != base_dir or path.suffix.lower() != ".obj":
            raise ValueError("Base CAD receipt must name an OBJ directly inside the audited bank.")
        if any(prior[k] != v for k,v in (("unit","m"),("frame","furniture"),("ground_m",0.))):
            raise ValueError(f"Unexpected CAD coordinate convention for {family}.")
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != prior["file_sha256"]:
            raise ValueError(f"Audited CAD SHA-256 mismatch for {family}.")
        asset = _asset(blob, prior["regions"], prior)
        if _MAIN_REGION[family] not in asset["regions"]:
            raise ValueError(f"Missing audited support faces for {family}.")
        dest = f"{family}_base.obj"
        blobs[dest] = blob
        assets[dest] = dict(asset, family=family, group="base", original_filename=name)
    return assets, blobs, sha256(manifest).hexdigest()


def _parts(family):
    # Coarse authored furniture dimensions, in metres.
    if family == "chair":
        slab = ((-.300, -.180, .420), (.300, .220, .454))
    elif family == "bench":
        slab = ((-.380, -.335, .366), (.380, .265, .406))
    else:
        slab = ((-.465, .230, .997), (.465, .835, 1.046))
    low, high = slab
    boxes = [slab]
    for x,y in product((low[0]+.022, high[0]-.068), (low[1]+.025, high[1]-.081)):
        boxes.append(((x,y,0.),(x+.046,y+.056,low[2])))
    planes = [(_MAIN_REGION[family],(0,0,1),high[2],2,None)]
    if family == "chair":
        for left,right in ((-.300,-.260),(.260,.300)):
            boxes.append(((left,-.180,.420),(right,-.130,.850)))
        boxes.append(((-.295,-.201,.625),(.295,-.163,.850)))
        planes.append(("backrest",(0,1,0),-.163,1,lambda points:min(p[2] for p in points)>=.625))
        for low_x,high_x,side in ((-.330,-.279,"left"),(.279,.330,"right")):
            stem_x = (max(low_x,-.300), min(high_x,.300))
            for near_y in (-.137,.119):
                boxes.append(((stem_x[0],near_y,.430),(stem_x[1],near_y+.023,.665)))
            boxes.append(((low_x,-.148,.665),(high_x,.163,.696)))
            planes.append((f"{side}_armrest",(0,0,1),.696,2,
                           lambda points, left=low_x, right=high_x:all(left<=p[0]<=right for p in points)))
    return boxes, planes


def _variant(family):
    """Generate only exterior triangles of a connected orthogonal solid."""
    boxes, planes = _parts(family)
    boxes = [tuple(tuple(round(y,6) for y in p) for p in box) for box in boxes]
    coordinates = [sorted({b[end][a] for b in boxes for end in (0,1)}) for a in range(3)]
    cells = []
    for key in product(*(range(len(axis)-1) for axis in coordinates)):
        point = [(axis[i]+axis[i+1])/2 for axis,i in zip(coordinates,key,strict=True)]
        if any(all(a<p<b for a,p,b in zip(lo,point,hi,strict=True)) for lo,hi in boxes):
            cells.append(key)
    filled = set(cells)
    vertex_ids, faces = {}, []
    regions = {r[0]:[] for r in planes}
    for key in cells:
        for normal, quad in _OUTWARD:
            if tuple(i+j for i,j in zip(key,normal,strict=True)) in filled:
                continue
            points = [tuple(axis[i+corner[d]] for d,(axis,i) in enumerate(zip(coordinates,key,strict=True)))
                      for corner in (_CORNERS[j] for j in quad)]
            for name, direction, value, axis, predicate in planes:
                if normal==direction and points[0][axis]==value and (predicate is None or predicate(points)):
                    regions[name].extend((len(faces),len(faces)+1))
            a,b,c,d = [vertex_ids.setdefault(p,len(vertex_ids)+1) for p in points]
            faces.extend(((a,b,c),(a,c,d)))
    blob = ("".join("v %.6f %.6f %.6f\n" % point for point in vertex_ids) +
            "".join("f %d %d %d\n" % face for face in faces)).encode("ascii")
    return blob, regions


def _contact(parts, surfaces, *, role="support", visibility="visible", confidence=.77):
    return dict(body_parts=list(parts), surface_candidates=list(surfaces), role=role,
                visibility=visibility, view_id="side", confidence=confidence)


def _direction(segment, angle_deg, *, up, confidence=.59):
    angle = radians(angle_deg)
    return dict(view_id="side", segment=segment, direction_xy=[sin(angle),-cos(angle) if up else cos(angle)],
                visibility="visible", confidence=confidence)


def _sketch(key, family, group, shape, regions):
    mapping = {"floor":["ground"]}
    feet = ("left_sole","right_sole")
    if family == "chair":
        mapping["seat"] = ["seat"]
        contacts = [_contact(("pelvis",),("seat",)), _contact(feet,("floor",))]
        if "backrest" in regions:
            mapping["backrest"] = ["backrest"]
            if group=="base" and shape=="neutral":
                contacts.append(_contact(("back",),("backrest",),confidence=.65))
        for name in ("left_armrest","right_armrest"):
            if name in regions:
                mapping[name] = [name]
        observations = [_direction("torso",5.,up=True)]
    elif family == "bench":
        mapping["bench_surface"] = ["bench_top"]
        contacts = [_contact(feet,("bench_surface",))]
        observations = [_direction("torso",20.,up=True)]
    else:
        mapping["work_surface"] = ["table_top"]
        contacts = [_contact(("left_palm","right_palm"),("work_surface",)), _contact(feet,("floor",))]
        observations = [_direction("torso",28. if group=="variant" else 21.,up=True)]
        if group=="variant":
            observations += [_direction("left_forearm",69.,up=False,confidence=.56),
                             _direction("right_forearm",34.,up=False,confidence=.56)]
    hypotheses = [dict(id="primary",contacts=contacts,pose_observations=observations)]
    if family=="bench" and group=="variant":
        hypotheses = [dict(id=f"{side}_palm_occluded",pose_observations=observations,
                           contacts=[*contacts,_contact((f"{side}_palm",),(),role="unknown",
                                                         visibility="occluded",confidence=0.)])
                      for side in ("left","right")]
    doc = dict(schema_version=1, interaction_id=key, record_kind="image_observation",source="fixture",
               views=[dict(view_id="side",image_size=[512,384],axes="x_right_y_down")],
               hypotheses=hypotheses)
    return validate_sketch(doc), mapping


def _write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                    encoding="utf-8",newline="\n")


def _write_atlas(output, rows, assets, sketches):
    columns = ("id","family","group","shape","asset","sha256","sketch","hypotheses","main_surface_z_m")
    with (output/"fixture_atlas.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for r in rows:
            a = assets[r["asset"]]
            writer.writerow([*(r[k] for k in columns[:7]),len(sketches[r["sketch"]]["hypotheses"]),
                             a["region_bounds_m"][_MAIN_REGION[r["family"]]][1][2]])
    lines = [
        "# Node B fixture review", "",
        "Candidate geometry and observations for review before any solver replay.", "",
        "The six base rows use byte-identical Node A furniture OBJ files. The original base table remains the audited slab.",
        "The four variant rows comprise one armchair, one narrower bench, and two shapes on the same four-legged table.",
        "The narrow bench keeps both supported soles in each hypothesis while the occluded palm side changes.",
        "The variant table uses the same asymmetric sketch and transfer criteria for both shapes.",
        "Base and variant assets use a separate ground plane at z = 0.", "",
        "| Original asset | Faces | Min XYZ (m) | Max XYZ (m) |", "| --- | ---: | --- | --- |",
    ]
    for name,a in assets.items():
        lines.append(f"| {name} | {a['triangles']} | {a['bounds_m'][0]} | {a['bounds_m'][1]} |")
    lines += ["","Every asset passed original-triangle closure, orientation, and self-intersection checks.",
              "The fixture atlas records the row-level CAD and sketch identities.",
              "All sketch orientations are projected cues. The bank contains no body poses or 3D observation anchors."]
    (output/"fixture_review.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def create_fixture_bank(base_dir: Path, output: Path) -> dict:
    """Write a fresh, deliberately unsealed fixture bank and return its manifest."""
    base_dir, output = Path(base_dir).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(base_dir):
        raise ValueError("Bank output must live outside the read-only Node A directory.")
    if output.exists():
        raise FileExistsError(output)
    assets, blobs, base_receipt = _read_baseline(base_dir)
    for family in _FAMILIES:
        name = f"{family}_variant.obj"
        blob, regions = _variant(family)
        blobs[name] = blob
        assets[name] = dict(_asset(blob,regions),family=family,group="variant")
    specs = [(f,"base",s) for f in _FAMILIES for s in _SHAPES] + [
        ("chair","variant","neutral"), ("bench","variant","shaped"),
        *(("table","variant",s) for s in _SHAPES),
    ]
    rows, sketches = [], {}
    for family,group,shape in specs:
        row_id = f"{family}_{group}_{shape}"
        filename = f"{family}_{group}.obj"
        a = assets[filename]
        transfer = family=="table" and group=="variant"
        key = "table_variant_asymmetric" if transfer else row_id
        sketch,mapping = _sketch(key,family,group,shape,a["regions"])
        sketch_filename = key+".json"
        sketches[sketch_filename] = sketch
        rows.append(dict(id=row_id,family=family,group=group,shape=shape,asset=filename,
                         sha256=a["sha256"],regions=a["regions"],sketch=sketch_filename,
                         semantic_regions=mapping,view_axes=_AXES,
                         **({"criteria":dict(_TRANSFER)} if transfer else {}),
                         **({"multi_solution":True} if row_id=="bench_base_neutral" else {})))
    document = dict(schema_version=1,status="candidate",ground_z_m=0.,base_cad_receipt_sha256=base_receipt,
                    rows=rows,assets=assets,report="fixture_review.md",atlas="fixture_atlas.csv")
    output.mkdir(parents=True,exist_ok=False)
    for filename,blob in blobs.items():
        (output/filename).write_bytes(blob)
    for filename,sketch in sketches.items():
        _write_json(output/filename,sketch)
    _write_atlas(output,rows,assets,sketches)
    _write_json(output/"fixtures.json",document)
    return document


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    document=create_fixture_bank(args.base_dir,args.output)
    print(f"REVIEW BANK {len(document['rows'])} rows at {args.output.resolve()}",flush=True)


if __name__ == "__main__":
    main()
