"""Export finite runtime planes and replay frozen CPU scoring for P9A-v2."""

import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull

from . import p9a_cpu as v1
from .acceptance import GROUND_HEIGHT_M
from .b_contact_patch import _plane
from .p9a_v2_gpu import (
    INPUT_SHAPES, PLANE_FIELDS, PROXY_FIELDS, READOUT, SITE_METRICS, WARM_SHAPES, load_input,
)


V1 = v1.AUDIT / "p9a-diff-sdf-probe-20261202T060148Z"
PLANE_FILE = "planes.npz"
V1_INPUT_FILE = "v1-input.npz"
PACKET_FIELDS = (*INPUT_SHAPES, "loo_reliability", *WARM_SHAPES)
PLANE_PACKET_FIELDS = (*PLANE_FIELDS, "plane_is_support")
LEGACY_FIELDS = ("tabletop_lo_xy","tabletop_hi_xy","tabletop_z",*v1.PARTS)
PREFLIGHT_TOLERANCE = 5.e-5


def _finite_plane(cad, region):
    if region not in cad.regions:
        raise ValueError(f"Runtime contact surface is not bound in CAD: {region!r}")
    triangles, origin, normal = _plane(cad.triangles[list(cad.regions[region])])
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = axis - (axis@normal)*normal
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent,np.cross(normal,tangent)))
    points = ((triangles-origin)@basis.T).reshape(-1,2)
    hull = ConvexHull(np.unique(points,axis=0))
    vertices = hull.points[hull.vertices]
    squared_area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    if not np.isclose(squared_area.sum()*.5,hull.volume,rtol=1.e-7,atol=1.e-10):
        raise ValueError(f"Region {region!r} is not a single convex planar patch; retain its finite geometry.")
    edge = np.roll(vertices,-1,axis=0)-vertices
    inside = np.column_stack((-edge[:,1],edge[:,0])) / np.linalg.norm(edge,axis=1)[:,None]
    limits = np.c_[inside,-np.einsum("ij,ij->i",inside,vertices)]
    return origin,normal,basis,limits


def plane_arrays(cad, contacts, vertex_count):
    """One row per runtime role; each convex face uses normalized uv inequalities."""
    floor = (np.array([0.,0.,GROUND_HEIGHT_M]),np.array([0.,0.,1.]),np.eye(3)[:2],np.empty((0,3)))
    planes = {"ground":floor}
    records, geometry, masks = [],[],[]
    graph = list(contacts)
    if not any(edge["surface"]=="ground" for edge in graph):
        graph.append(dict(surface="ground",body_part=None,role="clearance",samples=[]))
    for edge in graph:
        region, role = edge["surface"], edge["role"]
        if role not in ("support","touch","clearance"):
            raise ValueError(f"Unknown runtime contact role: {role!r}")
        if region not in planes:
            planes[region] = _finite_plane(cad,region)
        ids = np.asarray(edge["samples"])
        if ids.size and (ids.ndim!=1 or ids.dtype.kind not in "iu" or
                         np.any((ids<0) | (ids>=vertex_count))):
            raise ValueError(f"Invalid original-mesh samples for {edge['body_part']!r}.")
        mask = np.zeros(vertex_count,bool)
        if role!="clearance":
            if not ids.size:
                raise ValueError(f"The {role} role requires original-mesh samples.")
            mask[ids] = True
        geometry.append(planes[region])
        masks.append(mask)
        records.append(dict(region=region,role=role,body_part=edge["body_part"],
                            n_contact_vertices=int(mask.sum()),
                            edge_count=len(planes[region][3])))
    origin,normal,basis,limits = zip(*geometry,strict=True)
    padded = np.zeros((len(records),max(1, *(len(row) for row in limits)),3),np.float32)
    for i, row in enumerate(limits):
        padded[i,:len(row)] = row
    return dict(plane_origin=np.asarray(origin,np.float32),plane_normal=np.asarray(normal,np.float32),
                plane_tangents=np.asarray(basis,np.float32),plane_uv_limits=padded,
                plane_contact_mask=np.stack(masks),
                plane_is_ground=np.asarray([r["region"]=="ground" for r in records]),
                plane_is_support=np.asarray([r["role"]=="support" for r in records])),records


def _fields(path, expected):
    with np.load(path,allow_pickle=False) as contents:
        if len(contents.files)!=len(expected) or set(contents.files)!=set(expected):
            raise ValueError(f"Unexpected or repeated source fields in {path}.")
        values = {key:contents[key] for key in expected}
    if any(value.dtype.kind not in "bfiu" or not np.isfinite(value).all() for value in values.values()):
        raise ValueError(f"Nonfinite or nonnumeric runtime field in {path}.")
    return values


def _packet_sources(legacy, planes):
    original = _fields(legacy,(*PACKET_FIELDS,*LEGACY_FIELDS))
    return {**{key:original[key] for key in PACKET_FIELDS}, **_fields(planes,PLANE_PACKET_FIELDS)}


def _verify_packet(path, source_arrays, tolerance):
    data = _fields(path,tuple(source_arrays))
    load_input(path,tolerance)
    for key, expected in source_arrays.items():
        if data[key].dtype!=expected.dtype or not np.array_equal(data[key],expected):
            raise ValueError(f"Runtime packet field {key!r} does not match its source: {path}")


def _v1_source(source, shape):
    prior = V1/"cases"/source/shape
    origin = prior/"input.npz"
    receipt_path = prior/"input-receipt.json"
    receipt = v1._read(receipt_path)
    locked = v1._read(V1/"protocol.json")["assets"]["shape_inputs_sha256"][f"{source}/{shape}"]
    if receipt["input_sha256"]!=locked or v1._sha(origin)!=locked:
        raise ValueError(f"Original runtime input differs from the locked v1 replay: {prior}")
    return origin, receipt, receipt_path


def _verify_input(case, source, shape, prepared, plane_hash, tolerance):
    legacy, original, original_receipt = _v1_source(source,shape)
    if (prepared["v1_input_file"]!=V1_INPUT_FILE or prepared["planes_file"]!=PLANE_FILE
            or prepared["v1_input_sha256"]!=original["input_sha256"]
            or prepared["v1_input_receipt_sha256"]!=v1._sha(original_receipt)
            or prepared["assets"]!=original["assets"]
            or prepared["context_sha256"]!=original["context_sha256"]
            or prepared["p8a_protocol_sha256"]!=original["p8a_protocol_sha256"]):
        raise ValueError(f"Runtime input provenance differs from the original v1 receipt: {case}")
    packet, copied, planes = case/"input.npz",case/V1_INPUT_FILE,case/PLANE_FILE
    if (any(p.is_symlink() for p in (packet,copied,planes))
            or v1._sha(packet)!=prepared["input_sha256"]
            or v1._sha(copied)!=prepared["v1_input_sha256"]
            or v1._sha(planes)!=plane_hash or prepared["planes_sha256"]!=plane_hash):
        raise ValueError(f"Runtime packet or scanned sources changed: {case}")
    _verify_packet(packet,_packet_sources(legacy,planes),tolerance)


def _prepare(out, source, shape, cad, assets):
    start = perf_counter()
    case = out/"cases"/source/shape
    origin,receipt,source_receipt = _v1_source(source,shape)
    if receipt["assets"]!=assets:
        raise ValueError(f"CPU CAD or model differs from archived v1 input: {origin}")
    path,lock = case/"input.npz",case/"input-receipt.json"
    plane_file = case/PLANE_FILE
    legacy_file = case/V1_INPUT_FILE
    if lock.is_file():
        prepared = v1._read(lock)
        if "v1_input_sha256" in prepared:
            _verify_input(case,source,shape,prepared,prepared["planes_sha256"],PREFLIGHT_TOLERANCE)
            return prepared
        if v1._sha(path)!=receipt["input_sha256"] or v1._sha(plane_file)!=prepared["planes_sha256"]:
            raise ValueError(f"The active v2 preparation files changed: {case}")
    if (out/"protocol.json").exists() or (case/"gpu").exists():
        raise ValueError("Cannot migrate the active input after protocol registration or GPU start.")
    archive = v1.P8A/source/shape
    _,ctx,_ = v1._load_runtime_context(archive,receipt["p8a_protocol_sha256"])
    if v1._sha(archive/"context.json") != receipt["context_sha256"]:
        raise ValueError("Original runtime contact context differs from the input receipt.")
    arrays,labels = plane_arrays(cad,ctx["graph"],10475)
    case.mkdir(parents=True,exist_ok=True)
    tmp = legacy_file.with_suffix(".tmp.npz")
    copyfile(origin,tmp)
    tmp.replace(legacy_file)
    if plane_file.exists():
        previous = _fields(plane_file,PLANE_PACKET_FIELDS)
        if any(not np.array_equal(previous[key],arrays[key]) for key in arrays):
            raise ValueError(f"Existing plane arrays differ from the original runtime CAD: {case}")
    else:
        tmp = plane_file.with_suffix(".tmp.npz")
        np.savez(tmp,**arrays)
        tmp.replace(plane_file)
    combined = _packet_sources(legacy_file,plane_file)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,**combined)
    _verify_packet(tmp,combined,PREFLIGHT_TOLERANCE)
    tmp.replace(path)
    prepare_s = perf_counter()-start
    result = dict(receipt,input_sha256=v1._sha(path),v1_input_sha256=receipt["input_sha256"],
                  v1_input_file=V1_INPUT_FILE,v1_input_receipt_sha256=v1._sha(source_receipt),
                  runtime_context_source=str(archive/"context.json"),planes_file=PLANE_FILE,
                  planes_sha256=v1._sha(plane_file),plane_rows=labels,
                  merged_packet_fields=list(combined),
                  v1_prepare_s=receipt["prepare_s"],prepare_s=prepare_s,
                  frontend_charged_s=receipt["historical_frontend_s"]+prepare_s)
    v1._atomic(lock,result)
    print(source,shape,"prepared",result["input_sha256"],result["planes_sha256"],flush=True)
    return result


def _load_run(folder, variant, protocol_hash, input_hash, betas, warm, *, steps=None, site_count=None):
    sealed = folder/"sealed.json"
    summary = v1._read(sealed)
    identity = {"variant":variant,"protocol_sha256":protocol_hash,"input_sha256":input_hash,
                "planes_sha256":None}
    if any(summary.get(k)!=value for k,value in identity.items()):
        raise ValueError(f"GPU seal uses a different protocol or merged input: {sealed}")
    rows = summary["seeds"]
    expected = {*v1.SEEDS,*((v1.WARM,) if warm else ())}
    if set(rows)!=expected:
        raise ValueError(f"GPU seed IDs differ from the registered set: {sealed}")
    payload, completed, eligible = {},set(),set()
    for seed, row in rows.items():
        if row["status"]=="error":
            if not isinstance(row.get("error"),str) or not row["error"] or (folder/f"{seed}.npz").exists():
                raise ValueError(f"Malformed GPU error receipt for {seed}: {sealed}")
            continue
        if row["status"]!="completed":
            raise ValueError(f"Unknown GPU seed status for {seed}: {sealed}")
        path = v1._pose_lock(folder,seed,row)
        q,t,b = v1.load_shape_pose(path)
        if not np.array_equal(b,betas) or v1._pose_sha(q,t)!=row["pose_sha256"]:
            raise ValueError(f"Native GPU pose or target shape disagrees with seal: {path}")
        payload[path.name] = row["sha256"]
        completed.add(seed)
        if seed in v1.SEEDS and row["metrics"]["terminal_eligible"]:
            eligible.add(seed)
    ranked,selected = summary["ranked_ids"],summary["selected_id"]
    winner = rows[selected] if selected in eligible else {}
    if (set(ranked)!=eligible or len(ranked)!=len(eligible)
            or selected!=(ranked[0] if ranked else None)
            or summary["selected_sha256"]!=winner.get("sha256")
            or summary["selected_pose_sha256"]!=winner.get("pose_sha256")):
        raise ValueError(f"GPU selected ID or selected hashes contradict the blind ranking: {sealed}")
    trace = folder/"trace.npz"
    trace_seal = summary["trace"]
    if trace_seal["file"]!=trace.name or trace.is_symlink() or v1._sha(trace)!=trace_seal["sha256"]:
        raise ValueError(f"GPU trace hash mismatch: {trace}")
    payload[trace.name] = trace_seal["sha256"]
    trace_steps = {}
    with np.load(trace,allow_pickle=False) as data:
        trace_keys = {"columns","site_columns","proxy_columns","proxy_regions",
                      *(f"{seed}{suffix}" for seed in completed for suffix in ("","_sites","_self"))}
        if (len(trace_keys)!=len(data.files) or set(data.files)!=trace_keys
                or list(trace_seal["columns"])!=list(READOUT)
                or data["columns"].tolist()!=list(READOUT)
                or data["site_columns"].tolist()!=list(SITE_METRICS)
                or data["proxy_columns"].tolist()!=list(PROXY_FIELDS)):
            raise ValueError(f"Unrecognized GPU trace schema: {trace}")
        regions = data["proxy_regions"]
        if regions.ndim!=1 or regions.dtype.kind!="U" or not len(regions) or len(set(regions))!=len(regions):
            raise ValueError(f"Missing or repeated proxy regions: {trace}")
        for seed in completed:
            row = rows[seed]
            base,site,proxy = (data[f"{seed}{suffix}"] for suffix in ("","_sites","_self"))
            site_rows = row["site_metrics"]
            count = len(base)
            if (not count or base.shape!=(count,len(READOUT))
                    or site.shape!=(count,len(site_rows),len(SITE_METRICS))
                    or (site_count is not None and len(site_rows)!=site_count)
                    or proxy.shape!=(count,len(regions),len(PROXY_FIELDS))
                    or any(a.dtype.kind not in "fi" or not np.isfinite(a).all() for a in (base,site,proxy))):
                raise ValueError(f"Malformed main/site/self array for {seed}: {trace}")
            observed = base[:,0].tolist()
            if (observed[0]!=0 or observed[-1]!=row["steps"] or np.any(np.diff(observed)<=0)
                    or (steps is not None and observed!=steps)
                    or base[-1,READOUT.index("common_energy")]!=row["energy"]
                    or base[-1,READOUT.index("self")]!=row["self_proxy"]):
                raise ValueError(f"Missing steps or divergent terminal loss for {seed}: {trace}")
            if not np.array_equal(site[-1],[[r[k] for k in SITE_METRICS] for r in site_rows]):
                raise ValueError(f"Terminal contact-site telemetry disagrees for {seed}: {trace}")
            trace_steps[seed] = observed
    return dict(folder=folder,summary=summary,selected=selected,rows=rows,
                sealed_sha256=v1._sha(sealed),payload_sha256=payload,trace_steps=trace_steps)


def _intent_controls(case, primary, receipt, load, registries):
    if (not receipt["passed"] or receipt["selected"]!=primary["selected"]
            or receipt["reference_hashes"]!=primary["payload_sha256"]):
        raise ValueError(f"The negative-control ledger does not bind the v2 primary run: {case}")
    for mode in ("removed","replaced"):
        folder = case/"negative-controls"/mode
        row = receipt["by_control"][mode]
        control = load(folder/"gpu")
        if (v1._sha(folder/"input.npz")!=registries["input_sha256"]
                or not all(row[k] for k in ("passed","same_input","same_selection"))
                or control["selected"]!=primary["selected"]
                or control["payload_sha256"]!=primary["payload_sha256"]
                or {k:v["status"] for k,v in control["rows"].items()}
                != {k:v["status"] for k,v in primary["rows"].items()}):
            raise ValueError(f"Independent-intent negative control differs from primary: {folder}")


def _sealed_panel(out, model_sha):
    protocol = out/"protocol.json"
    digest = v1._sha(protocol)
    if digest!=(out/"protocol.sha256").read_text(encoding="utf-8-sig").strip():
        raise ValueError("P9A-v2 protocol hash differs from its registration.")
    spec = v1._read(protocol)
    assets,cases,gpu = (spec[k] for k in ("assets","cases","gpu"))
    if (cases["sources"]!=list(v1.SOURCES) or cases["shapes"]!=list(v1.SHAPES)
            or cases["default"]!=v1.DEFAULT or cases["ablations"]!=[]
            or cases["pure_seed_count"]!=len(v1.SEEDS) or cases["independent_warm"] is not True):
        raise ValueError("Expected the registered P9A-v2 four-case matrix without ablations.")
    if (assets["model_sha256"]!=model_sha or assets["v1_protocol_sha256"]!=v1._sha(V1/"protocol.json")
            or spec["budget"]["polish"]!={"iterations":v1.runtime.ITERATIONS,"p5f":"all OFF",
                                         "soft_seconds":v1.runtime.CASE_SECONDS}
            or any(asdict(v1.runtime.OFF).values())):
        raise ValueError("The v1 sources or frozen P5D configuration differ from registration.")
    controls = v1._read(out/"negative-controls.json")
    if controls["protocol_sha256"]!=digest or not controls["passed"]:
        raise ValueError("The v2 negative controls must pass under the locked protocol.")
    total,stride = gpu["optimization"]["steps"],gpu["trace"]["stride"]
    steps = [*range(0,total,stride),total]
    tolerance = gpu["v2"]["planes"]["numeric_frame_tolerance"]
    panel = {}
    for source in v1.SOURCES:
        for shape in v1.SHAPES:
            key = f"{source}/{shape}"
            case = out/"cases"/source/shape
            prepared = v1._read(case/"input-receipt.json")
            if (prepared["input_sha256"]!=assets["shape_inputs_sha256"][key]
                    or prepared["v1_input_sha256"]!=assets["v1_shape_inputs_sha256"][key]):
                raise ValueError(f"Case input or v1 provenance hash differs from registration: {case}")
            _verify_input(case,source,shape,prepared,assets["shape_planes_sha256"][key],tolerance)
            inp = load_input(case/"input.npz",tolerance)
            expected = dict(input_sha256=prepared["input_sha256"],model_sha256=model_sha,
                            sdf_sha256=assets["sdf_sha256"],
                            cad_sha256=prepared["assets"]["cad"]["cad_geometry_sha256"])

            def load(folder):
                run = _load_run(folder,v1.DEFAULT,digest,expected["input_sha256"],inp["betas"],warm=True,
                                steps=steps,site_count=len(inp["plane_origin"]))
                if any(run["summary"].get(k)!=v for k,v in expected.items()):
                    raise ValueError(f"GPU CAD, SDF or model differs from registration: {folder}")
                return run

            primary = load(case/"gpu"/v1.DEFAULT)
            _intent_controls(case,primary,controls["cases"][key],load,expected)
            panel[source,shape] = {v1.DEFAULT:primary}
    return digest,panel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","score"))
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--source",choices=v1.SOURCES)
    parser.add_argument("--shape",choices=v1.SHAPES)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    if root.parent!=v1.AUDIT.resolve() or not root.name.startswith("p9a-v2-probe-"):
        parser.error("Use a new P9A-v2 local audit output.")
    v1.configure_threads()
    model,cad,assets = v1.table_inputs()
    if args.command=="score":
        protocol_hash, panel = _sealed_panel(root,assets["model"]["model_sha256"])
        seconds = v1._read(root/"protocol.json")["budget"]["full_wall_seconds"]
    for source in (args.source,) if args.source else v1.SOURCES:
        for shape in (args.shape,) if args.shape else v1.SHAPES:
            if args.command=="prepare":
                _prepare(root,source,shape,cad,assets)
            else:
                v1._score_case(root,source,shape,model,cad,assets,protocol_hash,panel[source,shape],seconds)


if __name__=="__main__":
    main()
