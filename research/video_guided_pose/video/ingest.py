"""E4 local footage receipts and exact-calibration paired-video smoke test."""

import argparse
from fractions import Fraction
from hashlib import sha256 as text_sha256
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..asset_contract import check_identity, sha256, validate_manifest
from ..assets.roundtrip import read_json, write_json
from ..camera.media import HEIGHT, WIDTH, checked_run, read_bgr, read_table_obj, table_mask
from ..camera.track import camera_from_record, verify_cad_witness
from ..geometry.pilot import pose_process
from ..observations.keypoints import (
    JOINT_IDS, POINT_NAMES, detect_observations, load_detector, save_observations,
)


SOURCE_FILES = ("empty_orbit.mp4", "scale_reference.png", "camera_track.json")
SCHEMA = "azimuth-video-proposal/1"


def reproducible(command, args):
    return [sys.executable, "-B", "-m", "video_guided_pose", command, *args]


def create_kit(args, argv):
    manifest = validate_manifest(read_json(args.manifest))
    check_identity(args.cad, manifest["assets"]["cad"])
    track = read_json(args.e2 / "camera_track.json")
    if (read_json(args.e2 / "e2_verification.json")["status"] != "pass"
            or track["asset_manifest_sha256"] != sha256(args.manifest)
            or track["cad_sha256"] != sha256(args.cad)
            or track["video_sha256"] != sha256(args.e2 / "empty_orbit.mp4")
            or track["scale_reference_sha256"] != sha256(args.e2 / "scale_reference.png")):
        raise ValueError("Source E2 track, video, scale reference or CAD mismatch")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "incoming").mkdir()
    for name in SOURCE_FILES:
        shutil.copyfile(args.e2 / name, out / name)
    shutil.copyfile(args.cad, out / "furniture.obj")
    shutil.copyfile(Path(__file__).with_name("PROMPT.md"), out / "PROMPT.md")
    entries = {name: sha256(out / name) for name in (*SOURCE_FILES, "furniture.obj", "PROMPT.md")}
    write_json(out / "kit.json", {"schema": "azimuth-e4-kit/1", "files_sha256": entries,
               "template_sha256": track["template_sha256"], "asset_manifest_sha256": sha256(args.manifest),
               "source_command": reproducible("video-kit", argv)})
    write_json(out / "generation_meta.template.json", {
        "source_empty_sha256": entries["empty_orbit.mp4"],
        "reference_kind": "standing_scale",
        "reference_sha256": entries["scale_reference.png"],
        "engine": None, "model_version": None, "seed": None, "prompt_text": None,
        "source_notes": "Fill this with the inputs and model actually used. Preserve unknown fields as null.",
    })
    (out / "IMPORT.md").write_text(
        "# 本地手工生成与导入\n\n"
        "向生成工具提供空片、站姿尺度照和 PROMPT.md。保留返回的原视频文件，不裁片、不做转码。\n"
        "把原码流保存到 incoming/interaction.mp4。复制 generation_meta.template.json 为 "
        "incoming/generation_meta.json，登记实际输入和提示词，未知值留空。\n\n"
        "```powershell\n"
        "$env:PYTHONPATH = 'research;code'\n"
        "python -B -m video_guided_pose video-import --kit $kit --video (Join-Path $kit 'incoming/interaction.mp4') "
        "--kind manual --generation-meta (Join-Path $kit 'incoming/generation_meta.json') "
        "--ffprobe $ffprobe --output $newAudit\n"
        "```\n\n"
        "导入将保留码流、时间戳和核验图。手工原片还需逐帧验证家具相机及人物一致性。\n",
        encoding="utf-8",
    )
    print(out)
    return 0


def probe(video, ffprobe, out, tag):
    checked_run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                 "-show_format", "-of", "json", video], out, tag, timeout=120)
    document = read_json(out / f"{tag}.log")
    stream, = document["streams"]
    values = [row.get("pts", row.get("best_effort_timestamp")) for row in document["frames"]]
    if not values or any(value is None for value in values):
        raise ValueError("Video has no usable display timeline")
    pts = list(map(int, values))
    if len(set(pts)) != len(pts) or pts != sorted(pts):
        raise ValueError("Display timestamps are repeated or out of order")
    rotation = next((row["rotation"] for row in stream.get("side_data_list", []) if "rotation" in row),
                    stream.get("tags", {}).get("rotate", 0))
    return {"width": stream["width"], "height": stream["height"], "pts": pts,
            "codec": stream["codec_name"], "pixel_format": stream.get("pix_fmt"),
            "time_base": stream["time_base"], "avg_frame_rate": stream["avg_frame_rate"],
            "rotation": int(rotation), "pixel_aspect": stream.get("sample_aspect_ratio", "1:1"),
            "duration_s": document.get("format", {}).get("duration"),
            "coded_crop": {name: stream.get("crop_" + name) for name in ("left", "right", "top", "bottom")},
            "display_matrix": next((row.get("displaymatrix") for row in stream.get("side_data_list", [])
                                    if row.get("side_data_type") == "Display Matrix"), None)}


def compare_timeline(source, candidate):
    source_t = [Fraction(value)*Fraction(source["time_base"]) for value in source["pts"]]
    target_t = [Fraction(value)*Fraction(candidate["time_base"]) for value in candidate["pts"]]
    format_keys = ("width", "height", "rotation", "pixel_aspect", "display_matrix", "coded_crop")
    return {"same_timestamps": source_t == target_t,
            "same_dimensions_and_orientation": all(source.get(k) == candidate.get(k) for k in format_keys),
            "frame_count_source": len(source_t), "frame_count_candidate": len(target_t)}


def read_samples(video, timeline, selected):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    frames = {}
    try:
        for i in range(len(timeline["pts"])):
            ok, image = cap.read()
            if not ok or image.shape != (timeline["height"], timeline["width"], 3):
                raise ValueError(f"Original frame {i} could not be decoded at native size")
            if i in selected:
                frames[i] = image
        if cap.read()[0]:
            raise ValueError("Decoded frame count does not agree with probe")
    finally:
        cap.release()
    return frames


def contact_sheet(path, frames, timeline):
    size = (320, 180)
    board = Image.new("RGB", (size[0]*3, (size[1]+22)*((len(frames)+2)//3)), "#1e2225")
    draw = ImageDraw.Draw(board)
    for number, (i, bgr) in enumerate(frames.items()):
        x, y = number % 3 * size[0], number // 3 * (size[1]+22)
        time_s = float(Fraction(timeline["time_base"])*timeline["pts"][i])
        draw.text((x+8, y+4), f"frame {i:04d}   {time_s:.3f}s", fill="white")
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        im.thumbnail(size, Image.Resampling.LANCZOS)
        board.paste(im, (x+(size[0]-im.width)//2, y+22))
    board.save(path)


def paired_proof(args, hashes, track, original, mapping):
    proof = read_json(args.pair_manifest)
    artifacts = proof["source_artifacts"]
    if (proof["source_kind"] != "paired_synthetic_blender_render"
            or proof["rendered_video_sha256"] != sha256(original)
            or proof["shape_template_sha256"] != track["template_sha256"]
            or any(artifacts[name] != hashes[name] for name in SOURCE_FILES)
            or artifacts["reproduction/table.obj"] != hashes["furniture.obj"]
            or not mapping["same_timestamps"] or not mapping["same_dimensions_and_orientation"]):
        raise ValueError("Synthetic footage is not bound to this source and original timeline")
    if [(row["id"], row["pts"], row["time_base"]) for row in proof["frames"]] != [
        (row["id"], row["pts"], row["time_base"]) for row in track["frames"]
    ]:
        raise ValueError("Synthetic render receipt frame order disagrees with source")
    return proof


def save_pair_frames(output, proof, source_frames, target_frames, stops, track, manifest_dir):
    dest = output / "rgb"
    dest.mkdir()
    metrics = []
    for i in stops:
        row = proof["frames"][i]
        file = (manifest_dir / row["posed"]).resolve()
        if not file.is_relative_to(manifest_dir.resolve()):
            raise ValueError("Paired image must stay inside the source capture directory")
        target = target_frames[i]
        if sha256(file) != row["posed_sha256"] or not np.array_equal(read_bgr(file), target):
            raise ValueError("Rendered original and paired source PNG disagree")
        source, observed = table_mask(source_frames[i]), table_mask(target)
        common = (source & observed).sum()
        precision = float(common / observed.sum())
        recall = float(common / source.sum())
        if precision < .995 or recall < .65:
            raise ValueError(f"Visible furniture disagrees at frame {i}")
        color_difference = np.abs(source_frames[i][source & observed].astype(int)-target[source & observed].astype(int))
        if np.percentile(color_difference, 99) > 3:
            raise ValueError("Common table appearance moved outside the known paired control")
        Image.fromarray(cv2.cvtColor(target, cv2.COLOR_BGR2RGB)).save(dest / f"{track['frames'][i]['id']}.png")
        metrics.append({"source_frame_id": row["id"], "visible_table_precision": precision,
                        "table_fraction_visible_and_matched": recall})
    return dest, metrics


def overlay_fit(output, rows, rgb, observed, pose_folder):
    tiles = Image.new("RGB", (384*len(rows), 238), "#181d22")
    canvas = ImageDraw.Draw(tiles)
    with np.load(pose_folder / "coarse_geometry.npz", allow_pickle=False) as geo:
        joints = geo["joints"][JOINT_IDS]
    data = []
    bones = ((0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (0, 1), (6, 7),
             (6, 8), (8, 10), (7, 9), (9, 11))
    for i, row in enumerate(rows):
        cam = camera_from_record(row)
        points, depths = map(np.asarray, zip(*(cam.project(point) for point in joints), strict=True))
        valid = observed[2][i] & (depths > .04)
        residual = np.linalg.norm(points[valid]-observed[0][i, valid], axis=1)
        data.append({"id": cam.id, "mean_px": float(residual.mean()) if len(residual) else None,
                     "observed_points": int(valid.sum()),
                     "missing_points": [POINT_NAMES[j] for j in np.flatnonzero(~valid)],
                     "per_point_px": {POINT_NAMES[j]: float(e) for j, e in zip(np.flatnonzero(valid), residual, strict=True)}})
        with Image.open(rgb / f"{cam.id}.png") as load:
            tile = load.convert("RGB")
        draw = ImageDraw.Draw(tile)
        for a, b in bones:
            if depths[a] > .04 and depths[b] > .04:
                draw.line([tuple(points[a]), tuple(points[b])], fill="#4dfbf2", width=3)
        for j in np.flatnonzero(valid):
            u, v = observed[0][i, j]
            draw.ellipse((u-5, v-5, u+5, v+5), outline="#ffbc62", width=3)
        tiles.paste(tile.resize((384, 216), Image.Resampling.LANCZOS), (384*i, 22))
        canvas.text((384*i+6, 4), cam.id + (" — holdout" if i == 4 else " — fit"), fill="white")
    tiles.save(output / "zero_step_overlay.png")
    return data


def fit_pair(args, output, rgb, track, stops):
    rows = [track["frames"][i] for i in stops]
    if len({row["id"] for row in rows}) != 5:
        raise ValueError("Four distinct fitted views and one held out are required")
    if sha256(args.template) != track["template_sha256"]:
        raise ValueError("Paired fit template disagrees with camera provenance")
    vertices, _ = read_table_obj(args.kit / "furniture.obj")
    for row in rows:
        verify_cad_witness(row, vertices)
    detector, weights = load_detector(args.weights)
    fitted, raw = detect_observations(rows[:4], rgb, detector)
    path = save_observations(output / "fit_input", rows[:4], fitted, "DWPose", raw=raw, weights=weights)
    core = output / "zero_step"
    receipt = pose_process(args, path, core, output, "g1")
    if receipt["status"] != "fit":
        return {"status": receipt["status"], "triangulated": receipt["triangulated"]}
    holdout, raw_last = detect_observations(rows[4:], rgb, detector)
    write_json(output / "holdout_detection.json", raw_last)
    observations = tuple(np.concatenate((a, b)) for a, b in zip(fitted, holdout, strict=True))
    residuals = overlay_fit(output, rows, rgb, observations, core)
    return {"status": "fit", "triangulated": receipt["triangulated"], "zero_step_sha256": receipt["coarse_pose_sha256"],
            "fit_pixel_residual": residuals[:4], "independent_heldout": residuals[4],
            "independent_3d_metrics": {"mpjpe_mm": None, "pve_mm": None, "pelvis_error_mm": None}}


def import_video(args, argv):
    kit = read_json(args.kit / "kit.json")
    hashes = kit["files_sha256"]
    if (kit["schema"] != "azimuth-e4-kit/1"
            or set(hashes) != {*SOURCE_FILES, "furniture.obj", "PROMPT.md"}
            or any(sha256(args.kit / name) != value for name, value in hashes.items())):
        raise ValueError("E4 kit checksum failed")
    meta = None
    if args.kind == "paired_synthetic":
        if not all((args.pair_manifest, args.template, args.weights)) or args.generation_meta:
            raise ValueError("Paired replay requires its render manifest, frozen weights and template")
    else:
        if not args.generation_meta or any((args.pair_manifest, args.template, args.weights)):
            raise ValueError("Manual or stock import needs actual generation metadata")
        meta = read_json(args.generation_meta)
        if meta["source_empty_sha256"] != hashes["empty_orbit.mp4"]:
            raise ValueError("Video metadata identifies a different source empty clip")
        kind = meta["reference_kind"]
        if kind not in ("standing_scale", "prepainted_main", "none", "unknown"):
            raise ValueError("Unsupported reference source")
        if kind == "standing_scale" and meta["reference_sha256"] != hashes["scale_reference.png"]:
            raise ValueError("Standing-reference checksum failed")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    suffix = args.video.suffix.lower()
    if suffix not in (".mp4", ".mov", ".mkv", ".webm"):
        raise ValueError("Expected an original video container")
    original = output / ("original_video" + suffix)
    shutil.copyfile(args.video, original)
    original_sha = sha256(original)
    if original_sha != sha256(args.video):
        raise ValueError("Archived video differs from the input bitstream")
    empty_timeline = probe(args.kit / "empty_orbit.mp4", args.ffprobe, output, "empty_ffprobe")
    timeline = probe(original, args.ffprobe, output, "original_ffprobe")
    mapping = compare_timeline(empty_timeline, timeline)
    track = read_json(args.kit / "camera_track.json")
    paired = args.kind == "paired_synthetic"
    proof = paired_proof(args, hashes, track, original, mapping) if paired else None
    chosen = np.linspace(0, len(timeline["pts"])-1, min(len(timeline["pts"]), 12), dtype=int).tolist()
    stop_ids = track["stop_frame_ids"]
    stops = [i for i, row in enumerate(track["frames"]) if row["id"] in stop_ids]
    frames = read_samples(original, timeline, set(chosen + (stops if paired else [])))
    contact_sheet(output / "contact_sheet.jpg", {i: frames[i] for i in chosen}, timeline)
    ref_kind = meta["reference_kind"] if meta else "known_pose_blender_render"
    prompt_text = meta.get("prompt_text") if meta else None
    if prompt_text is not None and not isinstance(prompt_text, str):
        raise ValueError("Expected the actual prompt as text or null")
    receipt = {"schema_version": SCHEMA, "proposal_id": "e4_" + original_sha[:12], "source_kind": args.kind,
               "reference_kind": ref_kind, "generation_metadata": meta,
               "prompt_sha256": text_sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text else None,
               "scale_reference_effect": "not_measured", "output_video": original.name,
               "output_video_sha256": original_sha, "source_assets_sha256": hashes,
               "camera_manifest_sha256": hashes["camera_track.json"], "asset_manifest_sha256": kit["asset_manifest_sha256"],
               "original_media": timeline, "source_media": empty_timeline, "timeline_comparison": mapping,
               "alignment": "verified_authored_pair" if paired else "requires_independent_camera_registration",
               "crop_mirror_retime": "none_in_authored_pair" if paired else "unknown_from_metadata_alone",
               "human_consistency": "see_independent_fit_and_holdout" if paired else "requires_review",
               "command": reproducible("video-import", argv)}
    write_json(output / "proposal.json", receipt)
    if not paired:
        write_json(output / "e4_result.json", {"status": "requires_independent_camera_registration",
                   "zero_step": None, "mpjpe_mm": None, "pve_mm": None})
        return 0
    empty_frames = read_samples(args.kit / "empty_orbit.mp4", empty_timeline, set(stops))
    rgb, cad_checks = save_pair_frames(output, proof, empty_frames, frames, stops, track, args.pair_manifest.parent)
    fit = fit_pair(args, output, rgb, track, stops)
    write_json(output / "e4_result.json", {"status": "paired_control_complete" if fit["status"] == "fit"
               else "insufficient_pose_evidence", "source_kind": "paired_synthetic", "fit": fit,
               "furniture_alignment": cad_checks, "real_video_validated": False})
    return 0 if fit["status"] == "fit" else 1


def main(command, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    required = ("e2", "cad", "manifest", "output") if command == "video-kit" else ("kit", "video", "ffprobe", "output")
    for name in required:
        parser.add_argument("--" + name, required=True, type=path)
    if command == "video-import":
        parser.add_argument("--kind", choices=("manual", "stock", "paired_synthetic"), required=True)
        for name in ("pair-manifest", "template", "weights", "generation-meta"):
            parser.add_argument("--" + name, type=path)
    args = parser.parse_args(argv)
    cv2.setNumThreads(2)
    return (create_kit if command == "video-kit" else import_video)(args, argv)
