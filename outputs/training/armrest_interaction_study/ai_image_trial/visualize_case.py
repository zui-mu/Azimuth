"""Project predicted bodies and the registered furniture into three actual generated images."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


HERE = Path(__file__).resolve().parent
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
LEFT, RIGHT = {1, 4, 7, 10, 13, 16, 18, 20}, {2, 5, 8, 11, 14, 17, 19, 21}
CYAN, ORANGE, GREEN = (0, 219, 249), (255, 145, 36), (185, 243, 95)
LEG_IDS = {"leg_left_front": "LF", "leg_right_front": "RF",
           "leg_left_rear": "LR", "leg_right_rear": "RR"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def project(points, camera, world_from_furniture):
    local = np.asarray(points)
    world = local @ world_from_furniture[:3, :3].T + world_from_furniture[:3, 3]
    view = world @ np.asarray(camera["R"]).T + np.asarray(camera["t"])
    if not (view[:, 2] > 0).all() or np.any(camera["distortion"]):
        raise ValueError("Projection requires visible depth and undistorted cameras")
    pixels = view @ np.asarray(camera["K"]).T
    return pixels[:, :2] / pixels[:, 2:]


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def skeleton_overlay(image, uv):
    result = image.copy()
    brush = ImageDraw.Draw(result)
    points = [tuple(np.round(p).astype(int)) for p in uv]
    for i, parent in enumerate(PARENTS):
        if parent < 0:
            continue
        color = CYAN if i in LEFT else ORANGE if i in RIGHT else GREEN
        brush.line([points[parent], points[i]], fill=(22, 24, 27), width=4)
        brush.line([points[parent], points[i]], fill=color, width=2)
        x, y = points[i]
        brush.ellipse((x-2, y-2, x+2, y+2), fill=color, outline=(29, 31, 33))
    return result


def chair_outline(asset, camera, transform):
    size = camera["width"], camera["height"]
    mask = Image.new("L", size)
    brush = ImageDraw.Draw(mask)
    anchors = {}
    for box in asset["collision_boxes"]:
        low, high = np.array(box["min"]), np.array(box["max"])
        xyz = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
        uv = project(xyz, camera, transform).round().astype(int)
        faces = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
        for face in faces:
            brush.polygon([tuple(uv[i]) for i in face], fill=255)
        if box["name"] in LEG_IDS:
            tip = (low+high)/2
            tip[2] = low[2]
            anchors[LEG_IDS[box["name"]]] = project([tip], camera, transform)[0].tolist()
    interior = np.asarray(mask.filter(ImageFilter.MinFilter(3)))
    edge = Image.fromarray(np.where(np.asarray(mask)>interior, 255, 0).astype(np.uint8))
    return edge, anchors


def chair_overlay(image, contour, anchors):
    out = image.copy()
    out.paste((39, 215, 247), (0, 0, *out.size), contour)
    draw = ImageDraw.Draw(out)
    for label, (x, y) in anchors.items():
        x, y = round(x), round(y)
        draw.ellipse((x-2, y-2, x+2, y+2), fill=ORANGE, outline="black")
        draw.text((x+3, y+1), label, font=font(11), fill="white", stroke_width=1, stroke_fill="black")
    return out


def check_visible_tips(expected, observed):
    detail = {}
    for name, xy in observed.items():
        xy = np.asarray(xy, dtype=float)
        if name not in expected or xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid chair tip annotation: {name}")
        displacement = xy - expected[name]
        detail[name] = {"observed_px": xy.tolist(), "dx_dy_px": displacement.tolist(),
                        "distance_px": float(np.linalg.norm(displacement))}
    return detail


def sheet(rows, output):
    title_height = 31
    w, h = rows[0][1][0].size
    canvas = Image.new("RGB", (3*w, len(rows)*(h+title_height)), (27, 32, 39))
    drawer = ImageDraw.Draw(canvas)
    for i, (title, frames) in enumerate(rows):
        y = i*(h+title_height)
        drawer.text((10, y+3), title, font=font(18), fill="white")
        for j, frame in enumerate(frames):
            canvas.paste(frame, (j*w, y+title_height))
    canvas.save(output)


def comparison(inputs, novel_view, destination):
    # Crops apply to this display sheet only. Inference and all reprojection
    # measurements use the full-size 512 x 384 calibrated inputs.
    title = font(24)
    labels = ["Main AI view", "Auxiliary view 1", "Auxiliary view 2", "Predicted SMPL-X"]
    sources = [im.crop((130, 40, 355, 370)) for im in inputs]
    with Image.open(novel_view) as image:
        w, h = image.size
        sources.append(image.crop((int(.16*w), 0, int(.84*w), h)))
    canvas = Image.new("RGB", (4*250+5*5, 411), (30,35,42))
    drawer = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(zip(labels,sources,strict=True)):
        image.thumbnail((250,366), Image.Resampling.LANCZOS)
        left = 5+index*255
        scale = min(250/image.width,366/image.height)
        size = round(image.width*scale),round(image.height*scale)
        canvas.paste(image.resize(size,Image.Resampling.LANCZOS), (left+(250-size[0])//2, 40+(366-size[1])//2))
        drawer.text((left+4,4), label, font=title, fill="white")
    canvas.save(destination)


def run(case, empty, out, identifier, with_models):
    reg = read(case/"registration.json")
    if reg != read(empty/"registration.json"):
        raise ValueError("Mismatched empty and generated furniture registrations")
    cameras = sorted(read(case/"cameras.json"), key=lambda c:c["id"])
    if cameras != sorted(read(empty/"cameras.json"), key=lambda c:c["id"]) or len(cameras) != 3:
        raise ValueError("Expected the three actual empty-render cameras for the generated images")
    transform = np.array(reg["world_from_furniture"])
    asset = read(HERE.parent/"furniture"/reg["furniture"]/"furniture.json")
    out.mkdir(parents=True, exist_ok=True)
    mark_file = HERE / "chair_tip_marks.json"
    marks = read(mark_file).get(identifier, {}) if mark_file.is_file() else {}
    rows = {k:[] for k in ("empty", "generated", "registered_empty", "registered_generated", "baseline", "adapted")}
    evidence = {"case": identifier, "cameras": {}}
    predictions = {}
    if with_models:
        for name in ("baseline","adapted"):
            with np.load(HERE/"results"/name/identifier/"mesh.npz", allow_pickle=False) as archive:
                predictions[name] = archive["joints_m"][:len(PARENTS)]
    for cam in cameras:
        for folder, name in ((empty, "empty"), (case, "generated")):
            with Image.open(folder/cam["image"]) as frame:
                if frame.size != (cam["width"], cam["height"]):
                    raise ValueError(f"Uncalibrated image size: {folder/cam['image']}")
                rows[name].append(frame.convert("RGB"))
        contour, anchors = chair_outline(asset, cam, transform)
        for name in ("empty", "generated"):
            rows["registered_"+name].append(chair_overlay(rows[name][-1], contour, anchors))
        record = {"projected_chair_leg_base_centres_px": anchors}
        if cam["id"] in marks:
            record["visible_generated_leg_tips"] = check_visible_tips(anchors, marks[cam["id"]])
        for name, joints in predictions.items():
            uv = project(joints, cam, transform)
            record[name+"_projected_joints_px"] = uv.tolist()
            rows[name].append(skeleton_overlay(rows["generated"][-1], uv))
        evidence["cameras"][cam["id"]] = record
    sheet([("Empty chair / calibrated camera views",rows["registered_empty"]),
           ("Generated person / same registered chair outline and leg tips",rows["registered_generated"])],
          out/"chair_alignment.png")
    if with_models:
        sheet([("AI input / main view and two auxiliary views",rows["generated"]),
               ("Before AI training / projected SMPL-X / cyan left, orange right",rows["baseline"]),
               ("After AI training / projected SMPL-X / cyan left, orange right",rows["adapted"])],
              out/"pose_overlay.png")
        if (out/"novel_view.png").is_file():
            comparison(rows["generated"],out/"novel_view.png",out/"input_and_output.png")
    (out/"projections.json").write_text(json.dumps(evidence, indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("--empty", type=Path, required=True)
    parser.add_argument("--input-only", action="store_true")
    arguments = parser.parse_args()
    run(HERE/"cases"/arguments.case_id/"views", arguments.empty, HERE/"evidence"/arguments.case_id,
        arguments.case_id, not arguments.input_only)
