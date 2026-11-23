"""Normalize a small BEHAVE RGB-D frame to Azimuth's furniture-local camera contract."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.nn.functional import grid_sample


ROOT = Path(__file__).resolve().parent
CALIBS = ROOT / "behave_raw" / "calibs" / "calibs"
VIEWS = (0, 1, 2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_ply(path):
    """Read the binary little-endian xyz/triangles convention used by this sample."""
    with path.open("rb") as stream:
        assert stream.readline() == b"ply\n"
        assert stream.readline().strip() == b"format binary_little_endian 1.0"
        vertex_count = face_count = None
        properties = []
        face_spec = None
        block = None
        for raw in stream:
            header = raw.decode("ascii").split()
            if header[0] == "end_header":
                break
            if header[:2] == ["element", "vertex"]:
                vertex_count = int(header[2])
                block = "vertex"
            elif header[:2] == ["element", "face"]:
                face_count = int(header[2])
                block = "face"
            elif header[0] == "property" and block == "vertex":
                properties.append((header[2], {"float": "<f4", "double": "<f8", "uchar": "u1"}[header[1]]))
            elif header[0] == "property" and block == "face":
                face_spec = header[1:]
        if not (vertex_count and face_count and face_spec[:2] == ["list", "uchar"] and face_spec[2] in ("int", "uint")):
            raise ValueError(f"Unsupported PLY layout in {path.name}")
        packed = np.fromfile(stream, dtype=np.dtype(properties), count=vertex_count)
        vertices = np.column_stack([packed[a] for a in "xyz"]).astype(np.float64)
        faces = np.fromfile(stream, dtype=np.dtype([("n", "u1"), ("v", "<u4", 3)]), count=face_count)
    if len(vertices) != vertex_count or not np.isfinite(vertices).all() or len(faces) != face_count:
        raise ValueError(f"Truncated or invalid PLY {path.name}")
    if not (faces["n"] == 3).all() or faces["v"].max() >= vertex_count:
        raise ValueError(f"Unsupported face format in {path.name}")
    return vertices, faces["v"].astype(np.int32)


def transform_fit(template, posed):
    a = template - template.mean(0)
    b = posed - posed.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    positive = np.diag([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ positive @ vt
    drift = np.linalg.norm(a @ rotation - b, axis=1)
    return rotation, float(drift.max())


def estimate_stool_frame(scan, world):
    fitted, residual = transform_fit(scan, world)
    # The stool has no designated forward surface. Use the fixed canonical scan axis.
    up, y = fitted[1], fitted[2]
    return np.stack((np.cross(y, up), y, up), axis=1), residual


def estimate_chair_frame(world, faces):
    face_mesh = world[faces]
    normals = np.cross(face_mesh[:, 1] - face_mesh[:, 0], face_mesh[:, 2] - face_mesh[:, 0])
    area = np.linalg.norm(normals, axis=1)
    valid = (area > 1e-9) & (np.abs(normals[:, 1]) > .9 * area)
    normals = normals[valid] * np.sign(-normals[valid, 1:2])
    up = normals.sum(0)
    up /= np.linalg.norm(up)
    z = world @ up
    high = world[z > z.min() + .72 * (z.max() - z.min())].mean(0)
    seat_band = world[(z > z.min() + .43 * (z.max() - z.min())) & (z < z.min() + .60 * (z.max() - z.min()))]
    y = seat_band.mean(0) - high
    y -= up * (up @ y)
    y /= np.linalg.norm(y)
    return np.stack((np.cross(y, up), y, up), axis=1)


def find_band(verts, has_back):
    z = verts[:, 2]
    low = np.quantile(z, .005)
    if has_back:
        limits = low + np.array([.35, .65]) * (np.max(z) - low)
        values = z[(z > limits[0]) & (z < limits[1])]
        hist, edges = np.histogram(values, bins=np.linspace(*limits, 31))
        seat = edges[np.argmax(hist):np.argmax(hist) + 2].mean()
        band = verts[np.abs(z - seat) < .028]
    else:
        seat = np.quantile(z, .97)
        band = verts[z > seat - .05]
    return low, seat, band


def box(name, low, high):
    if not (np.asarray(high) > np.asarray(low)).all():
        raise ValueError(f"Invalid collision box {name}")
    return dict(name=name, min=list(map(float, low)), max=list(map(float, high)))


def approximate_proxy(world, orientation, has_back, asset_id):
    raw = world @ orientation
    floor, seat, band = find_band(raw, has_back)
    lo, hi = np.quantile(band[:, :2], (.02, .98), axis=0)
    center = (lo + hi) / 2
    origin = np.array([*center, seat])
    local = raw - origin
    x, y = (hi - center)
    floor -= seat
    # Use the registered seating surface and compact obstructions. This is a proxy,
    # so the exact original registered mesh is exported and audited separately.
    parts = [box("seat", (-x,-y,-.035), (x,y,0.))]
    if has_back:
        tall = local[local[:,2] > .10]
        xl,xh = np.quantile(tall[:,0], (.03,.97))
        yl,yh = np.quantile(tall[:,1], (.08,.92))
        parts.append(box("backrest", (xl,yl,-.025), (xh,yh,np.quantile(tall[:,2],.98))))
    lower = local[(local[:,2] < -.10) & (local[:,2] > floor + .025)]
    for sx in (-1,1):
        for sy in (-1,1):
            quadrant = lower[(lower[:,0] * sx > .035) & (lower[:,1] * sy > .035)]
            if len(quadrant) > 10:
                lower_xy, upper_xy = np.quantile(quadrant[:,:2], (.08,.92),axis=0)
                parts.append(box(f"leg_{sx}_{sy}", (*lower_xy,floor), (*upper_xy,-.03)))
    asset = dict(id=asset_id, kind="bench", units="m", mesh="proxy.obj", floor_z=float(floor),
                 seat_contact={"x":[-x,x], "y":[-y,y], "z":0.}, collision_boxes=parts)
    return asset, local, orientation @ origin


def load_pose(k):
    parameters = read_json(CALIBS / "Date03" / "config" / str(k) / "config.json")
    trans = np.asarray(parameters["translation"])
    cam_to_world = np.asarray(parameters["rotation"]).reshape(3,3)
    r = cam_to_world.T
    return r, -(r @ trans)


def calibration(k):
    p = read_json(CALIBS / "intrinsics" / str(k) / "calibration.json")["color"]
    fx,fy,cx,cy,*dist = p["opencv"]
    camera = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    return camera, np.asarray(dist), (int(p["width"]), int(p["height"]))


def undistort_grid(k, output_size):
    original, dist, (w,h) = calibration(k)
    output = original.copy()
    output[0] *= output_size[0]/w
    output[1] *= output_size[1]/h
    ys,xs = np.indices(output_size[::-1],dtype=np.float64)
    x, y = (xs-output[0,2])/output[0,0], (ys-output[1,2])/output[1,1]
    k1,k2,p1,p2,k3,k4,k5,k6 = dist
    rr = x*x + y*y
    radial = (1+k1*rr+k2*rr**2+k3*rr**3)/(1+k4*rr+k5*rr**2+k6*rr**3)
    xd = x*radial + 2*p1*x*y + p2*(rr+2*x*x)
    yd = y*radial + p1*(rr+2*y*y) + 2*p2*x*y
    u = xd*original[0,0]+original[0,2]
    v = yd*original[1,1]+original[1,2]
    return output, torch.tensor(np.stack((u*2/(w-1)-1,v*2/(h-1)-1),-1),dtype=torch.float32)[None], (w,h)


def undistort(path, grid, original_size):
    with Image.open(path) as image:
        if image.size != original_size:
            raise ValueError(f"Image calibration size mismatch for {path.name}")
        data = torch.from_numpy(np.array(image.convert("RGB"))).permute(2,0,1)[None].float()
    out = grid_sample(data, grid, mode="bilinear", align_corners=True)[0].permute(1,2,0)
    return Image.fromarray(out.round().byte().numpy())


def projected_mask(vertices, faces, record):
    pos = vertices @ np.asarray(record["R"]).T + np.asarray(record["t"])
    if pos[:,2].min() <= .01:
        raise ValueError("Mesh lies outside the positive-depth part of the camera")
    uv = pos @ np.asarray(record["K"]).T
    pixels = np.rint(uv[:,:2] / uv[:,2:]).astype(int)
    image = Image.new("1", (record["width"],record["height"]))
    drawer = ImageDraw.Draw(image)
    for face in pixels[faces]:
        drawer.polygon([tuple(p) for p in face], fill=1)
    return image


def iou(p, m):
    a, b = np.asarray(p,dtype=bool), np.asarray(m,dtype=bool)
    return float((a & b).sum()/max(1, (a|b).sum()))


def blur_face(image, person_mask):
    if person_mask.getbbox() is None:
        return image.copy()
    x0,y0,x1,y1 = person_mask.getbbox()
    top = person_mask.crop((x0,y0,x1,min(y1,y0+max(18,(y1-y0)//3))))
    px0,py0,px1,py1 = top.getbbox()
    # Cover the upper body width in the presentation artifact when the two arms are raised.
    patch = (max(0,x0+px0-10),max(0,y0+py0-12),min(image.width,x0+px1+10),min(image.height,y0+py1+12))
    result = image.copy()
    result.paste(image.crop(patch).filter(ImageFilter.GaussianBlur(14)),patch)
    return result


def write_obj(path, vertices, faces):
    with path.open("w",encoding="ascii") as out:
        for x,y,z in vertices:
            out.write(f"v {x:.10f} {y:.10f} {z:.10f}\n")
        for f in faces:
            out.write("f " + " ".join(map(str,f+1)) + "\n")


def proxy_mesh(boxes):
    vertices, faces = [], []
    for part in boxes:
        x,y,z = part["min"]
        X,Y,Z = part["max"]
        offset = len(vertices)
        vertices += [(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]
        faces += [tuple(offset+j for j in side) for side in ((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))]
    return np.asarray(vertices), np.asarray(faces)


def gather(frame):
    source = ROOT / "behave_raw" / "Date03" / frame
    if not source.is_dir() or len(source.parts) != len((ROOT/"behave_raw/Date03").parts)+2:
        raise ValueError("Use a Date03 sequence and frame")
    raw_human, human_faces = read_ply(source/"person/fit02/person_fit.ply")
    chair_files = list(source.glob("*/fit01/*_fit.ply"))
    if len(chair_files) != 1:
        raise ValueError("Expected one fitted chair mesh")
    raw_chair, chair_faces = read_ply(chair_files[0])
    is_stool = "stool" in chair_files[0].name
    transform_error = None
    if is_stool:
        template, faces = read_ply(ROOT/"behave_raw/objects/objects/stool/stool_f1000.ply")
        if not np.array_equal(faces, chair_faces):
            raise ValueError("Stool fit and template do not have the same topology")
        orientation, transform_error = estimate_stool_frame(template,raw_chair)
    else:
        orientation = estimate_chair_frame(raw_chair,chair_faces)
    case_id = 'behave_' + source.parent.name + '_' + source.name.split('.')[0]
    asset, chair, origin = approximate_proxy(raw_chair, orientation, not is_stool, case_id)
    human = (raw_human - origin) @ orientation
    return source, asset, chair, chair_faces, human, human_faces, orientation, origin, transform_error


def prepare(frame):
    source, asset, chair, chair_faces, human, human_faces, orientation, origin, transform_error = gather(frame)
    dest = ROOT / "behave_cases" / asset["id"]
    case, furniture = dest/"case", dest/"furniture"
    (case/"rgb").mkdir(parents=True,exist_ok=True)
    furniture.mkdir(parents=True,exist_ok=True)
    write_obj(furniture/"raw_registered.obj",chair,chair_faces)
    write_obj(furniture/asset["mesh"],*proxy_mesh(asset["collision_boxes"]))
    write_json(furniture/"furniture.json",asset)
    np.savez_compressed(dest/"reference_meshes.npz", human=human, human_faces=human_faces, chair=chair, chair_faces=chair_faces)
    records, alignment, panels = [], [], []
    size = (512,384)
    for k in VIEWS:
        r,t = load_pose(k)
        kmat,grid,original_size = undistort_grid(k,size)
        record = dict(id=f"k{k}",image=f"rgb/k{k}.png",R=(r @ orientation).tolist(),t=(r @ origin+t).tolist(),
                      K=kmat.tolist(),distortion=[0.]*5,width=size[0],height=size[1])
        photo = undistort(source/f"k{k}.color.jpg",grid,original_size)
        photo.save(case/record["image"])
        row = {"camera":k}
        contours = []
        for name, v, f, suffix in (("human", human, human_faces,"person_mask"),
                                   ("chair",chair,chair_faces,"obj_rend_mask")):
            mask = undistort(source/f"k{k}.{suffix}.jpg",grid,original_size).convert("L").point(lambda p:p>127,mode="1")
            proj = projected_mask(v,f,record)
            row[name + "_iou"] = iou(proj,mask)
            row[name + "_mask_box"] = tuple(mask.getbbox() or ())
            row[name + "_projected_box"] = tuple(proj.getbbox() or ())
            contours.append((name,mask,proj))
        panel = blur_face(photo,contours[0][1])
        for (_,label,proj), original_color, projected_color in zip(contours,("orange","yellow"),("cyan","lime")):
            for mask,color in ((label,original_color),(proj,projected_color)):
                contour = mask.convert("L").filter(ImageFilter.FIND_EDGES)
                panel.paste(color,(0,0,*size),contour)
        panels.append(panel)
        records.append(record)
        alignment.append(row)
    panel = Image.new("RGB", (size[0]*len(panels),size[1]))
    for index, view in enumerate(panels):
        panel.paste(view,(size[0]*index,0))
    panel.save(dest/"calibration_overlay_local.png")
    write_json(case/"cameras.json",records)
    write_json(case/"registration.json",dict(furniture=asset["id"],world_from_furniture=np.eye(4).tolist()))
    write_json(dest/"alignment.json",dict(source=str(source.relative_to(ROOT)),camera_global_origin="BEHAVE k1 RGB",
       input_views=list(VIEWS),frame_quality="released registered SMPL-H and object reference, strict contact labels absent",
       floor_and_furniture="floor estimated from the lower end of stool/chair fit, registered collision proxy only",
       orientation_source="stool template axis or horizontal surfaces and chairback",
       world_from_furniture=[[*orientation[i],origin[i]] for i in range(3)]+[[0.,0.,0.,1.]],
       stool_template_alignment_max_error_mm=None if transform_error is None else 1000*transform_error,
       projected_mask_iou=alignment))
    print(dest, alignment, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", help="BEHAVE sequence/frame e.g. Date03_Sub03_chairwood_sit/t0027.000")
    args = parser.parse_args()
    if not re.fullmatch(r"Date03_Sub\d+_(?:chairwood|stool)_sit/t\d{4}\.000",args.frame):
        parser.error("Select one of the official Date03 chairwood or stool sitting frames")
    torch.set_num_threads(3)
    prepare(args.frame)
