"""Course display adapter. No scoring targets or inference implementation."""
import base64
import hashlib
import json
import re
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from azimuth.contracts import validate_case_inputs
from azimuth.presentation.scene_contract import validate_furniture
from azimuth.prediction.unified._core.contact_data import read_triplet, load_inputs
from azimuth.prediction.unified._core.triangulation import local_cameras
from azimuth.stages import load_stage
from azimuth.report import geometry_status

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "fresh_rest": ("扶手支撑", "常规坐姿与可编辑场景"),
    "fresh_lap": ("手搭大腿", "观察腕部和大腿间隙"),
    "test_high": ("高扶手椅", "高扶手与手臂接触"),
    "improve": ("精修改善", "比较搜索前后的手脚接触"),
    "switch": ("候选切换", "核对首摆和最终分支 · 本机限定"),
    "failure": ("碰撞反例", "保留几何失败与算法局限"),
}
STAGES = ("pre_selected", "post_selected_before", "post_selected")


def read(path):
    return json.loads(path.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def image(path):
    return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()


def import_input(data, parent):
    """Map uploaded bytes to fixed local names, without accepting host paths."""
    folder = parent / ('user_' + uuid.uuid4().hex)
    views = folder / 'views'
    (views / 'images').mkdir(parents=True)
    if len(data) != 7:
        raise ValueError('需要三张 PNG、cameras.json、registration.json、家具 JSON 和 OBJ')
    for name, value in data.items():
        if name in ('furniture.json', 'furniture.obj'):
            path = folder / name
        elif name in ('cameras.json', 'registration.json'):
            path = views / name
        elif re.fullmatch(r'[\w.-]{1,100}\.png', name):
            path = views / 'images' / name
        else:
            raise ValueError('文件名或类型不符合标定输入契约')
        b = base64.b64decode(value, validate=True)
        if len(b) > (5000000 if name.endswith('.png') else 512000):
            raise ValueError('输入文件过大')
        with path.open('xb') as f:
            f.write(b)
    inspect_case(views, folder / 'furniture.json')
    (folder / 'ready').touch()
    return folder.name


def inspect_case(views, cad):
    for name in ('cameras.json', 'registration.json'):
        if not (views/name).is_file():
            raise ValueError('缺少相机标定或配准文件 ' + name)
    cams = read(views/'cameras.json')
    if len(cams) != 3 or len(list((views/'images').glob('*.png'))) != 3:
        raise ValueError('需要三张标定 PNG 和三套相机参数')
    for c in cams:
        if not re.fullmatch(r'images/[\w.-]{1,100}\.png', c['image']) or not re.fullmatch(r'[\w.-]{1,100}', c['id']):
            raise ValueError('相机 ID 或图像相对路径不符合契约')
        with Image.open(views/c['image']) as im:
            if im.format != 'PNG' or im.size != (c['width'], c['height']) or max(im.size)>4096:
                raise ValueError('图像尺寸与标定不匹配，或不是 PNG')
            im.verify()
    validate_case_inputs(views, cad)
    obj = cad.with_suffix('.obj')
    desc, verts, faces, _ = validate_furniture(cad, obj)
    if desc['id'] == 'armchair_high':
        from azimuth.core.assets import asset_hash
        if (digest(obj) != asset_hash('furniture.armchair_high_mesh')
                or digest(cad) != 'b95bdcd005966dbcd7ec72eb6b01f96e9ad275db31ef320ae91bd0fea815d08e'):
            raise ValueError('armchair_high 为固定课程资产，描述与网格必须匹配原件')
    if desc.get('mesh', 'furniture.obj') != 'furniture.obj':
        raise ValueError('网格名称须为 furniture.obj')
    if not np.isfinite(verts).all() or len(verts)>65535 or np.min(faces)<0 or np.max(faces)>=len(verts):
        raise ValueError('家具网格无效或超出查看器索引范围')
    tri = read_triplet(views, cad)
    load_inputs(tri)
    for c in cams:
        if any(np.any(c.get(k,0)) for k in ('distortion','dist_coeffs','distortion_coefficients')) or c['K'][0][1]!=0:
            raise ValueError('请先去畸变并提供零斜切相机')

    local = local_cameras(tri.records, read(views/'registration.json'))
    return dict(cameras=[dict(id=c['id'], width=c['width'], height=c['height'],
                             R=c['R'].tolist(), t=c['t'].tolist(), K=c['K'],
                             rgb=image(views/c['image'])) for c in local],
                boxes=desc['collision_boxes'], furniture=desc['id'], floor=desc['floor_z'], verts=verts.tolist(),
                faces=faces.tolist(), identity=hashlib.sha256(''.join(digest(p) for p in
                [cad,obj,views/'cameras.json',views/'registration.json',*[views/c['image'] for c in cams]]).encode()).hexdigest())


def paths(key, assets, parent):
    if key in list(CASES)[:3]:
        return ROOT/'examples/cases'/key, ROOT/'examples/furniture/armchair_high/furniture.json'
    if key in CASES:
        path = (assets if key == 'switch' else ROOT)/'examples/public'/key
    elif re.fullmatch('user_[0-9a-f]{32}',key) and (parent/key/'ready').exists():
        path = parent/key
    else:
        raise ValueError('案例不存在')
    return path/'views', path/'furniture.json'


def scene(p):
    u = read(p/'run.json')
    c = u['candidate']
    dec = read(p/'decision.json')
    metrics = read(p/'metrics.json')['current_measured']
    status = geometry_status(metrics)
    if status not in ('PASS','FAIL'):
        raise ValueError('几何记录缺失或不一致：'+status)
    from .integrity import validate_arrays
    validate_arrays(p, u)
    summary = read(p/'prediction_summary.json')
    vis = read(p/'visualization/metadata.json')
    arrays = {}
    for stage in STAGES:
        z = load_stage(p,stage)
        for key, n in [('vertices',10475),('joints',55),('faces',20908)]:
            if z[key].shape != (n,3) or not np.isfinite(z[key]).all():
                raise ValueError('三维数据尺寸或数值异常')
        arrays[stage] = dict(v=z['vertices'].tolist(), j=z['joints'].tolist())
    usage = summary['model_usage']
    pictures = []
    for view in vis['cameras']:
        files = {}
        for k in ('keypoints','v1_skeleton','refined_skeleton','comparison'):
            f = (p/view['files'][k]).resolve()
            if f.parent != (p/'visualization').resolve() or f.suffix != '.png':
                raise ValueError('图像路径越界')
            files[k] = image(f)
        pictures.append(files)
    hands = usage['gate_240.pt'].get('sides',{})
    counts=dec['hand_candidate_counts']
    search={label:sum(x[k] for x in counts.values()) if counts and all(isinstance(x.get(k),int) for x in counts.values()) else None
            for label,k in [('IK','ik_trials'),('生成','geometry_candidates'),('精查','exact_checked')]}
    return dict(geometry_status=status,search=search,stages=arrays, faces=z['faces'].tolist(), candidate=c, times=u['stage_times_ms'],
                calls={k:x.get('invocation_count') for k,x in usage.items()},
                semantic={k:v.get('semantic_contact') for k,v in dec['hand_candidate_counts'].items()},
                hands={k:v.get('state') for k,v in hands.items()}, applied=dec['applied_route'],
                chosen=dec['chosen'], fallback=dec.get('fallback_reason'), motion=dec['motion'],
                px=(dec.get('visual_after') or {}).get('raw_mean_px'), refined=summary['refinement_applied'],
                geometry=metrics['refined'], checks=metrics['geometry_checks'], pictures=pictures,
                exported=(p/'blender/verification.json').exists() and read(p/'blender/verification.json')['status']=='PASS')
