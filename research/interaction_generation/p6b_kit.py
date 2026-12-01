"""Calibrate an empty table and generate three deterministic offline controls."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .batch_conditions import _camera, _raster, _rgb
from .boundary_funnel import decode
from .camera_registration import project
from .p4_stage2_pilot import _bound, _intent_readings, _load_scorer, _read, _sha, _write
from .p5c_batch_yield import load_body, load_cad, load_inputs
from .p5c_proposals import Slot, proposal
from .p6b_image_gate import measure


VIEWS = ('01_main', '02_aux', '03_aux')
SIZE = (768, 576)
TABLE = 'table_variant'
ACTION = 'brace_double'
REGION = 'table_top'
INTENT = 'p6b_dev_brace'


def table_inputs():
    model, items, source = load_inputs()
    row = next(r for r in items if r['id'] == TABLE)
    cad, receipt = load_cad(row)
    return model, cad, dict(model=source, cad=receipt)


def _image(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def _save(path, pixels):
    Image.fromarray(pixels).save(path)


def _rim(cad, camera):
    top = cad.triangles[list(cad.regions[REGION])].reshape(-1, 3)
    lo, hi = top.min(axis=0), top.max(axis=0)
    # The standing lane is on the -Y approach side of this registered table.
    width = hi[0]-lo[0]
    ends = [[lo[0]+.12*width, lo[1], hi[2]], [hi[0]-.12*width, lo[1], hi[2]]]
    uv, depth = project(ends, camera)
    if np.any(depth <= 0):
        raise ValueError('The registered interaction rim is not in front of the camera.')
    rim = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    a, b = np.rint(uv-.5).astype(int)
    cv2.line(rim, tuple(a), tuple(b), 1, 1)
    return rim > 0, uv


def _frames(cad):
    top = cad.triangles[list(cad.regions[REGION])].reshape(-1, 3)
    y = top[:, 1].min()
    # Framing envelope is inferred from the CAD and the intended free standing lane.
    envelope = np.r_[cad.vertices, [[-.39, y-.18, 1.82], [.39, y-.65, 0.],
                                    [-.39, y-.65, 1.82], [.39, y-.65, 1.82]]]
    offsets = ((.62, 1., .39), (-1.08, .54, .44), (.21, .93, .78))
    return _camera(envelope, np.asarray(offsets), SIZE, 47., .072)


def _body_rgb(body, vertices, face_ids, mask):
    tri = vertices[body.faces]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1.e-8)
    lighting = .46 + .54*np.abs(normals @ np.array([.34, .47, .81]))
    face_labels = body.weights.numpy().argmax(axis=1)[body.faces[:, 0]]
    colors = np.tile([220., 165., 131.], (len(tri), 1))
    colors[np.isin(face_labels, [0, 1, 2, 4, 5, 7, 8, 10, 11])] = [66, 88, 111]
    colors[np.isin(face_labels, [3, 6, 9, 13, 14, 16, 17])] = [171, 58, 75]
    layers = np.zeros((*mask.shape, 3), dtype=np.uint8)
    layers[mask] = np.rint((colors*lighting[:, None])[face_ids[mask]]).astype(np.uint8)
    return layers


def _warp(empty, uv):
    h, w = empty.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    p, q = uv[np.argsort(uv[:, 0])]
    rim_y = np.interp(xx[0], [p[0], q[0]], [p[1], q[1]]).astype(np.float32)
    vertical = np.clip(1-np.maximum(abs(yy-rim_y)-17, 0)/29, 0, 1)
    lateral = np.clip(1-np.maximum(np.maximum(p[0]-xx, xx-q[0])-1, 0)/18, 0, 1)
    source_y = np.rint(yy-14*vertical*lateral).astype(int).clip(0, h-1)
    return empty[source_y, xx.astype(int)].copy()


def load_kit(path, cad, source):
    """Resolve only whitelisted, digest-bound calibration files. RGB is separate input."""
    path = path.resolve()
    if not path.name.startswith('p6b-real-ai-dev-kit-'):
        raise ValueError('P6B requires its own development kit.')
    manifest = _read(_bound(path/'kit.lock.json', (path/'kit.lock.sha256').read_text().strip()))
    if manifest['assets'] != source or manifest['cad_sha256'] != cad.sha256:
        raise ValueError('Calibration kit is bound to another CAD or model.')
    if tuple(c['id'] for c in manifest['cameras']) != VIEWS:
        raise ValueError('Calibration view order differs.')
    for name, digest in manifest['calibrated_files'].items():
        full = (path/name).resolve()
        if not full.is_relative_to(path):
            raise ValueError('Calibration escapes its development kit.')
        _bound(full, digest)
    return manifest


def make_kit(kit, development=None):
    start = perf_counter()
    model, cad, source = table_inputs()
    kit.mkdir()
    (kit/'rgb').mkdir()
    (kit/'calibration').mkdir()
    if development:
        development.mkdir()
        (development/'rgb').mkdir()
        (development/'score-only').mkdir()
        (development/'controls').mkdir()
        body, atlas = load_body(model, 'neutral')
        q, t, graph, _, _ = proposal(body, cad, atlas, Slot(TABLE, 'neutral', ACTION, 0))
        vertices, joints = decode(body, q, t)
        scorer, _ = _load_scorer()
        # The pose is a procedural drawing source and is never persisted for runtime use.
        reference = _intent_readings(scorer, INTENT, graph, joints)
        _write(development/'score-only'/'intent.json', reference)
    calibrated, cameras, controls = {}, [], {}
    for i, (name, camera) in enumerate(zip(VIEWS, _frames(cad), strict=True)):
        k, r, translation = camera[:3]
        row = dict(id=name, width=SIZE[0], height=SIZE[1], K=k.tolist(), R=r.tolist(),
                   t=translation.tolist(), distortion=[0.]*5)
        cameras.append(row)
        fm, depth, mask = _raster(cad.vertices, cad.faces, SIZE, camera)
        rgb = _rgb(cad.vertices, cad.faces, fm, mask)
        rim, uv = _rim(cad, row)
        files = [f'calibration/{name}-empty.png', f'calibration/{name}-cad.npz',
                 f'calibration/{name}-mask.png']
        _save(kit/files[0], rgb)
        np.savez_compressed(kit/files[1], silhouette=mask, depth_camera_z_m=depth, rim=rim,
                            face_map=fm)
        _save(kit/files[2], mask.astype(np.uint8)*255)
        calibrated.update((file, _sha(kit/file)) for file in files)
        if not development:
            continue
        ids, z, human = _raster(vertices, body.faces, SIZE, camera)
        human &= ~mask | (z<depth)
        layer = _body_rgb(body, vertices, ids, human)
        composite = rgb.copy()
        composite[human] = layer[human]
        _save(development/'rgb'/f'{name}.png', composite)
        if i:
            continue
        warped = _warp(rgb, uv)
        warped[human] = layer[human]
        covered = cv2.dilate(rim.astype(np.uint8), np.ones((37,37), np.uint8)).astype(bool)
        occluded = composite.copy()
        # Use a person material from the rendered foreground as a deterministic opaque arm mask.
        occluded[covered] = np.median(layer[human], axis=0).astype(np.uint8)
        for label, pixels, person in (('normal_valid', composite, human),
                                      ('interaction_edge_warped', warped, human),
                                      ('interaction_edge_occluded', occluded, human | covered)):
            fname = development/'controls'/f'{label}.png'
            _save(fname, pixels)
            controls[label] = dict(**measure(pixels, mask, rim, person), rgb_sha256=_sha(fname),
                                   foreground_provider='procedural visible foreground control')
    _write(kit/'kit.lock.json', dict(table=TABLE, action=ACTION, cad_sha256=cad.sha256,
                                    assets=source, cameras=cameras, calibrated_files=calibrated,
                                    purpose='independent development only',
                                    renderer='calibrated original triangle CPU raster',
                                    depth='positive camera Z in metres; zero outside CAD'))
    (kit/'kit.lock.sha256').write_text(_sha(kit/'kit.lock.json')+'\n', encoding='ascii')
    (kit/'INSTRUCTIONS.md').write_text(
        '# P6B development inputs\n\nUse the three empty calibration photographs. '
        'Place the same person performing a bilateral palm brace in each view without editing the table. '
        'Keep the resolution and camera framing. Save the images as rgb/01_main.png, '
        'rgb/02_aux.png and rgb/03_aux.png. For an independent intent read, use the frozen scorer '
        'reading schema and save as intent.json before viewing any reconstruction. An absent '
        'intent is recorded as unscored.\n\n'
        'Run from the repo with its Azimuth environment and PYTHONPATH configured.\n\n'
        '```powershell\npython -B -m interaction_generation.p6b_slice run --kit "<this directory>" '
        '--output "<new p6b-table-brace-slice directory>"\n```\n', encoding='utf-8')
    if development:
        _write(development/'controls/results.json', controls)
        _write(development/'generation.json', dict(provenance='offline procedural RGB; not generated AI',
               source='fixed, uncertified analytic proposal. Only its RGB enters the run.',
               kit_sha256=_sha(kit/'kit.lock.json'), setup_wall_s=perf_counter()-start,
               rgb_sha256={name: _sha(development/'rgb'/f'{name}.png') for name in VIEWS},
               expected_control_status=dict(normal_valid='pass', interaction_edge_warped='reject',
                                            interaction_edge_occluded='insufficient_evidence')))
        return controls
