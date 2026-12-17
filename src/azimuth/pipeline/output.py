"""Write pose.npz, mesh.npz and checks.json in the historical expanded format."""

import json
import numpy as np
import torch

from azimuth.human.body import save_pose


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def export(folder, body, q, t):
    folder.mkdir(parents=True, exist_ok=True)
    q, t = torch.as_tensor(q), torch.as_tensor(t)
    vertices, joints = body(q, t)
    save_pose(folder / 'pose.npz', q.numpy(), t.numpy())
    np.savez_compressed(folder / 'mesh.npz', vertices=vertices.numpy(), faces=body.faces, joints_m=joints.numpy())
