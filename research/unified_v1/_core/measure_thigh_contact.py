"""Frozen inference subset of measure_thigh_contact.py."""

import numpy as np

def nearest(point, triangles):
    """Min point-to-closed-triangle distance, checking interiors and all edges."""
    a, b, c = np.moveaxis(triangles, 1, 0)
    u, v, w = (b - a, c - a, point - a)
    uv = (u * v).sum(1)
    uu = (u * u).sum(1)
    vv = (v * v).sum(1)
    wu = (w * u).sum(1)
    wv = (w * v).sum(1)
    den = uu * vv - uv * uv
    ok = den > 1e-20
    s = np.divide(vv * wu - uv * wv, den, out=np.zeros_like(den), where=ok)
    t = np.divide(uu * wv - uv * wu, den, out=np.zeros_like(den), where=ok)
    inside = ok & (s >= 0) & (t >= 0) & (s + t <= 1)
    interior = np.linalg.norm(w[inside] - s[inside, None] * u[inside] - t[inside, None] * v[inside], axis=1)
    distances = list(interior)
    for start, end in ((a, b), (b, c), (c, a)):
        line = end - start
        ll = (line * line).sum(1)
        fraction = np.clip(np.divide(((point - start) * line).sum(1), ll, out=np.zeros_like(ll), where=ll > 0), 0, 1)
        distances.append(np.linalg.norm(point - start - fraction[:, None] * line, axis=1).min())
    return float(min(distances))
