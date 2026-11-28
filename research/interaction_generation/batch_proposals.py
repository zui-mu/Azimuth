
"""Geometry-only contact and native-seed recipes for the batch study."""

from dataclasses import dataclass, replace
from itertools import zip_longest
import math
from operator import index

import numpy as np

from .sketch import validate_sketch
from .surface_parser import BodyReference


_VIEW = "proposal_side"
_SIDE_VIEW = ((0., 1., 0.), (0., 0., -1.))
_PATCH_CATEGORY = {"seat": "sit", "bench_top": "squat", "tabletop": "stand_brace"}
_TABLE_WORDS = ("tabletop", "table_top", "desk_top", "work_surface")
_SIDES = ("left", "right")
_RANDOM_COUNT = 14


@dataclass(frozen=True)
class _Profile:
    name: str
    lean: float | None = None
    yaw: float = 0.
    contact: str = ""
    forearms: tuple[float | None, float | None] = (None, None)
    thighs: tuple[float | None, float | None] = (None, None)


# An empty directional term lets the unchanged native initializer supply its
# generic posture. Early nonzero hints are modest and use the same side view.
_SIT = (
    _Profile("balanced"),
    _Profile("back_contact", -4., contact="back"),
    _Profile("slight_forward", 8.),
    _Profile("bilateral_rail_touch", 2., contact="both_rails"),
    _Profile("left_rail_touch", 5., contact="left_rail", forearms=(None, 30.)),
    _Profile("right_rail_touch", 5., contact="right_rail", forearms=(30., None)),
    _Profile("turn_left", 4., yaw=-8.),
    _Profile("turn_right", 4., yaw=8.),
    _Profile("left_thigh_bias", 8., thighs=(82., 70.)),
    _Profile("right_thigh_bias", 8., thighs=(70., 82.)),
    _Profile("upright_forearms", 0., forearms=(33., 33.)),
    _Profile("forward_forearms", 14., forearms=(43., 43.)),
    _Profile("left_forearm_bias", 10., forearms=(47., 26.)),
    _Profile("right_forearm_bias", 10., forearms=(26., 47.)),
)
_SQUAT = (
    _Profile("balanced"),
    _Profile("centered_hinge", 24.),
    _Profile("shallower_hinge", 19.),
    _Profile("deeper_hinge", 31.),
    _Profile("turn_left", 24., yaw=-10.),
    _Profile("turn_right", 24., yaw=10.),
    _Profile("left_thigh_bias", 24., thighs=(47., 40.)),
    _Profile("right_thigh_bias", 24., thighs=(40., 47.)),
    _Profile("forward_forearms", 25., forearms=(36., 36.)),
    _Profile("left_forearm_bias", 25., forearms=(43., 20.)),
    _Profile("right_forearm_bias", 25., forearms=(20., 43.)),
    _Profile("feet_clear_floor", 22., contact="floor_clearance"),
    _Profile("turned_balance_left", 28., yaw=-7., forearms=(34., 25.)),
    _Profile("turned_balance_right", 28., yaw=7., forearms=(25., 34.)),
)
_STAND = (
    _Profile("balanced"),
    _Profile("centered_hinge", 0.),
    _Profile("higher_torso", -4.),
    _Profile("deeper_hinge", 9.),
    _Profile("left_palm_support", 2., contact="left_palm"),
    _Profile("right_palm_support", 2., contact="right_palm"),
    _Profile("turn_left", 1., yaw=-7.),
    _Profile("turn_right", 1., yaw=7.),
    _Profile("left_forearm_bias", 4., forearms=(73., 55.)),
    _Profile("right_forearm_bias", 4., forearms=(55., 73.)),
    _Profile("bilateral_forearms", 7., forearms=(67., 67.)),
    _Profile("alternate_reach_left", 6., contact="left_palm", forearms=(75., None)),
    _Profile("alternate_reach_right", 6., contact="right_palm", forearms=(None, 75.)),
    _Profile("light_hinge", -6., forearms=(53., 53.)),
)
_STYLES = {"sit": _SIT, "squat": _SQUAT, "stand_brace": _STAND}


def _native_frame(parsed):
    frame = parsed["frame"]
    basis = [frame["up"], frame["forward"], [frame["ground_m"], 0., 0.]]
    return np.allclose(basis, [[0., 0., 1.], [0., 1., 0.], [0., 0., 0.]], rtol=0., atol=1e-9)


def _wide_table(patch, body):
    return patch["span_m"][0] >= max(.95 * body.hip_width_m, 3.2 * body.palm_width_m)


def _fits(patch, category, body):
    if patch["orientation"] != "top":
        return False
    width, depth, _ = patch["span_m"]
    area = patch["effective_support_area_m2"]
    hip, palm, stature = body.hip_width_m, body.palm_width_m, body.stature_m
    if category == "sit":
        return width >= .85 * hip and depth >= .55 * hip and area >= .42 * hip**2
    if category == "squat":
        return width >= 1.08 * hip and depth >= .112 * stature and area >= .07 * stature * hip
    return min(width, depth) >= 1.6 * palm and area >= (1.6 * palm)**2


def _cue_patches(parsed, patches, cues):
    names = parsed["semantic_regions"]
    ids = dict.fromkeys(region for cue in cues for region in names.get(cue, ()))
    return [patches[key] for key in ids if key in patches and key in parsed["regions"]]


def _anchors(parsed, patches, body, structured):
    candidates = {
        "seat": _cue_patches(parsed, patches, ("seat",)),
        "bench_top": _cue_patches(parsed, patches, ("bench_top", "bench_surface")),
        "tabletop": _cue_patches(parsed, patches, _TABLE_WORDS),
    }
    result = {category: [] for category in _STYLES}
    for word, rows in candidates.items():
        category = _PATCH_CATEGORY[word]
        fit = [p for p in rows if _fits(p, category, body)]
        if category == "stand_brace" and not structured:
            fit = [p for p in fit if _wide_table(p, body)]
        result[category] = sorted(fit, key=lambda p: (-p["effective_support_area_m2"],
                                                       tuple(p["center_in_frame_m"]), p["id"]))
    return result


def _overlap(a, b, axis):
    alo, ahi = a["bounds_in_frame_m"]
    blo, bhi = b["bounds_in_frame_m"]
    return min(ahi[axis], bhi[axis]) - max(alo[axis], blo[axis])


def _seat_supports(seat, parsed, patches, body):
    """Associate parser surfaces with this seat using proximity in the fitted frame."""
    low, high = seat["bounds_in_frame_m"]
    cx, cy, z = seat["center_in_frame_m"]
    backs = _cue_patches(parsed, patches, ("backrest",))
    backs = [
        p for p in backs
        if p["orientation"] == "vertical"
        and _overlap(p, seat, 0) >= .5 * body.hip_width_m
        and low[1] - .28 * body.hip_width_m <= p["center_in_frame_m"][1] < cy
        and p["bounds_in_frame_m"][1][2] > z + .1 * body.stature_m
        and p["bounds_in_frame_m"][0][2] <= z + .55 * body.reach_m
    ]
    out = {}
    if backs:
        out["back"] = max(backs, key=lambda p: p["bounds_in_frame_m"][1][1])["id"]
    for side, edge, sign in (("left", low[0], -1.), ("right", high[0], 1.)):
        rails = _cue_patches(parsed, patches, (f"{side}_armrest",))
        rails = [
            p for p in rails
            if p["orientation"] == "top"
            and sign * (p["center_in_frame_m"][0] - cx) > .28 * body.hip_width_m
            and abs(p["center_in_frame_m"][0] - edge) <= .40 * body.hip_width_m
            and .06 * body.stature_m <= p["height_m"] - z <= .57 * body.reach_m
            and _overlap(p, seat, 1) >= body.palm_width_m
            and p["effective_support_area_m2"] >= .8 * body.palm_width_m**2
        ]
        if rails:
            out[side] = min(rails, key=lambda p: abs(p["center_in_frame_m"][0] - edge))["id"]
    return out


def _edge(part, surface, role="support"):
    return {"body_part": part, "surface": surface, "role": role}


def _contacts(category, patch, profile, supports, body, serial):
    anchor = patch["id"]
    soles = [_edge(f"{side}_sole", anchor if category == "squat" else "ground") for side in _SIDES]
    if category == "sit":
        edges = [_edge("pelvis", anchor), *soles]
        if profile.contact == "back" and "back" in supports:
            edges.append(_edge("back", supports["back"], "touch"))
        rail_sides = {
            "left_rail": ("left",), "right_rail": ("right",), "both_rails": _SIDES,
        }.get(profile.contact, ())
        edges.extend(_edge(f"{side}_palm", supports[side], "touch") for side in rail_sides if side in supports)
        return edges
    if category == "squat":
        if profile.contact == "floor_clearance":
            soles.extend(_edge(f"{side}_sole", "ground", "clearance") for side in _SIDES)
        return soles
    palms = {"left_palm": ("left",), "right_palm": ("right",)}.get(profile.contact)
    if palms is None:
        palms = _SIDES if _wide_table(patch, body) else (_SIDES[serial % 2],)
    return [*soles, *(_edge(f"{side}_palm", anchor) for side in palms)]


def _direction(segment, degrees, *, up=False):
    radians = math.radians(degrees)
    direction = [math.sin(radians), (-1. if up else 1.) * math.cos(radians)]
    return {"view_id": _VIEW, "segment": segment, "direction_xy": direction,
            "visibility": "visible", "confidence": .58}


def _directions(category, patch, body, profile):
    observations = []
    if profile.lean is not None:
        lean = profile.lean
        if category == "stand_brace":
            # Lower support points need a greater departure from the vertical.
            nominal = np.clip(17. + 30. * (.55 - patch["height_m"] / body.stature_m), 11., 29.)
            lean += float(nominal)
        observations.append(_direction("torso", lean, up=True))
    for part, values in (("forearm", profile.forearms), ("thigh", profile.thighs)):
        observations.extend(_direction(f"{side}_{part}", angle) for side,angle in zip(_SIDES,values,strict=True)
                            if angle is not None)
    return observations


def _record(category, patch, profile, serial, supports, body, rng):
    structured = rng is None
    mode = "structured" if structured else "random"
    ident = f"{mode}.{category}.{patch['id']}.{serial:02d}"
    edges = _contacts(category, patch, profile, supports, body, serial)
    visible = [{"view_id": _VIEW, "body_parts": [r["body_part"]], "surface_candidates": [r["surface"]],
                "role": r["role"], "visibility": "visible"} for r in edges]
    observations = _directions(category,patch,body,profile) if structured else []
    sketch = validate_sketch({
        "schema_version": 1, "record_kind": "image_observation", "interaction_id": ident,
        "source": "proposal",
        "views": [{"view_id": _VIEW, "image_size": [512, 384], "axes": "x_right_y_down"}],
        "hypotheses": [{"id": "proposal", "contacts": visible, "pose_observations": observations}],
    })
    row = {
        "id": ident, "category": category, "sketch": sketch, "view_axes": [list(r) for r in _SIDE_VIEW],
        "contacts": edges, "yaw_deg": profile.yaw,
        "variation": {"mode": mode, "profile": profile.name, "anchor_region": patch["id"],
                      "anchor_height_m": patch["height_m"],
                      "direction_segments": [r["segment"] for r in observations]},
    }
    if not structured:
        row["baseline"] = {"recipe": "native_seed_with_bounded_jitter",
                           "seed": int(rng.integers(0, 1 << 32))}
    return row


def _extended_profiles(category, count):
    base = _STYLES[category]
    yield from base
    # Fixed low-discrepancy soft offsets. Each suffix changes one attribute of
    # a recipe, while leaving the contact arrangement anchored to the same CAD.
    for i in range(count * 2):
        parent = base[i % len(base)]
        fraction = (i * .61803398875 + .191) % 1.
        signed = 2 * fraction - 1
        if i % 4 == 0:
            change = {"yaw": round(signed * 14., 3)}
        elif i % 4 == 1:
            lean = parent.lean if parent.lean is not None else {"sit": 6., "squat": 25., "stand_brace": 3.}[category]
            change = {"lean": round(lean + signed * 10., 3)}
        else:
            arm = i % 4 - 2
            default = {"sit": 32., "squat": 30., "stand_brace": 62.}[category]
            angles = list(parent.forearms)
            angles[arm] = round((angles[arm] if angles[arm] is not None else default) + signed * 13., 3)
            change = {"forearms": tuple(angles)}
        yield replace(parent, name=f"{parent.name}_offset_{i:03d}", **change)


def _constraint_key(row):
    observations = row["sketch"]["hypotheses"][0]["pose_observations"]
    return (tuple((edge["body_part"], edge["surface"], edge["role"]) for edge in row["contacts"]),
            row["yaw_deg"], tuple((cue["segment"], *cue["direction_xy"]) for cue in observations))


def proposals(parsed, *, structured: bool, seed: int, min_records: int = 0) -> list[dict]:
    """Return finite-contact hypotheses for a confirmed, native-frame parse.

    Top-level contacts have the native body_part/surface/role shape. The caller
    supplies anatomical samples to construct known_contacts. Nonzero yaw is a
    caller-side CAD frame transform; directions are in the resulting solver
    frame. Random records carry independent RNG seeds for the runner to jitter
    its native minimal contact initialization.
    """
    if min_records < 0:
        raise ValueError("min_records must be nonnegative.")
    if parsed["status"] != "confirmed" or not _native_frame(parsed):
        return []
    body = BodyReference(**parsed.get("body_reference", {}))
    patches = {p["id"]:p for p in parsed["patches"]}
    anchors = _anchors(parsed, patches, body, structured)
    rng = None if structured else np.random.default_rng(index(seed) % (1 << 64))
    families = []
    for category, surfaces in anchors.items():
        profiles = _extended_profiles(category, min_records) if structured else (_Profile("bilateral_seed"),) * _RANDOM_COUNT
        supports = [_seat_supports(p,parsed,patches,body) if structured and category == "sit" else {}
                    for p in surfaces]
        families.append([
            _record(category,p,profile,n,assist,body,rng)
            for n,profile in enumerate(profiles)
            for p,assist in zip(surfaces,supports,strict=True)
        ])
    rows = (row for round_rows in zip_longest(*families) for row in round_rows if row is not None)
    if not structured:
        return list(rows)
    unique = {}
    for row in rows:
        unique.setdefault(_constraint_key(row), row)
        if min_records and len(unique) == min_records:
            break
    return list(unique.values())
