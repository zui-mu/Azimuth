"""Frozen thresholds and the interaction-class metrics they gate.

Every number the placement line accepts or rejects on lives here, with a
version string, so a report can state which protocol produced it. The
generator must not contain thresholds of its own.
"""

THRESHOLDS_VERSION = "placement-thresholds/1"

# Geometry tolerances, in millimetres. They mirror the existing image-line
# conventions so the two lines cannot silently disagree.
MAX_PENETRATION_MM = 0.1
MAX_GROUND_PENETRATION_MM = 0.1
CONTACT_GAP_LOW_MM = -0.1
CONTACT_GAP_HIGH_MM = 5.0
PROXIMITY_MIN_MM = 5.0
PROXIMITY_MAX_MM = 50.0
INCIDENTAL_MAX_MM = 5.0
JOINT_LIMIT_MARGIN_DEG = 5.0

# Which body regions count as a load-bearing support for each class.
# Measured on the reference seated pose: the thighs sit at +0.1 mm over the
# seat footprint while the torso posterior is still 32.7 mm above the seat box,
# so a seated load is carried by the thighs and gluteal region, not the torso.
LOAD_REGIONS = {
    "seat": ("left_thigh", "right_thigh"),
    "back": ("torso",),
    "squat": ("left_calf", "right_calf", "left_foot", "right_foot"),
}
# The seated torso can be within a few millimetres of the backrest without
# bearing weight on it, so the lean class needs its own target. The reference
# seated pose already sits 8.26 mm behind the torso's nearest point, so this is
# deliberately a hair tighter than the generic contact band.
BACK_LOAD_MAX_MM = 8.0
INCIDENTAL_REGIONS = ("left_hand", "right_hand", "left_forearm", "right_forearm")
STANDING_SUPPORT = ("left_foot", "right_foot")

# Interaction classes. `m` is the modality, `contact` names the furniture
# role the body region must meet, `posture` is the coarse posture bucket that
# must be reachable. Region roles are the vocabulary from model/chair_regions.json.
SPECS = (
    {"id": "sit_seat", "m": "load", "contact": "support", "posture": "upright",
     "required": ("left_thigh", "right_thigh"), "note": "weight on the seat surface"},
    {"id": "lean_back", "m": "load", "contact": "back", "posture": "upright",
     "required": ("torso",), "note": "torso against the backrest"},
    {"id": "squat_seat", "m": "load", "contact": "support", "posture": "squat",
     "required": ("left_foot", "right_foot"), "note": "feet on the seat"},
    {"id": "touch_back", "m": "incidental", "contact": "back", "posture": "upright",
     "required": ("left_hand", "right_hand"), "note": "hand touches, no weight"},
    {"id": "stand_beside", "m": "proximity", "contact": None, "posture": "upright",
     "required": (), "aside": True, "note": "beside the furniture, no contact"},
)


def spec_by_id(spec_id):
    for spec in SPECS:
        if spec["id"] == spec_id:
            return spec
    raise KeyError(f"unknown placement spec {spec_id!r}")
