
"""Geometry-only proposal policy and frozen sketch encoding tests."""

from copy import deepcopy
import unittest

import numpy as np

from interaction_generation.batch_proposals import proposals
from interaction_generation.sketch import validate_sketch
from interaction_generation.solver import resolve_observation
from interaction_generation.solver_core import PATCH_LINKS


def confirmed_surfaces():
    """Geometry facts in the parser's frame, with deliberately arbitrary patch IDs."""
    data = (
        ("source_a", "seat", "top", (-.23,-.18,.45), (.23,.23,.45)),
        ("source_b", "backrest", "vertical", (-.23,-.19,.48), (.23,-.19,.88)),
        ("source_c", "left_armrest", "top", (-.28,-.17,.65), (-.21,.18,.65)),
        ("source_d", "right_armrest", "top", (.21,-.17,.65), (.28,.18,.65)),
        ("source_e", "bench_top", "top", (-.47,1.,.42), (.47,1.37,.42)),
        ("source_f", "tabletop", "top", (-.44,2.,.96), (.44,2.58,.96)),
    )
    regions, semantic_regions, patches = {}, {}, []
    for i,(name,semantic,orientation,low,high) in enumerate(data):
        lows,highs=np.array(low),np.array(high)
        span=highs-lows
        regions[name]=[2*i,2*i+1]
        semantic_regions[semantic]=[name]
        patches.append(dict(id=name,orientation=orientation,
            height_m=float((lows[2]+highs[2])/2),center_in_frame_m=((lows+highs)/2).tolist(),
            bounds_in_frame_m=[list(low),list(high)],span_m=span.tolist(),
            normal_in_frame=[0,1,0] if orientation=="vertical" else [0,0,1],
            effective_support_area_m2=float(span[0]*span[1])))
    semantic_regions["table_top"]=["source_f"]
    return dict(status="confirmed",frame=dict(up=[0,0,1],forward=[0,1,0],ground_m=0.),
        regions=regions,semantic_regions=semantic_regions,patches=patches,
        body_reference=dict(stature_m=1.7,hip_width_m=.34,palm_width_m=.08,reach_m=.72))


class BatchProposalTests(unittest.TestCase):
    def test_can_fill_a_full_budget_without_replaying_identical_constraints(self):
        parsed = confirmed_surfaces()
        rows = proposals(parsed, structured=True, seed=1103, min_records=96)
        keys = {(str(row["contacts"]), row["yaw_deg"],
                 str(row["sketch"]["hypotheses"][0]["pose_observations"])) for row in rows}
        self.assertGreaterEqual(len(rows), 96)
        self.assertEqual(len(keys), len(rows))

    def test_geometry_categories_round_robin_and_exact_ids(self):
        parsed=confirmed_surfaces()
        rows=proposals(parsed,structured=True,seed=5)
        self.assertEqual([x["category"] for x in rows[:3]],["sit","squat","stand_brace"])
        self.assertEqual(len({row["id"] for row in rows}),len(rows))
        self.assertEqual({r["category"] for r in rows},{"sit","squat","stand_brace"})
        visible=set()
        for row in rows:
            self.assertEqual(validate_sketch(row["sketch"]),row["sketch"])
            axes=np.asarray(row["view_axes"])
            np.testing.assert_allclose(axes@axes.T,np.eye(2),atol=1e-7)
            hypothesis,=row["sketch"]["hypotheses"]
            options,errors=resolve_observation(hypothesis["contacts"],{},set(parsed["regions"]))
            self.assertFalse(errors)
            self.assertEqual(len(options),1)
            expected={(c["body_part"],c["surface"],c["role"]) for c in row["contacts"]}
            self.assertEqual(set(options[0]),expected)
            self.assertFalse({c["surface"] for c in row["contacts"]}-set(parsed["regions"])-{"ground"})
            visible.update(x["segment"] for x in hypothesis["pose_observations"])
        self.assertTrue(visible)
        self.assertFalse(visible-set(PATCH_LINKS))

    def test_structured_varies_actual_constraints_or_direction_and_yaw(self):
        data=confirmed_surfaces()
        proposals_by_seed=proposals(data,structured=True,seed=2)
        self.assertEqual(proposals_by_seed,proposals(data,structured=True,seed=2))
        self.assertEqual(data,confirmed_surfaces())
        for category in ("sit","squat","stand_brace"):
            family=[r for r in proposals_by_seed if r["category"]==category]
            self.assertGreaterEqual(len(family),12)
            self.assertEqual(family[0]["yaw_deg"],0.)
            keys={(str(r["contacts"]),str(r["sketch"]["hypotheses"][0]["pose_observations"]),r["yaw_deg"])
                  for r in family}
            self.assertGreaterEqual(len(keys),12)
            self.assertTrue(any(0<abs(r["yaw_deg"])<=15 for r in family))
        chair=[r for r in proposals_by_seed if r["category"]=="sit"]
        self.assertTrue(any(c["body_part"]=="back" for r in chair for c in r["contacts"]))
        self.assertTrue(any(c["body_part"]=="right_palm" for r in chair for c in r["contacts"]))

    def test_random_mode_is_basic_bilateral_and_seeded(self):
        data=confirmed_surfaces()
        first=proposals(data,structured=False,seed=19)
        self.assertEqual(first,proposals(data,structured=False,seed=19))
        other=proposals(data,structured=False,seed=20)
        self.assertNotEqual([r["baseline"]["seed"] for r in first],[r["baseline"]["seed"] for r in other])
        self.assertEqual([r["contacts"] for r in first],[r["contacts"] for r in other])
        for category in ("sit","squat","stand_brace"):
            family = [row for row in first if row["category"]==category]
            self.assertGreaterEqual(len(family),12)
            self.assertEqual(len({str(r["contacts"]) for r in family}),1)
            self.assertEqual(len({r["baseline"]["seed"] for r in family}),len(family))
            for row in family:
                self.assertEqual(row["yaw_deg"],0.)
                self.assertEqual(row["sketch"]["hypotheses"][0]["pose_observations"],[])
                self.assertTrue(all(r["role"]=="support" for r in row["contacts"]))
                self.assertIn("left_sole",{r["body_part"] for r in row["contacts"]})
                self.assertIn("right_sole",{r["body_part"] for r in row["contacts"]})

    def test_uncertain_and_non_native_frame_produce_no_solver_records(self):
        data=confirmed_surfaces()
        data["status"]="uncertain"
        self.assertEqual(proposals(data,structured=True,seed=1),[])
        data["status"]="confirmed"
        data["frame"]["ground_m"]=.2
        self.assertEqual(proposals(data,structured=False,seed=1),[])

    def test_finite_foot_or_palm_area_limits_claims(self):
        data=confirmed_surfaces()
        small=deepcopy(data)
        bench,table=small["patches"][-2:]
        bench["span_m"][1]=.10
        bench["bounds_in_frame_m"][1][1]=1.10
        table["span_m"][0]=.21
        table["bounds_in_frame_m"][0][0]=-.105
        table["bounds_in_frame_m"][1][0]=.105
        self.assertNotIn("squat",{x["category"] for x in proposals(small,structured=True,seed=4)})
        self.assertNotIn("stand_brace",{x["category"] for x in proposals(small,structured=False,seed=4)})
        stand=[x for x in proposals(small,structured=True,seed=4) if x["category"]=="stand_brace"]
        self.assertTrue(stand)
        self.assertTrue(all(sum(c["body_part"].endswith("_palm") for c in r["contacts"])==1 for r in stand))


if __name__=="__main__":
    unittest.main()
