
"""Isolated checks for the web-transcript replay contracts."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from interaction_generation.contact_readout.protocol import normalize
from interaction_generation.sketch import validate_sketch
from interaction_generation.web_vlm import direction_rows, read_responses, make_sketch


class WebVlmTests(unittest.TestCase):
    def test_templates_or_unexpected_ids_fail_before_replay(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"input.json"
            for rows in ({"one":""},{"one":" "},{"two":"x"},{"one":{"text":"x"}}):
                p.write_text(json.dumps(rows),encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_responses(p,["one"])
            p.write_text('{"one":"fixture","one":"duplicate"}',encoding="utf-8")
            with self.assertRaises(ValueError):
                read_responses(p,["one"])

    def test_qualitative_directions_have_no_manual_pixel_positions(self):
        got=direction_rows({"torso":"up","left_forearm":"down_left"})
        self.assertEqual([x["segment"] for x in got],["torso","left_forearm"])
        self.assertEqual(got[0]["direction_xy"],[0.0,-1.0])
        self.assertTrue(all(math.isclose(math.hypot(*x["direction_xy"]),1.,abs_tol=1e-9) for x in got))

    def test_sketch_does_not_confuse_floor_slot_with_body_part(self):
        datum=normalize("left_sole | bench_top | contact | support | visible | fixture | floor=clearance")
        case=dict(id="test",image_size=[512,384])
        sketch=make_sketch(case,datum["final"],[])
        self.assertEqual(validate_sketch(sketch),sketch)
        active={(e["body_parts"][0],tuple(e["surface_candidates"]),e["role"])
                for e in sketch["hypotheses"][0]["contacts"] if e["role"]!="unknown"}
        self.assertEqual(active,{("left_sole",("bench_top",),"support"),("left_sole",("ground",),"clearance")})

    def test_ambiguous_relation_has_both_old_contact_branches(self):
        datum=normalize("left_palm | armrest | ambiguous | unknown | ambiguous | fixture")
        sketch=make_sketch(dict(id="test",image_size=[512,384]),datum["final"],[])
        pair={e["role"] for h in sketch["hypotheses"] for e in h["contacts"] if e["body_parts"]==["left_palm"]}
        self.assertEqual(pair,{"touch","clearance"})


if __name__=="__main__":
    unittest.main()
