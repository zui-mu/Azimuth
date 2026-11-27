import unittest

from interaction_generation.multiview import route_observations


def contact(view, part, surface, role, visibility="visible"):
    return dict(view_id=view,body_parts=[part],surface_candidates=[surface],
                role=role,visibility=visibility)


def direction(view, segment, xy):
    return dict(view_id=view,segment=segment,direction_xy=xy,visibility="visible")


def semantic(view, part, attribute, state):
    return dict(view_id=view,segment=part,attribute=attribute,state=state,visibility="visible")


def view(name, contacts=(), poses=(), semantics=(), case="fixture"):
    return dict(schema_version=1,record_kind="image_observation",interaction_id=case,source="fixture",
                views=[dict(view_id=name,image_size=[640,480],axes="x_right_y_down")],
                hypotheses=[dict(id="observed",contacts=list(contacts),pose_observations=list(poses),
                                 limb_semantics=list(semantics))])


def conflict_fixtures():
    return {
        "contact_polarity": [
            view("front",[contact("front","right_palm","right_armrest","touch")],case="polarity"),
            view("side",[contact("side","right_palm","right_armrest","clearance")],case="polarity"),
            view("rear",[contact("rear","left_sole","ground","support"),
                         contact("rear","right_palm","right_armrest","clearance","occluded")],case="polarity"),
        ],
        "free_hand": [
            view("front",[contact("front","right_palm","right_armrest","support")],case="free"),
            view("side",semantics=[semantic("side","right_palm","usage","free")],case="free"),
            view("rear",[contact("rear","left_palm","left_thigh","touch")],case="free"),
        ],
        "different_targets_and_flexion": [
            view("front",[contact("front","right_palm","right_armrest","touch")],
                 semantics=[semantic("front","left_knee","flexion","bent")],case="posture"),
            view("side",[contact("side","right_palm","right_thigh","touch")],
                 semantics=[semantic("side","left_knee","flexion","straight")],case="posture"),
            view("rear",poses=[direction("rear","right_forearm",[0,-1])],case="posture"),
        ],
    }


class MultiviewTests(unittest.TestCase):
    def test_three_conflicts_split_with_shared_complement(self):
        expected = {"contact_polarity":{"contact_vs_clearance"},
                    "free_hand":{"free_vs_contact"},
                    "different_targets_and_flexion":{"different_contact_surfaces","limb_semantic_conflict"}}
        for name,inputs in conflict_fixtures().items():
            with self.subTest(name=name):
                routed,audit=route_observations(inputs)
                self.assertEqual(len(routed["hypotheses"]),2)
                self.assertEqual({item["kind"] for item in audit["conflicts"]},expected[name])
                views=[set(item["view_ids"]) for item in audit["branches"]]
                self.assertEqual(views,[{"front","rear"},{"rear","side"}])
                self.assertEqual(route_observations(list(reversed(inputs))),(routed,audit))

    def test_merges_complementary_and_keeps_each_pixel_vector(self):
        inputs=[view("a",[contact("a","right_palm","right_armrest","touch")],
                     [direction("a","right_forearm",[1,0])]),
                view("b",[contact("b","right_palm","right_armrest","clearance","occluded"),
                          contact("b","left_sole","ground","support")],
                     [direction("b","right_forearm",[-1,0])])]
        routed,audit=route_observations(inputs)
        self.assertEqual(len(routed["hypotheses"]),1)
        self.assertEqual(audit["conflicts"],[])
        hyp=routed["hypotheses"][0]
        self.assertEqual([item["direction_xy"] for item in hyp["pose_observations"]],[[1,0],[-1,0]])
        self.assertEqual([item["role"] for item in hyp["contacts"]],["touch","support"])

    def test_expands_ambiguous_targets_before_matching(self):
        inputs=[
            view("a",[dict(contact("a","right_palm","x","touch"),surface_candidates=["x","y"])]),
            view("b",[dict(contact("b","right_palm","y","touch"),surface_candidates=["y","z"])]),
            view("c",[dict(contact("c","right_palm","x","touch"),surface_candidates=["x","z"])]),
        ]
        routed,_=route_observations(inputs)
        self.assertEqual(len(routed["hypotheses"]),3)
        for hypothesis in routed["hypotheses"]:
            self.assertEqual(len({tuple(x["surface_candidates"]) for x in hypothesis["contacts"]}),1)

    def test_requires_views_from_same_interaction(self):
        with self.assertRaises(ValueError):
            route_observations([view("a"),view("b",case="different")])
        with self.assertRaises(ValueError):
            route_observations([view("a"),view("a")])
