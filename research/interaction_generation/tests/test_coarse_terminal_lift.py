import unittest

from interaction_generation.coarse_terminal_lift import is_eligible


class TerminalLiftTests(unittest.TestCase):
    def setUp(self):
        self.graph = [dict(body_part=f"{side}_sole", role="support", surface="bench_top")
                      for side in ("left", "right")]
        self.report = dict(cad={"status": "fail"}, self_intersection={"new_pair_count": 0},
                           ground_min_mm=420., checks=dict(support="pass", contacts="pass", naturalness="pass"))

    def test_collision_only_elevated_sole_failure_can_retry(self):
        self.assertTrue(is_eligible(self.graph, self.report))

    def test_lift_never_starts_on_floor_or_when_support_is_already_lost(self):
        floor = [self.graph[0], self.graph[1] | {"surface": "ground"}]
        self.assertFalse(is_eligible(floor, self.report))
        self.report["checks"]["support"] = "fail"
        self.assertFalse(is_eligible(self.graph, self.report))


if __name__ == "__main__":
    unittest.main()
