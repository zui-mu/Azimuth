import unittest

from interaction_generation.p9a_v3a_adjudicator import adjudicate, normalize_cell


SHA = "a" * 64
OTHER_SHA = "b" * 64
CASES = ("p6c/neutral", "p6c/short_slender", "set_01/neutral", "set_01/short_slender")


def row(case, *, cell=(1, 1), output="raw", protocol=SHA, joint=False, physical=None,
        seconds=120., scope="cold_blind_top1"):
    source, shape = case.split("/")
    return dict(cell=cell, output=output, protocol_sha256=protocol, source=source, shape=shape,
                scope=scope, charged_seconds=seconds, strict="pass" if joint or physical else "fail",
                strict_intent=joint, strict_joint=joint)


def gate(cell="11", protocol=SHA, replace=True):
    return dict(cell=cell, protocol_sha256=protocol, passed=replace,
                cases={key: {"removed": True, "replaced": replace} for key in CASES})


def run(*rows, lean=None, controls=()):
    return adjudicate(rows, protocol_sha256=SHA, lean=lean, control_receipts=controls)


def method(result, cell="11", output="raw"):
    return result["cells"][cell]["methods"][output]


def ladder(side, triangulated, alignment=.009):
    return dict(max_alignment_error_deg=alignment,
                real={key: dict(near_side_deg=side, triangulated_deg=triangulated)
                      for key in CASES if key.startswith("set_01/")})


class AdjudicatorTest(unittest.TestCase):
    def test_raw_and_polish_cannot_be_spliced(self):
        rows = [row(k, joint=i < 2) for i, k in enumerate(CASES)]
        rows += [row(k, output="polish", joint=i == 2) for i, k in enumerate(CASES)]
        got = run(*rows, controls=[gate()])
        self.assertEqual(method(got)["positive_joint_count"], 2)
        self.assertEqual(method(got, output="polish")["real_joint_count"], 1)
        self.assertEqual(got["main"]["evidence_route"], "not_triggered")
        self.assertEqual(got["confirmed_g1_methods"], [])

    def test_cells_cannot_be_spliced_and_main_stays_11(self):
        rows = [row(k, cell="Cell(1,1)", joint=i < 2) for i, k in enumerate(CASES)]
        rows += [row(k, cell=(1, 0), joint=i == 2) for i, k in enumerate(CASES)]
        got = run(*rows, controls=[gate("10"), gate("11")])
        self.assertEqual(got["cells"]["11"]["methods"]["raw"]["positive_joint_count"], 2)
        self.assertEqual(got["cells"]["10"]["methods"]["raw"]["real_joint_count"], 1)
        self.assertEqual(got["confirmed_g1_methods"], [])
        self.assertEqual(got["main"]["cell"], "11")

    def test_full_same_method_pass_requires_valid_same_cell_control_receipt(self):
        rows = [row(key, joint=i != 3, seconds=240.) for i, key in enumerate(CASES)]
        for receipt in ((), [gate("10")], [gate("11", OTHER_SHA)], [gate(replace=False)]):
            got = run(*rows, controls=receipt)
            self.assertEqual(method(got)["evidence_route"], "G1")
            self.assertEqual(method(got)["route"], "G1-provisional")
            self.assertEqual(got["confirmed_g1_methods"], [])
        got = run(*rows, controls=[gate()])
        self.assertEqual(method(got)["route"], "G1")
        self.assertEqual(method(got)["identity"], ("11", "raw", SHA))
        self.assertEqual(got["confirmed_g1_methods"], [("11", "raw", SHA)])
        self.assertTrue(got["p9b_frozen"])

    def test_a_required_on_budget_positive_or_real_pass_cannot_be_replaced(self):
        base = [row(key, output="polish", joint=i != 3) for i, key in enumerate(CASES)]
        for idx in (0, 2):
            with self.subTest(required_case=CASES[idx]):
                records = [dict(r, charged_seconds=240.0001) if i == idx else r
                           for i, r in enumerate(base)]
                got = run(*records, controls=[gate()])
                self.assertNotEqual(method(got, output="polish")["evidence_route"], "G1")
                self.assertFalse(method(got, output="polish")["cases"][CASES[idx]]["on_budget"])
        records = [dict(r, charged_seconds=300.) if i == 3 else r for i, r in enumerate(base)]
        self.assertEqual(method(run(*records, controls=[gate()]), output="polish")["route"], "G1")

    def test_original_info_energy_and_not_triggered_still_reachable(self):
        base = [row(k, joint=i < 2, physical=i == 2) for i, k in enumerate(CASES)]
        for evidence, expected in ((ladder(14., 12.), "G2-Info"),
                                   (ladder(15., 12.), "G2-Energy"),
                                   (ladder(14., 12., alignment=.01), "not_triggered"),
                                   (None, "not_triggered")):
            with self.subTest(expected=expected):
                self.assertEqual(method(run(*base, lean=evidence))["route"], expected)
        bad = [dict(r, strict="fail") if i == 2 else r for i, r in enumerate(base)]
        self.assertEqual(method(run(*bad, lean=ladder(14., 12.)))["route"], "not_triggered")
        self.assertEqual(method(run(*bad, lean=ladder(14., 15.)))["route"], "G2-Energy")

    def test_cross_protocol_and_non_primary_rows_cannot_fill_a_case(self):
        base = [row(key, joint=i < 2) for i, key in enumerate(CASES)]
        forged = [row(CASES[2], joint=True, protocol=OTHER_SHA)]
        forged += [row(CASES[2], joint=True, scope=label) for label in ("cold", "warm", "offline", "preservation", "existence")]
        got = run(*base, *forged, controls=[gate()])
        self.assertEqual(method(got)["real_joint_count"], 0)
        self.assertEqual(got["excluded_counts"], {"protocol_mismatch": 1, "not_cold_blind_top1": 5})

    def test_non_main_g1_is_reported_without_renaming_main(self):
        rows = [row(k, cell="10", joint=i != 3) for i, k in enumerate(CASES)]
        rows += [row(k, cell="11", joint=False) for k in CASES]
        got = run(*rows, controls=[gate("10")])
        self.assertEqual(got["main"]["route"], "G3")
        self.assertEqual(got["confirmed_g1_methods"], [("10", "raw", SHA)])
        self.assertEqual(got["cells"]["10"]["route"], "G1")

    def test_identity_validation_and_duplicate_protection(self):
        self.assertEqual(normalize_cell((1, 1)), "11")
        self.assertEqual(normalize_cell("Cell(0, 1)"), "01")
        self.assertEqual(normalize_cell("1"), "01")
        self.assertEqual(normalize_cell("11"), "11")
        self.assertEqual(normalize_cell("(1,1)+W"), "11+W")
        self.assertNotEqual(normalize_cell("11+W"), normalize_cell("11"))
        with self.assertRaises(ValueError):
            run(row(CASES[0], protocol="abcd"))
        with self.assertRaises(ValueError):
            run(row(CASES[0]), row(CASES[0]))

    def test_incomplete_panel_or_non_numeric_clock_cannot_qualify(self):
        base = [row(key, joint=i != 3) for i, key in enumerate(CASES)]
        for bad_clock in (None, True, "120", float("nan"), float("inf"), -1):
            with self.subTest(clock=bad_clock):
                rows = [dict(base[0], charged_seconds=bad_clock), *base[1:]]
                got = method(run(*rows, controls=[gate()]))
                self.assertFalse(got["cases"][CASES[0]]["on_budget"])
                self.assertEqual(got["route"], "G3")
        got = method(run(*base[:3], controls=[gate()]))
        self.assertEqual(got["route"], "not_triggered")
        self.assertEqual(got["missing_cases"], (CASES[3],))

    def test_missing_alignment_or_one_observation_cannot_prove_g2_info(self):
        rows = [row(k, joint=i < 2, physical=i == 2) for i, k in enumerate(CASES)]
        evidence = ladder(14., 12.)
        del evidence["real"][CASES[3]]["triangulated_deg"]
        self.assertEqual(method(run(*rows, lean=evidence))["route"], "not_triggered")

