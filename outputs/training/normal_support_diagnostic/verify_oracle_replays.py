"""Independently check the replay counts and shared-height orientation contrast."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_summary(entry, baseline):
    rows = entry["cases"]
    summary = entry["summary"]
    assert [r["id"] for r in rows] == [r["id"] for r in baseline]
    assert len(rows) == summary["count"]
    for name in ("planted", "strict", "physical", "good_action", "seat_supported", "furniture_collision", "crossbar_collision"):
        assert summary[name] == sum(r[name] for r in rows)
    assert summary["deep_floor"] == sum(r["floor_hit_mm"] > 5 for r in rows)
    assert summary["rescue"] == sum(not a["planted"] and b["planted"] for a, b in zip(baseline, rows, strict=True))
    assert summary["regression"] == sum(a["planted"] and not b["planted"] for a, b in zip(baseline, rows, strict=True))
    assert summary["reference_projection_px"] == mean(r["projection_px"] for r in rows)


def main():
    primary = read(HERE / "oracle_replay.json")
    orientation = read(HERE / "root_rotation_replay.json")
    assert primary["source_sha256"] == digest(HERE / "oracle_replay.py")
    assert orientation["source_sha256"] == digest(HERE / "root_rotation_replay.py")
    for receipt in (primary["input_sha256"], orientation["source_hashes"]):
        assert all(digest(PARENT / name) == sha for name, sha in receipt.items())
    assert primary["scene_z_slot"] == 67 and len(primary["head_slots"]) == 30
    assert primary["counts"] == {"fixed_val": 24, "role_val_only": 6}
    maximum_disagreement = 0.
    num_checkpoints = 0
    for group, runs in primary["runs"].items():
        for seed, run in runs.items():
            shelf = PARENT / ("support_anchor_study" if group == "control" else "support_vertical_study")
            folder = shelf / "results" / group / f"seed_{seed}"
            assert digest(folder / "run.json") == run["run_sha256"]
            for tag in ("selected", "final"):
                checkpoint = run[tag]
                extra = orientation["results"][group][seed][tag]
                assert digest(folder / f"{tag}.pt") == checkpoint["weights_sha256"] == extra["weights_sha256"]
                assert digest(folder / f"{tag}.json") == checkpoint["archive_sha256"]
                assert checkpoint["step"] == extra["step"]
                for cohort, metrics in checkpoint["cohorts"].items():
                    baseline = metrics["predicted"]["cases"]
                    assert len(baseline) == primary["counts"][cohort]
                    for entry in metrics.values():
                        verify_summary(entry, baseline)
                    assert all(row["strict"] for row in metrics["reference_full69"]["cases"])
                metrics = checkpoint["cohorts"]["fixed_val"]
                baseline = metrics["predicted"]["cases"]
                if [row["id"] for row in baseline] != orientation["rows"]:
                    raise ValueError("Primary and rotation study used different image rows.")
                for entry in extra["variants"].values():
                    verify_summary(entry, baseline)
                complete_head = metrics["reference_head30"]["cases"]
                fixed_xy = extra["variants"]["reference_z_rootrot_legs"]["cases"]
                for a, b in zip(complete_head, fixed_xy, strict=True):
                    assert a["id"] == b["id"] and a["planted"] == b["planted"]
                    for side, pads in a["heel_forefoot_mm"].items():
                        for part, height in pads.items():
                            difference = abs(height - b["heel_forefoot_mm"][side][part])
                            maximum_disagreement = max(maximum_disagreement, difference)
                num_checkpoints += 1
    assert num_checkpoints == 12
    assert maximum_disagreement < .001, maximum_disagreement
    print(f"PASS: {num_checkpoints} sealed checkpoints and both validation cohorts.")
    print(f"PASS: Foot-patch height difference from restoring horizontal translation alone "
          f"at most {maximum_disagreement:.9f} mm over {num_checkpoints * 24} rows.")


if __name__ == "__main__":
    main()
