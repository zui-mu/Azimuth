"""Audit the sealed checkpoints without training or changing their pose outputs."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("support_height_study")
sys.path.insert(0, str(OLD))

import training as previous
from check_output import normal_checks, swap_checks
from direct_model import digest, read
from run_diagnostics import persist


RESULTS = HERE / "results"
GROUPS = ("control", "anchor")
SPLITS = ("fixed_train", "fixed_val", "role_val")


@torch.no_grad()
def audit():
    protocol_hash = digest(RESULTS / "protocol.json")
    runtime, source, norm, _ = previous.engine()
    data, pairs = previous.prepare(runtime)
    outcomes = {}
    for seed in previous.SEEDS:
        model = previous.Pilot(runtime, source, norm, data, seed, "C")
        for group in GROUPS:
            folder = RESULTS / group / f"seed_{seed}"
            receipt_path = folder / "run.json"
            receipt = read(receipt_path)
            assert receipt["seed"] == seed and receipt["mode"] == group and receipt["protocol_sha256"] == protocol_hash
            assert receipt["parent_sha256"] == model.parent_sha
            checks = {}
            for tag, step, checkpoint_hash in (
                ("selected", receipt["selected"]["step"], receipt["selected"]["sha256"]),
                ("final", receipt["history"][-1]["step"], receipt["final_sha256"]),
            ):
                checkpoint = folder / f"{tag}.pt"
                assert digest(checkpoint) == checkpoint_hash
                assert tag != "selected" or HERE / receipt["selected"]["path"] == checkpoint
                model.head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                report_path = folder / f"{tag}.json"
                report = read(report_path)
                for split in SPLITS:
                    output = model.emit(split)
                    recorded = output.new_tensor([row["raw_69"] for row in report[split]["cases"]])
                    torch.testing.assert_close(output, recorded, rtol=0., atol=0.)
                normal = {split: normal_checks(runtime, norm, model, data[split], report[split]) for split in SPLITS}
                swap = swap_checks(runtime, norm, model, data, pairs, report["response"])
                checks[tag] = dict(step=step, normal=normal, swap=swap, checkpoint_sha256=checkpoint_hash,
                                   recorded_meshes_sha256=digest(report_path))
                focus = normal["fixed_val"]
                print(group, seed, tag, step, "normal support", focus["support_pass"], "normal joint", focus["joint"],
                      "swap support", swap["support_pass"], "responsive with support",
                      swap["support_pass_when_responsive"], "/", swap["stable_responsive_count"], flush=True)
            outcomes.setdefault(group, {})[str(seed)] = dict(run_sha256=digest(receipt_path), **checks)

    persist(RESULTS / "evaluation.json", dict(protocol_sha256=protocol_hash, modes=outcomes))
    return outcomes


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    audit()