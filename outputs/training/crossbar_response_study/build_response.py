"""Build matched, unseen crossbar interventions for the response study."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("local_contact_study")))
import build_contact as previous


def elevated_brace(asset, center, z, near):
    # Introduce heights unseen in the predecessor. Taller bed frames use the higher bar.
    shift = (0.018 if asset["kind"] == "bed" else -0.016) if near else 0.013
    return original_brace(asset, center, z + shift, near)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    original_brace = previous.brace
    previous.brace = elevated_brace
    split = "response"
    previous.SPLITS[split] = (4, 2, 1769419)
    previous.build(HERE, split, False)
    source = HERE / "references" / f"{split}.json"
    manifest = previous.furniture.read(source)
    for row in manifest["examples"]:
        row["split"] = "blind"
        row["shift"] = "combined"
    previous.furniture.write(HERE / "references" / "blind.json", manifest)

