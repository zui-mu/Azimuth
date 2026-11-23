"""Resample accepted AI outputs to the calibrated camera grid and preserve the originals."""
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from PIL import Image

ROOT = Path(__file__).resolve().parent


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    jobs = json.loads((ROOT / "generation.json").read_text(encoding="utf-8"))["jobs"]
    cases = sorted({job["case"] for job in jobs})
    receipt = []
    for case in cases:
        source = ROOT / "empty" / case / "views"
        dest = ROOT / "cases" / case / "views"
        dest.mkdir(exist_ok=True, parents=True)
        cameras = json.loads((source / "cameras.json").read_text(encoding="utf-8"))
        for name in ("cameras.json", "registration.json"):
            copyfile(source / name, dest / name)
        for record in cameras:
            image_name = record["image"]
            original = ROOT / "originals" / case / Path(image_name).name
            out = dest / image_name
            out.parent.mkdir(exist_ok=True, parents=True)
            width, height = record["width"], record["height"]
            with Image.open(original) as raw:
                original_size = raw.size
                if abs((raw.width / raw.height) / (width / height) - 1) > .002:
                    raise ValueError(f"Unexpected aspect ratio, review calibration for {original}")
                raw.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(out)
            receipt.append(dict(case=case, view=record["id"], original_size=original_size,
                                input_size=[width, height], resize="whole frame, Lanczos; no crop or warp",
                                original_sha256=checksum(original), network_input_sha256=checksum(out),
                                empty_sha256=checksum(source / image_name)))
    (ROOT / "input_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(receipt)} calibrated RGB inputs across {len(cases)} groups")


if __name__ == "__main__":
    main()
