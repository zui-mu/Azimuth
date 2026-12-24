"""Install issued candidate files from an authorized local project. Never overwrite."""
import argparse
import shutil
import sys
from pathlib import Path

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE / "src"))
from azimuth.deployment import digest, index


def install(source, target, execute=False):
    source, target = source.resolve(), target.resolve()
    plan = []
    for row in index().values():
        src = (source / row["origin"]).resolve()
        dst = (target / row["location"]).resolve()
        if not src.is_relative_to(source) or not dst.is_relative_to(target) or src == dst:
            raise ValueError("Invalid installation boundary")
        for path in [src, dst] if dst.exists() else [src]:
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError(f"Asset identity mismatch: {path}")
        if not dst.exists():
            plan.append((src, dst))
    print(len(plan), "new files,", sum(src.stat().st_size for src, _ in plan), "bytes")
    if execute:
        for src, dst in plan:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as inp, dst.open("xb") as out:
                shutil.copyfileobj(inp, out)
            if digest(dst) != digest(src):
                raise ValueError(f"Copy verification failed: {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--target", type=Path, default=COURSE)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    install(args.source, args.target, args.execute)
