"""Independent executable entry for the R3-B standalone expanded runtime."""

import argparse
import os
from pathlib import Path

import torch


def _assert_new_package_source():
    import azimuth

    package_dir = Path(azimuth.__file__).resolve().parent
    expected = Path(__file__).resolve().parents[1]
    if package_dir != expected:
        raise RuntimeError(f"azimuth imported from unexpected package source: {package_dir}")


def main(argv=None, default_project_root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--asset-root', type=Path)
    parser.add_argument('--asset-manifest', type=Path)
    parser.add_argument('--project-root', type=Path)
    args = parser.parse_args(argv)

    base_root = args.project_root or default_project_root or Path.cwd()
    project_root = Path(base_root).resolve()
    output = args.destination.resolve()
    if output.exists() or not output.is_relative_to(project_root):
        parser.error('Choose a new output directory inside Azimuth')

    asset_root = args.asset_root
    if asset_root is None:
        env_root = os.environ.get('AZIMUTH_ASSET_ROOT')
        if not env_root:
            parser.error('Pass --asset-root or set AZIMUTH_ASSET_ROOT to the read-only asset root')
        asset_root = Path(env_root)

    _assert_new_package_source()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    from azimuth.pipeline.expanded_inference import run_expanded
    checks, name = run_expanded(args.case, output, asset_root, args.asset_manifest)
    print(dict(model=name, collision_free=checks['collision_free'], seat_supported=checks['seat_supported']), flush=True)
    return 0 if checks['collision_free'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
