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
    parser.add_argument('--asset-registry', type=Path)
    parser.add_argument('--asset-registry-sha256')
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--asset-lock', type=Path)
    parser.add_argument('--run-id')
    parser.add_argument('--project-root', type=Path)
    args = parser.parse_args(argv)

    registry_mode = args.asset_registry is not None
    if registry_mode and args.project_root is None:
        parser.error('Pass --project-root explicitly with --asset-registry')
    if registry_mode and args.asset_manifest is not None:
        parser.error('Do not combine --asset-registry with --asset-manifest')
    if registry_mode:
        raw_project = args.project_root.expanduser()
        if not raw_project.is_absolute():
            parser.error('--project-root must be an absolute path with --asset-registry')
        project_root = raw_project
        raw_destination = args.destination.expanduser()
        if not raw_destination.is_absolute():
            raw_destination = project_root / raw_destination
        output = raw_destination
        if output.exists() or not output.is_relative_to(project_root):
            parser.error('Choose a new output directory inside Azimuth')
        asset_root = args.asset_root
    else:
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
    if registry_mode:
        checks, name = run_expanded(
            args.case, output, asset_root, args.asset_manifest, asset_registry=args.asset_registry,
            project_root=project_root, source_root=args.source_root,
            expected_registry_sha256=args.asset_registry_sha256,
            asset_lock_path=args.asset_lock, run_id=args.run_id)
    else:
        checks, name = run_expanded(args.case, output, asset_root, args.asset_manifest)
    print(dict(model=name, collision_free=checks['collision_free'], seat_supported=checks['seat_supported']), flush=True)
    return 0 if checks['collision_free'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
