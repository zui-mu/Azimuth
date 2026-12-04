"""Build or verify the local L4 pose data partitions."""

import argparse
from pathlib import Path
import sys

from ..model.predict import load_asset_paths
from .inventory import build
from .prepare import prepare, verify_dataset


def main():
    if sys.argv[1:2] in (["preflight"], ["compile-l5"]) or (
            sys.argv[1:2] == ["verify"] and "--protocol" in sys.argv):
        return l5_main(sys.argv[1:])
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for command, paths in (("inventory", ("sources", "output")), ("prepare", ("inventory", "protocol", "output")),
                           ("verify", ("dataset",))):
        child = sub.add_parser(command)
        for name in (*paths, "assets"):
            child.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = root.parse_args()
    required = ("cad", "template", "track", "manifest", "blender", "detector") if args.command == "prepare" else ("cad", "template")
    assets = load_asset_paths(args.assets, required)
    if args.command == "inventory":
        build(args.sources, assets, args.output)
    elif args.command == "prepare":
        prepare(args.inventory, args.protocol, assets, args.output)
    else:
        return 0 if verify_dataset(args.dataset, assets) else 1
    return 0


def l5_main(argv):
    from ..asset_contract import sha256
    from ..assets.roundtrip import read_json, write_json
    from .l5 import make_data, resolve, verify_dataset_l5
    from .l5_preflight import run_preflight

    parser = argparse.ArgumentParser(description="Prepare or verify separately registered L5 data.")
    child = parser.add_subparsers(dest="command", required=True)
    for name, fields in (("preflight", ("protocol", "fixtures", "output")),
                         ("compile-l5", ("sources", "output")), ("verify", ("protocol", "dataset", "output"))):
        sub = child.add_parser(name)
        for field in fields:
            sub.add_argument("--" + field, required=True, type=lambda x: Path(x).resolve())
        if name == "compile-l5":
            sub.add_argument("--scope", required=True, choices=("development", "independent"))
    args = parser.parse_args(argv)
    if args.command == "preflight":
        return 0 if run_preflight(args.protocol,args.fixtures,args.output) else 1
    if args.command == "verify":
        return 0 if verify_dataset_l5(args.protocol,args.dataset,args.output) else 1
    _,_,cases = make_data(args.sources,args.output,mode=args.scope)
    conf=read_json(args.sources)
    if args.scope == "independent":
        sealed=[]
        for row in cases:
            if row["fit_status"]=="fit":
                sealed.append(dict({k:v for k,v in row.items() if k!="source_certificate"},
                                   fit_status="sealed_fit",source_certificate_status="sealed_pass"))
        write_json(args.output/"independent-seal.json",dict(schema="azimuth-l5-blind-receipt/1",
                   cases=sealed,attempted=len(cases),authority="independent_authoring_process",
                   sources_sha256=sha256(args.sources)))
    else:
        catalogue=resolve(args.sources.parent,conf["catalogue"])
        write_json(args.output/"dataset.json",dict(schema="azimuth-l5-dataset/1",
                   catalogue=str(catalogue),catalogue_sha256=sha256(catalogue),
                   public_cases=[dict(row,case_dir=row["pose_id"]) for row in cases]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
