"""Thin compatibility wrapper for the R3-B standalone expanded runtime."""

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) in sys.path:
    sys.path.remove(str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT))


def main(argv=None):
    import azimuth

    expected = (SRC_ROOT / "azimuth").resolve()
    actual = Path(azimuth.__file__).resolve().parent
    if actual != expected:
        raise RuntimeError(f"Old azimuth package shadowing the new runtime: {actual}")
    from azimuth.cli.expanded import main as cli_main
    return cli_main(argv=argv, default_project_root=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
