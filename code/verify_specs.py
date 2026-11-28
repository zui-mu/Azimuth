"""Verify Azimuth's co-located spec tree without loading model assets."""

import re
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
HEADINGS = (
    "职责（Responsibility）",
    "对外公开入口（Public Surface）",
    "依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）",
    "数据契约与不变量（Data Contract & Invariants）",
    "关键取舍与已知边界（Decisions & Known Limits）",
)
STATUSES = {"stable", "candidate", "prototype", "legacy-default"}
ID = re.compile(r"[a-z][a-z0-9_-]*(?:/[a-z0-9_-]+)*\Z")
OWNED_PATH = re.compile(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*/?\Z")
LINK = re.compile(r'''\[[^\]\n]+\]\((?:<([^>\n]+)>|([^\s)]+))(?:[ \t]+["'][^"'\n]*["'])?\)''')


def visible_files():
    """Include currently tracked files and unignored additions ready for staging."""
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    )
    return {Path(raw.decode("utf-8")) for raw in output.split(b"\0") if raw}


def read_spec(path):
    source = (ROOT / path).read_text(encoding="utf-8-sig").splitlines()
    # The repository schema accepts plain YAML scalars and an inline path list.
    # It deliberately excludes aliases, tags, and implicit non-string values.
    if len(source) > 120 or source[:1] != ["---"] or source[5:6] != ["---"]:
        raise ValueError(f"{path}: expected four YAML fields and at most 120 lines")
    fields = {}
    for line in source[1:5]:
        key, sep, value = line.partition(": ")
        if not sep or key in fields:
            raise ValueError(f"{path}: invalid or repeated YAML field")
        fields[key] = value
    if set(fields) != {"id", "parent", "status", "owns"}:
        raise ValueError(f"{path}: expected id, parent, status, owns")
    key, parent = (fields["id"], fields["parent"])
    if not ID.fullmatch(key) or (parent != "null" and not ID.fullmatch(parent)):
        raise ValueError(f"{path}: invalid id or parent")
    if fields["status"] not in STATUSES:
        raise ValueError(f"{path}: invalid status")
    items = fields["owns"]
    if not (items.startswith("[") and items.endswith("]")):
        raise ValueError(f"{path}: expected inline YAML list")
    for item in (value.strip() for value in items[1:-1].split(",")):
        target = ROOT / item
        if (not OWNED_PATH.fullmatch(item) or ".." in Path(item).parts or not target.exists()
                or not target.resolve().is_relative_to(ROOT)):
            raise ValueError(f"{path}: invalid or missing owned path {item!r}")
    headings = [line.removeprefix("## ").strip() for line in source if line.startswith("## ")]
    if tuple(headings) != HEADINGS:
        raise ValueError(f"{path}: incorrect section names or order")
    return key, None if parent == "null" else parent


def local_links(path, files):
    text = (ROOT / path).read_text(encoding="utf-8-sig")
    targets = set()
    for pair in LINK.findall(text):
        url = urlsplit(pair[0] or pair[1])
        if url.netloc or url.scheme or not url.path:
            continue
        target = (ROOT / path.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(ROOT) or target.relative_to(ROOT) not in files:
            raise ValueError(f"{path}: unavailable repository link {url.path!r}")
        targets.add(target.relative_to(ROOT))
    return targets


def main():
    files = visible_files()
    specs = {}
    for path in sorted(p for p in files if p.name == "SPEC.md"):
        key, parent = read_spec(path)
        if key in specs:
            raise ValueError(f"duplicate spec id {key!r}")
        specs[key] = path, parent
    if [(key, path) for key, (path, parent) in specs.items() if parent is None] != [
        ("azimuth", Path("SPEC.md"))
    ]:
        raise ValueError("expected the single root azimuth at SPEC.md")
    links = {key: local_links(path, files) for key, (path, _) in specs.items()}
    for key, (path, parent) in specs.items():
        if parent is None:
            continue
        if parent not in specs:
            raise ValueError(f"{path}: unknown parent {parent!r}")
        parent_path = specs[parent][0]
        if parent_path.parent not in path.parent.parents:
            raise ValueError(f"{path}: parent SPEC must be in an ancestor directory")
        if parent_path not in links[key] or path not in links[parent]:
            raise ValueError(f"{path}: missing reciprocal link with {parent_path}")
    for path in ("AGENTS.md", "ARCHITECTURE.md", "docs/ARCHITECTURE_HISTORY.md",
                 "docs/BRANCHING_AND_WORKFLOW.md", "docs/EVALUATION_SPEC.md", "docs/ROADMAP.md",
                 "docs/adr/ADR-001-mv-recon-plus-node-b-mainline.md", "research/unified_v1/README.md",
                 "research/geometry_refiner/README.md"):
        local_links(Path(path), files)
    print(f"SPEC_GRAPH_OK {len(specs)} nodes")
    for key, (path, parent) in specs.items():
        print(f"{key} <- {parent or 'root'}  {path.as_posix()}")


if __name__ == "__main__":
    main()
