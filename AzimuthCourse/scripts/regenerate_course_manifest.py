import hashlib
import json
from pathlib import Path

course = Path(__file__).resolve().parents[1]
# Normalize all course text files to LF before manifest generation and Git commit.
text_suffixes = {".py", ".json", ".yaml", ".yml", ".md", ".txt", ".css", ".html", ".gitignore", ".gitattributes"}
for path in sorted((course / "src").rglob("*.py")):
    if not path.is_file() or "__pycache__" in path.parts or "results" in path.parts:
        continue
    if path.suffix in text_suffixes or path.name in (".gitignore", ".gitattributes"):
        data = path.read_bytes()
        normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if normalized != data:
            path.write_bytes(normalized)

paths = [course / "demo.py", course / "configs/deployment.json", course / "main.py", course / "configs" / "assets_manifest.json", course / "configs" / "course_candidates.json"]
paths.extend(sorted((course / "src").rglob("*.py")))
files = []
for path in paths:
    data = path.read_bytes()
    files.append({"path": path.relative_to(course).as_posix(), "bytes": len(data),
                  "sha256": hashlib.sha256(data).hexdigest()})
manifest = {
    "format_version": 1,
    "name": "Azimuth Course Unified runtime",
    "status": "FROZEN",
    "line_ending": "LF",
    "generated_by": "scripts/regenerate_course_manifest.py (not used at runtime)",
    "files": files,
    "external_neutral_template": {
        "path": "assets/human/SMPLX_NEUTRAL.npz",
        "development_path": "model/smplx/SMPLX_NEUTRAL.npz",
        "bytes": 108752058,
        "sha256": "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992",
    },
}
(course / "configs" / "unified_manifest.json").write_bytes(
    (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
print("manifest files", len(files), "bytes", sum(row["bytes"] for row in files))
