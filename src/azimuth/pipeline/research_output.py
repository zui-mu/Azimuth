"""Shared project-scoped output preflight for independent research commands."""
from pathlib import Path

from azimuth.adapters.assets import resolve_project_context, resolve_project_target


def research_output(project_root, target, *, directory=False):
    """Use one fresh run per write. Never append to an existing evidence tree."""
    context = resolve_project_context(project_root)
    raw = Path(target)
    if raw.anchor and not raw.is_absolute():
        raise ValueError("Ambiguous research output path")
    path = resolve_project_target(context, raw, label="research output",
                                  must_not_exist=True, allow_missing_parent=True)
    parts = path.relative_to(context.project_root).parts
    if (parts[:2] not in (("outputs", "local_audit"), ("outputs", "runs"))
            or len(parts) not in ((3, 4) if directory else (4,))
            or any(":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
                   for part in parts)
            or (not directory and path.suffix.lower() != ".json")):
        raise ValueError("Expected fresh research output in outputs/local_audit or outputs/runs")
    for ancestor in path.parents:
        if ancestor == context.project_root:
            break
        if ancestor.exists() and not ancestor.is_dir():
            raise ValueError("Research output parent is not a directory")
    if len(parts) == 4 and path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError("Research run directory must be new or empty")
    return path
