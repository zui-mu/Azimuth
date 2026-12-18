"""Generic replay/output safety primitives reusable across architecture stages.

No deletion or overwrite primitives are provided. Write roots must be brand-new
exclusive directories. Stage-specific historical audit directories are protected
generically: only an active, unsealed audit root containing a stage protocol
(and no verification/handoff seal) is eligible to contain new run outputs; sealed
historical audit trees (R0-R3C and any future completed stage) are rejected
without per-stage prefix whitelists.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


class ReplaySafetyError(ValueError):
    pass


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_link_like(path):
    path = Path(path)
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            return bool(isjunction(path))
        except OSError:
            return False
    return False


def _repo_protected_dirs(source_root):
    source_root = Path(source_root).resolve()
    out = []
    for rel in ("outputs/training", "code/azimuth", "research", "model", "data", "src", "legacy",
                "docs", "configs", "tests", "scripts", "training", "experiments", "assets",
                "models", "cache"):
        p = source_root / rel
        if p.exists():
            out.append(p.resolve())
    return out


def is_sealed_audit_dir(audit_dir):
    audit_dir = Path(audit_dir)
    return any((audit_dir / name).exists() for name in ("handoff.json", "handoff.sha256", "verification.json"))


def is_active_audit_dir(audit_dir):
    audit_dir = Path(audit_dir)
    if not audit_dir.is_dir() or is_link_like(audit_dir):
        return False
    if not list(audit_dir.glob("protocol_*.json")):
        return False
    if is_sealed_audit_dir(audit_dir):
        return False
    return True


def discover_audit_roots(source_root, active_audit_root=None):
    source_root = Path(source_root).resolve()
    local = source_root / "outputs/local_audit"
    active = Path(active_audit_root).resolve() if active_audit_root else None
    roots = []
    if local.is_dir():
        for p in sorted(local.iterdir()):
            if p.is_dir() and (active is None or p.resolve() != active):
                roots.append(p.resolve())
    return roots


def default_protected_roots(source_root, active_audit_root=None):
    source_root = Path(source_root).resolve()
    roots = [source_root] + _repo_protected_dirs(source_root) + discover_audit_roots(source_root, active_audit_root)
    return roots


def resolve_active_audit_root(target_path, source_root, explicit=None):
    source_root = Path(source_root).resolve()
    local_audit = (source_root / "outputs/local_audit").resolve()
    raw = Path(target_path)
    if ".." in raw.parts:
        return None
    if not raw.is_absolute():
        raw = (Path.cwd() / raw).absolute()
    if explicit is not None:
        cand = Path(explicit).resolve()
        if not cand.is_relative_to(local_audit) or not is_active_audit_dir(cand):
            raise ReplaySafetyError(f"explicit active audit root is not an unsealed stage audit under outputs/local_audit: {cand}")
        return cand
    try:
        rel = raw.resolve(strict=False).relative_to(local_audit)
    except (ValueError, OSError):
        return None
    if not rel.parts:
        return None
    cand = (local_audit / rel.parts[0]).resolve()
    if not cand.exists():
        return None
    if not is_active_audit_dir(cand):
        raise ReplaySafetyError(f"target lies under a sealed or non-active audit directory: {cand}")
    return cand


def validate_new_output_root(target_path, source_root, protected_roots=(), *,
                             active_audit_root=None, allow_under_r3c_audit=None, label="output root"):
    source_root = Path(source_root).resolve()
    raw = Path(target_path)
    if ".." in raw.parts:
        raise ReplaySafetyError(f"{label} contains parent traversal '..': {raw}")
    if not raw.is_absolute():
        raw = (Path.cwd() / raw).absolute()
    if raw.exists() or raw.is_symlink() or is_link_like(raw):
        raise ReplaySafetyError(f"{label} already exists or is a link; refusing to reuse/delete: {raw}")
    anchor = Path(raw.anchor) if raw.anchor else Path(raw.drive + "\\") if raw.drive else Path.cwd().anchor
    cur = Path(anchor)
    parts = raw.parts[1:] if raw.anchor else raw.parts
    for idx, part in enumerate(parts):
        if idx < len(parts) - 1:
            cur = cur / part
            if not cur.exists():
                raise ReplaySafetyError(f"{label} has missing parent directory: {cur}")
            if is_link_like(cur):
                raise ReplaySafetyError(f"{label} traverses symlink/junction parent: {cur}")
    parent = raw.parent
    if not parent.is_dir():
        raise ReplaySafetyError(f"{label} parent is not an existing directory: {parent}")
    if is_link_like(parent):
        raise ReplaySafetyError(f"{label} parent is a symlink/junction: {parent}")
    resolved = parent.resolve() / raw.name
    try:
        resolved_lexical = raw.resolve(strict=False)
    except OSError as exc:
        raise ReplaySafetyError(f"{label} cannot resolve safely: {raw}: {exc}") from exc
    if os.path.normcase(str(resolved)) != os.path.normcase(str(resolved_lexical)):
        raise ReplaySafetyError(f"{label} resolution differs from lexical path (link/escape?): {raw} -> {resolved_lexical}")
    if resolved.name in ("", ".", ".."):
        raise ReplaySafetyError(f"{label} has no directory name: {raw}")
    active = resolve_active_audit_root(resolved, source_root, explicit=active_audit_root)
    external_protected = [Path(p).resolve() for p in protected_roots] if protected_roots else default_protected_roots(source_root, active)
    if source_root not in external_protected:
        external_protected = [source_root] + external_protected
    for p in external_protected:
        if p == source_root:
            continue
        if resolved == p:
            raise ReplaySafetyError(f"{label} equals protected root: {p}")
        if resolved.is_relative_to(p):
            raise ReplaySafetyError(f"{label} is inside protected root: {p}")
        if p.is_relative_to(resolved):
            raise ReplaySafetyError(f"{label} is an ancestor of protected root: {p}")
    if resolved.is_relative_to(source_root):
        if active is None or not resolved.is_relative_to(active):
            raise ReplaySafetyError(f"{label} is inside protected source root and not under an explicitly active unsealed audit root: {resolved}")
    elif active is not None:
        raise ReplaySafetyError(f"{label} active audit root does not contain target")
    return resolved


def refuse_historical_audit_target(target_path, source_root, active_audit_root=None):
    source_root = Path(source_root).resolve()
    local_audit = (source_root / "outputs/local_audit").resolve()
    resolved = Path(target_path).resolve(strict=False)
    if resolved.is_relative_to(local_audit):
        active = resolve_active_audit_root(resolved, source_root, explicit=active_audit_root)
        if active is None or not resolved.is_relative_to(active):
            raise ReplaySafetyError(f"target is inside read-only historical audit area: {resolved}")
    return True


def validate_root_separation(output_root, *, source_root, asset_root=None, input_root=None,
                             baseline_root=None, runtime_source_root=None, active_audit_root=None):
    """Reject dangerous overlap between a prospective new output root and read roots.

    The only permitted containment inside source_root/runtime_source_root is a new
    output root under an explicitly active unsealed audit root.
    """
    out = Path(output_root).resolve(strict=False)
    active = Path(active_audit_root).resolve() if active_audit_root else None
    roots = {"source_root": Path(source_root).resolve()}
    if asset_root is not None:
        roots["asset_root"] = Path(asset_root).resolve()
    if input_root is not None:
        roots["input_root"] = Path(input_root).resolve()
    if baseline_root is not None:
        roots["baseline_root"] = Path(baseline_root).resolve()
    if runtime_source_root is not None:
        roots["runtime_source_root"] = Path(runtime_source_root).resolve()
    for name, root in roots.items():
        if out == root or out.is_relative_to(root):
            if name in ("source_root", "runtime_source_root") and active is not None and out.is_relative_to(active) and active.is_relative_to(root):
                continue
            raise ReplaySafetyError(f"output root overlaps read-only {name}: {out} inside {root}")
        if root.is_relative_to(out):
            raise ReplaySafetyError(f"output root is an ancestor of read-only {name}: {out} contains {root}")
    if out == roots["source_root"]:
        raise ReplaySafetyError("output root equals source root")
    return out


def write_new_text(path, text):
    path = Path(path)
    if path.exists() or is_link_like(path):
        raise ReplaySafetyError(f"refusing to overwrite existing file: {path}")
    if not path.parent.is_dir():
        raise ReplaySafetyError(f"parent directory missing for new file: {path}")
    with open(path, "x", encoding="utf-8", newline="") as f:
        f.write(text)
    return path
