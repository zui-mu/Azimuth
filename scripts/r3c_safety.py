"""Backward-compatible R3-C safety import shim over generic replay_safety.

New code should import scripts.replay_safety directly. Stage-specific prefix
whitelists are intentionally removed; only explicitly active unsealed audit
roots may contain new outputs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_safety import (  # noqa: E402,F401
    ReplaySafetyError, sha_file, is_link_like, default_protected_roots,
    validate_new_output_root, refuse_historical_audit_target, resolve_active_audit_root,
    validate_root_separation, write_new_text,
)
