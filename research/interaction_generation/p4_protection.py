"""Output selection for the P4 experiment, independent of search and its budget."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CertifiedCandidate:
    q: np.ndarray
    t: np.ndarray
    physical: bool
    intent: bool

    @property
    def complete(self):
        return self.physical and self.intent

    @classmethod
    def from_report(cls, q, t, report, *, intent=True):
        checks = report.get("checks", {})
        cad = report.get("cad", {})
        skin = report.get("self_intersection", {})
        physical = (
            report.get("status") == "pass"
            and all(checks.get(k) == "pass" for k in ("geometry", "contacts", "support", "naturalness"))
            and cad.get("status") == "pass"
            and all(cad.get(k) == 0 for k in ("surface_pair_count", "inside_body_vertices", "inside_cad_vertices"))
            and skin.get("status") == "pass" and skin.get("new_pair_count") == 0
        )
        q, t = np.array(q, dtype=np.float32, copy=True), np.array(t, dtype=np.float32, copy=True)
        q.flags.writeable = t.flags.writeable = False
        return cls(q, t, physical, bool(intent))


@dataclass(frozen=True)
class ProtectedResult:
    candidate: CertifiedCandidate
    terminal: CertifiedCandidate
    reason: str


def protect(candidates, *, protection):
    """Select from an already budgeted stream of independently certified poses."""
    terminal = last_valid = None
    for terminal in candidates:
        if protection and terminal.complete:
            last_valid = terminal
    if terminal is None:
        raise ValueError("A certified terminal receipt is required.")
    if terminal.complete:
        return ProtectedResult(terminal, terminal, "direct_pass")
    if last_valid is not None:
        return ProtectedResult(last_valid, terminal, "rollback_preserved")
    reason = "intent_incomplete" if terminal.physical else "failed"
    return ProtectedResult(terminal, terminal, reason)
