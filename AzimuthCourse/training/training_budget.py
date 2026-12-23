"""Durable update accounting. One project-wide writer, one row per attempt."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from azimuth.contracts import project_root


def require_authorization():
    if os.environ.get("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING") != "1":
        raise PermissionError("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1 required")
    run = os.environ.get("AZIMUTH_COURSE_RUN_ID", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,119}", run):
        raise PermissionError("Explicit course run_id required")
    return run


class BudgetError(RuntimeError):
    pass


@contextmanager
def _writer(base):
    # A separate SQLite lock survives ledger commits and releases on process death.
    lock = base / ".course-writer.sqlite"
    ledger = base / ".course-updates.sqlite"
    if any(p.resolve() != p or p.is_symlink() for p in (lock, ledger)):
        raise PermissionError("Redirected budget path")
    with closing(sqlite3.connect(lock, timeout=0)) as mutex:
        try:
            mutex.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise BudgetError("BUDGET_BUSY") from exc
        with closing(sqlite3.connect(ledger, isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts(
                attempt_id TEXT PRIMARY KEY, run_id TEXT, authorization_id TEXT,
                model_name TEXT, protocol_sha256 TEXT, phase TEXT, max_real_updates INTEGER,
                planned INTEGER, committed_updates INTEGER, reserved_updates INTEGER,
                remaining_updates INTEGER, status TEXT)""")
            yield db


def preflight(model, protocol, output, *, digest=None):
    run = require_authorization()
    base = project_root() / "outputs" / "experiments"
    root = base / run
    auth_file = root / "authorization.json"
    if (model not in ("gate", "decoder", "local", "regression") or root.resolve() != root or auth_file.resolve() != auth_file or not auth_file.is_file()
            or not protocol or Path(protocol).resolve().parent != root
            or root not in Path(output).resolve().parents):
        raise PermissionError("Expected authorized run directory, protocol and phase output")
    auth = json.loads(auth_file.read_bytes())
    raw = Path(protocol).read_bytes()
    frozen = json.loads(raw)
    protocol_sha = sha256(raw).hexdigest()
    limit = auth.get("max_real_updates")
    aid = auth.get("authorization_id")
    if (not isinstance(aid, str) or not aid.strip() or auth.get("run_id") != run
            or auth.get("model_name") != model or type(limit) is not int or limit <= 0
            or frozen.get("status") != "FROZEN"
            or type(frozen.get("schedule", {}).get("max_real_updates")) is not int
            or frozen["schedule"]["max_real_updates"] != limit
            or protocol_sha != os.environ.get("AZIMUTH_COURSE_PROTOCOL_SHA256")
            or (digest is not None and protocol_sha != digest)):
        raise PermissionError("Training authorization or frozen budget mismatch")
    return run, base, aid, limit, protocol_sha


@contextmanager
def attempt(model, protocol, output, phase, planned, *, digest=None, required=None):
    run, base, aid, limit, protocol_sha = preflight(model, protocol, output, digest=digest)
    if phase not in ("short", "formal", "recovery") or type(planned) is not int or planned <= 0:
        raise ValueError("Invalid update plan")
    with _writer(base) as db:
        rows = db.execute("""SELECT run_id,authorization_id,model_name,max_real_updates,
                           committed_updates,reserved_updates FROM attempts
                           WHERE run_id=? OR authorization_id=?""", (run, aid)).fetchall()
        if any(row[:4] != (run, aid, model, limit) for row in rows):
            raise PermissionError("Run or authorization already bound to another budget")
        left = limit - sum(c + r for *_, c, r in rows)
        db.execute("""UPDATE attempts SET status='INTERRUPTED'
                      WHERE run_id=? AND status='RUNNING'""", (run,))
        status = ("BUDGET_EXHAUSTED" if left <= 0 else
                  "INSUFFICIENT_AUTHORIZED_BUDGET" if left < max(planned, required or 0) else "RUNNING")
        key = uuid4().hex
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,0,0,?,?)",
                   (key, run, aid, model, protocol_sha, phase, limit, planned, left, status))
        if status != "RUNNING":
            raise BudgetError(status)

        def update(optimizer):
            if require_authorization() != run:
                raise PermissionError("Authorization changed")
            result = db.execute("""UPDATE attempts SET reserved_updates=1,
                remaining_updates=remaining_updates-1 WHERE attempt_id=? AND status='RUNNING'
                AND reserved_updates=0 AND committed_updates < planned AND remaining_updates>0""", (key,))
            if result.rowcount != 1:
                raise BudgetError("BUDGET_EXHAUSTED")
            optimizer.step()
            db.execute("""UPDATE attempts SET reserved_updates=0,
                       committed_updates=committed_updates+1 WHERE attempt_id=?""", (key,))

        try:
            yield update
            if db.execute("SELECT committed_updates FROM attempts WHERE attempt_id=?", (key,)).fetchone()[0] != planned:
                raise BudgetError("INCOMPLETE_ATTEMPT")
        except BaseException:
            db.execute("UPDATE attempts SET status='FAILED' WHERE attempt_id=?", (key,))
            raise
        else:
            db.execute("UPDATE attempts SET status='UPDATES_COMPLETE' WHERE attempt_id=?", (key,))
