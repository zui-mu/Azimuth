"""Load the registered chair descriptor JSON without altering historical semantics."""

import json
from pathlib import Path


def load_chair(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
