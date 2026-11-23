"""Load registered captures and provenance from Azimuth's direct-pose studies."""
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("support_margin_study")
sys.path.insert(0, str(PRIOR))
import margin_model as prior
from direct_model import digest, model_inputs, read
from evidence_data import BENCH, HEIGHT
from pose_evidence import archive, conditioned, load_locator

PARENT = PRIOR / "results/selection.json"
LOCATOR = prior.previous.amplitude.mix.seat.follow.EVIDENCE / "results/locator_selection.json"
MODES = ("A", "B", "C", "D")


def engine():
    parent = read(PARENT)
    assert all(digest(PRIOR / p) == stamp for p, stamp in parent["sealed"].items())
    assert digest(LOCATOR) == parent["locator_sha256"] and digest(prior.PARENT) == parent["parent_sha256"]
    runtime, source, norm = model_inputs()
    return runtime, source, norm, load_locator(read(LOCATOR))


def starts():
    group = read(PARENT)["modes"]["control"]
    return {row["seed"]: row for row in group["trials"]}, prior.sources()


def starting_model(source, seed, starting):
    return prior.checkpoint(source, starting[0][seed], starting[1])


def capture(runtime, locator, path, phase):
    evidence = prior.previous.amplitude.mix.seat.follow.evidence
    if path in evidence.SPLITS:
        return evidence.dataset(runtime, locator, path, phase)
    if path in (PRIOR, prior.previous.HERE, prior.previous.amplitude.HERE, prior.previous.amplitude.MIX,
                prior.previous.amplitude.mix.SEAT):
        from assess_margin import replay
        if phase == "blind":
            return replay(runtime, locator, path)
        return prior.previous.amplitude.capture(runtime, locator, path, phase)
    rows = read(path / "references" / f"{phase}.json")["examples"]
    evidence.SPLITS[path] = {phase: (len(rows), 6 if phase == "train" else 3)}
    try:
        return evidence.dataset(runtime, locator, path, phase)
    finally:
        del evidence.SPLITS[path]


def captures(runtime, locator, entries):
    sources = [capture(runtime, locator, root, phase) for root, phase in entries]
    return [(conditioned(data, observations["trained_locator"]), crops, observations) for data, crops, observations in sources]


def combine(*datasets):
    result = datasets[0]
    for data in datasets[1:]:
        previous = result
        result = archive.merged(previous, data)
        result = SimpleNamespace(**vars(result), neutral=previous.neutral | data.neutral,
                                 support=previous.support | data.support, receipt=previous.receipt | data.receipt)
    return result


def historical(runtime, locator):
    mixed = prior.previous.amplitude.MIX
    return captures(runtime, locator, ((BENCH, "train"), (HEIGHT, "train"), (mixed, "train"),
                                       (HEIGHT, "val"), (mixed, "val")))


def receipt_of(captures):
    return {key: stamp for _, crops, _ in captures for key, stamp in crops.receipt.items()}

