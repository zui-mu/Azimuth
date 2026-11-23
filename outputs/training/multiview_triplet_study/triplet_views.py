"""Reuse sealed six-view captures for matched three-view training and checks."""
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


HERE = Path(__file__).resolve().parent
ORIGINAL = (0, 2, 4)
NARROW = (0, 1, 2)
WIDE = (1, 3, 5)
TRAIN_TRIPLETS = tuple(triplet for triplet in combinations(range(6), 3)
                       if triplet not in (NARROW, WIDE))
CAMERA_FIELDS = slice(1170, 1186)


def triplet_schedule(seed, steps):
    """Cycle through fresh seeded permutations, independent of the pose RNG."""
    if steps < 0:
        raise ValueError("The number of training steps cannot be negative.")
    generator = torch.Generator().manual_seed(seed + 589711)
    count = len(TRAIN_TRIPLETS)
    schedule = []
    for _ in range((steps + count - 1) // count):
        order = torch.randperm(count, generator=generator).tolist()
        schedule.extend(TRAIN_TRIPLETS[j] for j in order)
    return tuple(schedule[:steps])


def _capture_key(item):
    return item["row"]["id"], item["look"]


def _aligned_tokens(archive, base, select_rows):
    # Pose IDs recur under different archived appearances.
    locations = {_capture_key(item): i for i, item in enumerate(archive.items)}
    assert len(locations) == len(archive.items)
    keys = [_capture_key(item) for item in base.items]
    assert len(set(keys)) == len(keys)
    indices = [locations[key] for key in keys]
    original = select_rows(archive, dict(indices=indices, cameras=ORIGINAL))
    assert original.items == base.items
    assert original.assets == base.assets and original.support == base.support
    for name in ("q", "t", "joints", "surfaces", "groups", "tokens"):
        assert torch.equal(getattr(original, name), getattr(base, name)), name

    six_views = archive.tokens[indices]
    cameras = six_views[..., CAMERA_FIELDS]
    assert six_views.shape == (len(keys), 6, base.tokens.shape[-1])
    assert cameras.shape == (len(keys), 6, 16)
    assert torch.isfinite(six_views).all()
    assert (cameras[..., 12:14] > 0.).all()
    assert torch.equal(six_views[:, ORIGINAL], base.tokens)
    return six_views


def _with_triplet(base, six_views, triplet):
    return SimpleNamespace(**dict(vars(base), tokens=six_views[:, triplet]))


def prepare_views(runtime, base_data):
    """Return the 18 train triplets and two held triplets in their base row orders."""
    # Load the same experiment entry point as the sealed pose baseline.
    height_study = str(HERE.with_name("support_height_study"))
    if height_study not in sys.path:
        sys.path.insert(0, height_study)
    import training as prior
    from bar_data import CACHE, training_data
    from run_diagnostics import LOCK, PRIOR, select_rows

    seal = prior.read(LOCK)
    assert tuple(seal["split"]["train"]["cameras"]) == ORIGINAL
    assert prior.digest(CACHE) == seal["cache_sha256"]
    assert prior.digest(PRIOR / "prepared.json") == seal["prepared_sha256"]
    archive, _ = training_data(runtime)
    train, fixed_train = base_data["train"], base_data["fixed_train"]
    assert (len(train.items), len(fixed_train.items)) == (42, 24)
    assert [_capture_key(archive.items[i]) for i in seal["split"]["train"]["indices"]] == [
        _capture_key(item) for item in fixed_train.items]

    train_tokens = _aligned_tokens(archive, train, select_rows)
    held_tokens = _aligned_tokens(archive, fixed_train, select_rows)
    train_sets = {triplet: _with_triplet(train, train_tokens, triplet) for triplet in TRAIN_TRIPLETS}
    held_sets = {triplet: _with_triplet(fixed_train, held_tokens, triplet) for triplet in (NARROW, WIDE)}
    return train_sets, held_sets
