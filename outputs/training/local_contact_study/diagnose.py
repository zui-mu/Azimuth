"""Substitute reference cues on validation only to locate bottlenecks."""
import torch

from local_data import HERE, PARENT, engine, historical, starts, starting_model, combine
from direct_model import read, write, project_joints, UPPER
from evidence_data import oracle
from pose_evidence import conditioned
from azimuth.training.pose_net import pack_pose
from assess_margin import evaluate, brief


def upper_reference(data):
    tokens = data.tokens.clone()
    xy, depth = project_joints(data.joints[:, UPPER], tokens[...,1170:1186])
    visible = (depth > .05) & ((xy >= 0.) & (xy <= 1.)).all(-1)
    tokens[...,1152:1164] = (xy.flatten(-2) * 2. - 1.).masked_fill(~visible.repeat_interleave(2, dim=-1), 0.)
    tokens[...,1164:1170] = visible.to(tokens.dtype)
    return type(data)(**(vars(data) | {"tokens": tokens}))


def run():
    runtime, source, norm, locator = engine()
    history = historical(runtime, locator)
    val_sources = history[-2:]
    regular = combine(*(data for data, _, _ in val_sources))
    lower = combine(*(conditioned(type(data)(**(vars(data) | {"tokens": data.tokens[..., :-30]})), oracle(crops))
                      for data, crops, _ in val_sources))
    locked = starts()
    seed = read(PARENT)["modes"]["control"]["representative"]["seed"]
    model = starting_model(source, seed, locked)
    result = {}
    for name, data in (("input", regular), ("upper_points", upper_reference(regular)),
                       ("lower_points", lower), ("both_points", upper_reference(lower))):
        record = evaluate(runtime, model, norm, data)
        result[name] = {"brief": brief(record), "all": record["all"], "contact": record["contact"]}
        print(name, result[name]["brief"], flush=True)
    with torch.no_grad():
        original = torch.cat([model(row[None]) for row in regular.tokens], dim=0)
        reference = (pack_pose(regular.q, regular.t) - norm["mean"]) / norm["scale"]
    root_z = [67]
    orient = list(range(3))
    legs = [joint * 3 + axis for joint in (1,2,4,5,7,8,10,11) for axis in range(3)]
    for name, slots in (("reference_root_height", root_z), ("reference_root_orientation", orient),
                        ("reference_legs", legs), ("reference_root_and_legs", root_z + orient + legs)):
        replaced = original.clone()
        replaced[:, slots] = reference[:, slots]
        emitted = iter(replaced)
        # evaluate calls the network once per individual sample and preserves the manifest order.
        record = evaluate(runtime, lambda batch: next(emitted)[None], norm, regular)
        result[name] = {"brief": brief(record), "all": record["all"], "contact": record["contact"]}
        print(name, result[name]["brief"], flush=True)
    write(HERE / "diagnosis.json", {"validation_count": len(regular.items), "starting_seed": seed, "results": result})


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    run()

