"""Train three equal-shape pose heads using known support and height targets."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
LANDING = HERE.with_name("support_landing_study")
sys.path.insert(0, str(LANDING))

from train_state import (INTERVAL, LEARNING_RATE, SEEDS, STEPS, batches, engine,
                         evaluate, freeze_features, labels, make_geometry_probe, prepare, score_roles, train_loss)
from run_joint import expansion_result, stats, validation_rank
from run_diagnostics import digest_state, persist
from direct_model import decode, digest, read
from joint_loss import ContactViolations, reduce_violations
from azimuth.training.pose_net import pack_pose
from foot_heights import FootPads, floor_heights
from height_head import HeightPoseHead, conditioning
from interventions import pair_penalty, response_metrics

RESULTS = HERE / "results"
PROTOCOL = RESULTS / "protocol.json"
MODES = ("A", "B", "C")
RESPONSE_WEIGHT = .60
CONTACT_WEIGHT = .20
SIDE_MAP = torch.tensor([[True, True, False, False], [False, False, True, True]])


class Pilot:
    def __init__(self, runtime, source, norm, data, seed, mode):
        torch.manual_seed(seed)
        self.data = data
        self.norm = norm
        self.mode = mode
        self.pads = FootPads(runtime.body)
        geometry, self.parent_sha = make_geometry_probe(runtime, source, norm, seed, "base")
        self.indices = geometry.previous.indices
        self.cache = {name: freeze_features(geometry, subset) for name, subset in data.items()}
        old_head = geometry.head
        self.head = HeightPoseHead(self.cache["train"][1].shape[1], old_head.normalizer.normalized_shape[0],
                                   len(self.indices))
        self.head.normalize.load_state_dict(old_head.normalizer.state_dict())
        self.head.encode[0].load_state_dict(old_head.predict[0].state_dict())
        self.support = {name: labels(subset) for name, subset in data.items()}
        self.floor = {name: floor_heights(subset) for name, subset in data.items()}
        self.right = {name: torch.tensor([item["row"]["action"] == "right" for item in subset.items])
                      for name, subset in data.items()}
        with torch.no_grad():
            self.refs = {name: self.pads(subset.q, subset.t) for name, subset in data.items()}
            self.ref_heights = {name: points[..., 2] - self.floor[name][:, None]
                                for name, points in self.refs.items()}
            self.base_heights = {}
            for name, (raw, _) in self.cache.items():
                self.base_heights[name] = self.skin(raw)[..., 2] - self.floor[name][:, None]
            torch.testing.assert_close(self.emit("train"), self.cache["train"][0], atol=0., rtol=0.)

    def decode(self, values):
        q, t, _ = decode(lambda _: values, None, self.norm)
        return q, t

    def skin(self, values):
        return self.pads(*self.decode(values))

    def emit(self, name, ids=slice(None), targets=None, *, support=None, height=None, valid=None):
        raw, features = self.cache[name]
        targets = ids if targets is None else targets
        role = self.support[name][targets] if support is None else support
        desired = self.ref_heights[name][targets] if height is None else height
        goal = conditioning(role, self.base_heights[name][ids], desired, use_height=self.mode != "A", valid=valid)
        return raw[ids].index_add(1, self.indices, self.head(features[ids], goal))

    def swap_cost(self, batch, native, contact):
        midpoint = len(batch) // 2
        indices = torch.tensor([midpoint - 1, len(batch) - 1])
        original = batch[indices]
        target = original.flip(0)
        swapped = self.emit("train", original, target)
        q, t = self.decode(swapped)
        reference = self.refs["train"]
        right = self.right["train"][original[-1]].expand(len(original))
        movement = pair_penalty(self.skin(native[indices].detach()), self.pads(q,t),
                                reference[original], reference[target], right)
        geometry = reduce_violations(contact(q,t,target), contact.active_mask(target), "mean")
        return RESPONSE_WEIGHT * movement + CONTACT_WEIGHT * geometry

    @torch.no_grad()
    def response(self, pairs):
        name = "role_val"
        a, b = pairs.unbind(1)
        right = self.right[name][b]
        baseline = self.skin(self.emit(name, a))
        replaced = self.skin(self.emit(name, a, b))
        ref = self.refs[name]
        result = response_metrics(baseline, replaced, ref[a], ref[b], right)
        select = SIDE_MAP[right.long()]
        changed_reference = (ref[b] - ref[a])[select].reshape(len(a),2,3)
        change = replaced - baseline
        changed = change[select].reshape(len(a), 2, 3)
        fixed = change[~select].reshape(len(a), 2, 3)
        ratios = (changed * changed_reference).sum((1,2)) / changed_reference.square().sum((1,2)).clamp_min(1e-12)
        safe = fixed.norm(dim=2).mean(dim=1) <= .005
        enough = changed_reference.norm(dim=2).mean(dim=1) > .010
        result["passes_with_fixed"] = int((enough & (ratios >= .5) & safe).sum())
        higher = self.ref_heights[name][b] + .020 * select
        original_lift = self.skin(self.emit(name, b))
        increased = self.skin(self.emit(name, b, height=higher))
        dz = (increased[...,2] - original_lift[...,2])[select].reshape(len(b),2).mean(dim=1)
        result["height_only_20mm"] = dict(mean_change_mm=float(dz.mean()*1000),
                                           positive_5mm=int((dz > .005).sum()),
                                           cases_mm=(dz*1000).tolist())
        return result


def manifest():
    from train_state import ROLE_FILE, LOCK, CACHE
    paths = [ROLE_FILE, LOCK, CACHE, HERE/"plan.md", HERE/"training.py", HERE/"height_head.py",
             HERE/"interventions.py", HERE/"foot_heights.py", LANDING/"train_state.py",
             HERE.with_name("crossbar_diagnostic_study")/"run_diagnostics.py",
             HERE.with_name("crossbar_diagnostic_study")/"geometry_probe.py",
             HERE.with_name("joint_contact_study")/"joint_loss.py"]
    return {path.relative_to(HERE.parent).as_posix(): digest(path) for path in paths}


def lock():
    assert not PROTOCOL.exists()
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    model = Pilot(runtime, source, norm, data, SEEDS[0], "A")
    assert all(pads.shape[-2:] == (4, 3) and torch.isfinite(pads).all() for pads in model.refs.values())
    ref = (pack_pose(data["fixed_val"].q,data["fixed_val"].t) - norm["mean"])/norm["scale"]
    reference_stats = stats(evaluate(runtime,norm,data["fixed_val"],ref))
    assert reference_stats["pair_joint"] == 8 and reference_stats["joint"] == 24
    a,b = pairs["role_val"].unbind(1)
    d = model.refs["role_val"][b] - model.refs["role_val"][a]
    changed = SIDE_MAP[model.right["role_val"][b].long()]
    selected = d[changed].view(len(a),2,3).norm(dim=2).mean(dim=1)
    assert (selected > .010).all()
    record = dict(hashes=manifest(), seeds=SEEDS, modes=MODES, steps=STEPS, lr=LEARNING_RATE,
                  sampling={k:len(v) for k,v in pairs.items()},
                  rows={name:[x["row"]["id"] for x in group.items] for name,group in data.items()},
                  known_reference=reference_stats, role_reference_changed_mm=(1000*selected).tolist(),
                  response_weight=RESPONSE_WEIGHT, contact_weight=CONTACT_WEIGHT)
    persist(PROTOCOL, record)
    print("locked", digest(PROTOCOL), "reference", reference_stats, "role target range mm",
          float(selected.min()*1000), float(selected.max()*1000), flush=True)


@torch.no_grad()
def measures(runtime, norm, model, data, pairs):
    normal = {name:evaluate(runtime,norm,data[name],model.emit(name)) for name in ("fixed_train", "fixed_val")}
    group = data["role_val"]
    raw = model.emit("role_val")
    role = score_roles(runtime,norm,group,raw,None,pairs["role_val"],"A")
    return dict(**normal, role_val=role, response=model.response(pairs["role_val"]))


def trial(runtime, source, norm, data, pairs, seed, mode):
    model = Pilot(runtime, source, norm, data, seed, mode)
    head = model.head
    initial = digest_state(head)
    dest = RESULTS/mode/f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/"run.json").exists():
        info = read(dest/"run.json")
        assert info["protocol_sha256"] == digest(PROTOCOL) and info["initial_sha256"] == initial
        return
    contact = ContactViolations(runtime.body,data["train"]) if mode == "C" else None
    opt = torch.optim.AdamW(head.parameters(),lr=LEARNING_RATE,weight_decay=.004)
    schedule = sha256()
    best = None
    history = []
    started = perf_counter()
    for step,idx in enumerate(batches(pairs,seed),1):
        schedule.update(idx.numpy().tobytes())
        raw = model.emit("train",idx)
        loss = train_loss(runtime,norm,data["train"],idx,raw)
        if contact is not None:
            loss = loss + model.swap_cost(idx,raw,contact)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step % INTERVAL:
            continue
        full = measures(runtime,norm,model,data,pairs)
        entry = dict(step=step,train=stats(full["fixed_train"]),val=stats(full["fixed_val"]),
                      role=full["role_val"]["summary"],response=full["response"])
        entry["rank"] = validation_rank(entry["val"])
        history.append(entry)
        if best is None or entry["rank"] < best["rank"]:
            best = entry.copy()
            torch.save(head.state_dict(),dest/"selected.pt")
            persist(dest/"selected.json",full)
        if step == STEPS:
            torch.save(head.state_dict(),dest/"final.pt")
            persist(dest/"final.json",full)
        print(mode,seed,step,"val",entry["val"],"role",entry["role"],
              "response",entry["response"]["passes_with_fixed"],entry["response"]["height_only_20mm"]["mean_change_mm"],flush=True)
    chosen = dest/"selected.pt"
    best.update(path=chosen.relative_to(HERE).as_posix(),sha256=digest(chosen))
    persist(dest/"run.json",dict(seed=seed,mode=mode,selected=best,history=history,
        protocol_sha256=digest(PROTOCOL),parent_sha256=model.parent_sha,initial_sha256=initial,
        schedule_sha256=schedule.hexdigest(),final_sha256=digest(dest/"final.pt"),elapsed_seconds=perf_counter()-started))


def permitted(control, trial):
    a,b = control["val"],trial["val"]
    return bool(trial["response"]["passes_with_fixed"]>=8
                and all(b[k]>=a[k] for k in ("physical","action","pair_joint"))
                and b["floor_gt_5"]<=a["floor_gt_5"]
                and trial["role"]["both_joint"]>=control["role"]["both_joint"])


def finish():
    locked=read(PROTOCOL)
    assert locked["hashes"]==manifest()
    runs={m:[read(RESULTS/m/f"seed_{s}"/"run.json") for s in SEEDS] for m in MODES}
    for chosen in zip(*runs.values(),strict=True):
        assert len({(r["seed"],r["parent_sha256"],r["initial_sha256"],r["schedule_sha256"]) for r in chosen})==1
        for r in chosen:
            assert r["protocol_sha256"]==digest(PROTOCOL)
            file=HERE/r["selected"]["path"]
            assert digest(file)==r["selected"]["sha256"] and digest(file.with_name("final.pt"))==r["final_sha256"]
            assert [x["step"] for x in r["history"]]==[120,240,360]
    def get(mode, checkpoint):
        return [r["selected"] if checkpoint=="selected" else r["history"][-1] for r in runs[mode]]
    ready={}
    expansion={}
    for checkpoint in ("selected","final"):
        baseline=get("A",checkpoint)
        ready[checkpoint]={mode:[permitted(a,b) for a,b in zip(baseline,get(mode,checkpoint),strict=True)]
                           for mode in ("B","C")}
        expansion[checkpoint]={mode:expansion_result([x["val"] for x in baseline],
                                [x["val"] for x in get(mode,checkpoint)]) for mode in ("B","C")}
    phase2=[mode for mode,flags in ready["selected"].items() if sum(flags)>=2]
    final=dict(protocol_sha256=digest(PROTOCOL),modes=runs,phase2=phase2,ready=ready,expansion=expansion)
    persist(RESULTS/"selection.json",final)
    print("stage2 modes",phase2,"oracle readiness",ready,"expanded",expansion,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","train","finish"))
    parser.add_argument("--seed",type=int,choices=SEEDS)
    cli=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if cli.stage=="lock":
        lock()
    elif cli.stage=="finish":
        finish()
    elif cli.seed is not None:
        assert read(PROTOCOL)["hashes"]==manifest()
        runtime,source,norm,_=engine()
        datasets,pairs=prepare(runtime)
        for mode in MODES:
            trial(runtime,source,norm,datasets,pairs,cli.seed,mode)
    else:
        parser.error("--seed required")
