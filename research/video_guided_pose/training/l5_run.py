"""Run the registered L5 paired optimizer and development-only checkpoint selection."""

from contextlib import contextmanager, nullcontext
import json
from math import floor, isfinite
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter, time

import numpy as np
import torch

from azimuth.body import BodyModel
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash, load_supervision
from ..dataset.l5 import get_catalogue, resolve
from ..dataset.l5_contract import digest, load_runtime
from ..model.features import encode_features
from ..model.l5 import CHECKPOINT, FEATURES, load_checkpoint
from ..model.predict import predict_coarse
from ..model.residual import ResidualPoseNet, compose_pose
from .fit import WEIGHTS, component_losses, prepare_target, vertex_sample
from .l5 import BASE_TRAIN, PICK, sample_for_training, validate_protocol, verify_protocol
from .l5_perturb import regenerate_n2


ARMS = ("N1", "N2")
RUN_STATE = "azimuth-l5-paired-state/1"
SELECTION_LOCK = "azimuth-l5-selection/1"
GEOMETRY_TOLERANCE_M = 1.e-6


def batch_schedule(identities, seed, batch_size, updates):
    if len(set(identities)) != len(identities) or len(identities) < batch_size:
        raise ValueError("L5 needs distinct, registered pose identities in each batch")
    generator = np.random.default_rng(seed)
    occurrences = dict.fromkeys(identities, 0)
    schedule = []
    for _ in range(updates):
        batch = []
        for index in generator.permutation(len(identities))[:batch_size]:
            ident = identities[index]
            batch.append((ident, occurrences[ident]))
            occurrences[ident] += 1
        schedule.append(batch)
    return schedule


def selection_score(baseline, predicted):
    if not baseline or predicted.keys() != baseline.keys():
        return None
    floor_mm = PICK["normalization_floor_mm"]
    fields = (("pelvis_mm", PICK["root_weight"]), ("mpjpe55_mm", PICK["mpjpe55_weight"]))
    ratios = []
    for pose_id, reference in baseline.items():
        row = predicted[pose_id]
        values = [record.get(field) for record in (reference, row) for field, _ in fields]
        if any(value is None or not isfinite(value) or value < 0 for value in values):
            return None
        ratios.append(sum(weight * row[field] / max(reference[field], floor_mm) for field, weight in fields))
    return sum(ratios) / len(ratios)


def select_checkpoint(candidates):
    eligible = [row for row in candidates if row["score"] is not None and isfinite(row["score"])]
    return min(eligible, key=lambda row: (row["score"], row["step"]), default=None)


def initialize_arms(body):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(BASE_TRAIN["seed"])
        first = ResidualPoseNet(body.parents).to(device="cpu", dtype=torch.float32)
        second = ResidualPoseNet(body.parents).to(device="cpu", dtype=torch.float32)
    second.load_state_dict(first.state_dict())
    return {name: (model, torch.optim.AdamW(model.parameters(), lr=BASE_TRAIN["learning_rate"],
                                           weight_decay=.01))
            for name, model in zip(ARMS, (first, second), strict=True)}


def verify_zero(model, body, sample, expected):
    q, t, vertices, joints, _, _ = predict_coarse(model, body, sample)
    if not torch.equal(q, sample["q"]) or not torch.equal(t, sample["t"]):
        raise ValueError("Zero L5 checkpoint must exactly replay native G1 pose arrays")
    max_delta = {}
    for name, actual, reference in zip(("vertices", "joints"), (vertices, joints), expected, strict=True):
        target = torch.as_tensor(reference)
        if target.shape != actual.shape or not bool(torch.isfinite(target).all()):
            raise ValueError(f"Invalid sealed G1 {name}")
        max_delta[name] = float((actual - target).abs().max())
        if max_delta[name] > GEOMETRY_TOLERANCE_M:
            raise ValueError(f"Zero L5 checkpoint changed frozen G1 {name}")
    return dict(native_exact=True, geometry_exact=all(value == 0 for value in max_delta.values()),
                maximum_geometry_difference_m=max_delta)


def gradients(model, optimizer, body, indices, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    samples, targets = zip(*batch, strict=True)
    x = {key: torch.stack([sample[key] for sample in samples])
         for key in ("nodes", "views", "valid", "q", "t")}
    shift, rotations = model(x["nodes"], x["views"], x["valid"])
    q, t, matrices = compose_pose(x["q"], x["t"], shift, rotations, preserve_identity=False)
    losses = [component_losses(body, q[i], t[i], matrices[i], indices, target)
              for i, target in enumerate(targets)]
    means = {key: torch.stack([loss[key] for loss in losses]).mean() for key in WEIGHTS}
    loss = sum(WEIGHTS[key] * means[key] for key in WEIGHTS)
    if not torch.isfinite(loss):
        raise ValueError("non_finite_loss")
    loss.backward()
    if not all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
        raise ValueError("non_finite_gradient")
    norms = dict(root=float(model.root.weight.grad.norm()), local=float(model.local.weight.grad.norm()),
                 root_translation=float(model.root.weight.grad[:3].norm()),
                 root_orientation=float(model.root.weight.grad[3:].norm()))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    return dict(loss=float(loss.detach()), components={k: float(v.detach()) for k, v in means.items()},
                gradients=norms)


def paired_update(arms, body, indices, batches, *, before_commit=None, track=None):
    track = track or (lambda arm: nullcontext())
    elapsed, trace = {}, {}
    for arm in ARMS:
        start = perf_counter()
        try:
            with track(arm):
                trace[arm] = gradients(*arms[arm], body, indices, batches[arm])
        except ValueError as exc:
            raise ValueError(f"{arm}: {exc}") from exc
        elapsed[arm] = perf_counter() - start
    if before_commit:
        before_commit(elapsed)
    for arm in ARMS:
        start = perf_counter()
        model, optimizer = arms[arm]
        with track(arm):
            optimizer.step()
            if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise FloatingPointError(f"{arm}: non_finite_optimizer_state")
        elapsed[arm] += perf_counter() - start
    return elapsed, trace


def save_torch(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_model(path, net, body, template, cad_shas, step, binding_sha, arm):
    save_torch(path, dict(schema=CHECKPOINT, features=FEATURES, template_sha256=sha256(template),
                          body_parents=list(body.parents), training_cad_sha256=sorted(cad_shas),
                          state=net.state_dict(), step=step, seed=BASE_TRAIN["seed"],
                          binding_sha256=binding_sha, arm=arm))


@contextmanager
def run_lock(output):
    """One writer per run. The OS releases the lock when the process exits."""
    with (output / ".run.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class PublicData:
    """Hold development bindings only. Validation labels load after prediction."""

    def __init__(self, dataset, manifest, body, assets, shared):
        self.body, self.assets, self.shared = body, assets, shared
        self.cases, self.clean, self.validation, self.train_labels = {}, {}, {}, {}
        for case in manifest["public_cases"]:
            split = case["split"]
            if split not in ("train", "validation") or case["furniture_id"] == "l5_sofa_holdout":
                raise ValueError("Formal training cannot open independent data")
            if case["fit_status"] != "fit" or case["source_certificate_status"] != "pass":
                continue
            ident, folder = case["pose_id"], resolve(dataset, case["case_dir"])
            self.cases[ident] = case, folder
            if split == "train":
                self.clean[ident] = sample_for_training(case, folder, assets, shared, body)
            else:
                self.validation[ident] = self.runtime_sample(ident, folder / "runtime")

    def runtime_sample(self, ident, runtime):
        case, _ = self.cases[ident]
        cad = self.assets[case["furniture_id"]]
        initial = runtime / "g1/coarse_pose.npz"
        doc, packet, tri = load_runtime(runtime / "observations.json", initial, cad["cad"],
                                        cad["surfaces"], self.shared["template"])
        if doc["pose_id"] != ident or doc["furniture_id"] != case["furniture_id"]:
            raise ValueError("Runtime observations do not match the registered pose")
        return doc, encode_features(self.body, doc, packet, tri, initial, cad["cad"])

    def zero_results(self, model):
        checks = {}
        samples = {ident: entry[0] for ident, entry in self.clean.items()}
        samples.update({ident: entry[1] for ident, entry in self.validation.items()})
        for ident, sample in samples.items():
            _, folder = self.cases[ident]
            with np.load(folder / "runtime/g1/coarse_geometry.npz", allow_pickle=False) as geometry:
                if any(not np.array_equal(geometry[key], expected) for key, expected in (
                        ("q_native", sample["q"].numpy()), ("t_native_m", sample["t"].numpy()),
                        ("faces", self.body.faces))):
                    raise ValueError(f"Sealed G1 geometry changed native arrays or topology for {ident}")
                checks[ident] = verify_zero(model, self.body, sample, (geometry["vertices"], geometry["joints"]))
        return checks

    def supervision_coverage(self):
        rows = [dict(pose_id=ident, direct_root_translation=True,
                     direct_root_rotation=bool(target["root_rotation_ok"]),
                     direct_local_rotations=int(target["local_mask"].sum()),
                     visible_joint_views=int(target["visible"].sum()))
                for ident, (_, target) in self.clean.items()]
        return dict(rows=rows, poses=len(rows), direct_root_translation=len(rows),
                    direct_root_rotation=sum(row["direct_root_rotation"] for row in rows),
                    direct_local_rotations=sum(row["direct_local_rotations"] for row in rows),
                    visible_joint_views=sum(row["visible_joint_views"] for row in rows))

    def n2_batch(self, batch, output, *, check_time):
        selected, trace = [], []
        for ident, occurrence in batch:
            if occurrence % 2 == 0:
                selected.append(self.clean[ident])
                trace.append(dict(pose_id=ident, occurrence=occurrence, status="clean"))
                continue
            check_time()
            case, folder = self.cases[ident]
            if case["split"] != "train":
                raise ValueError("N2 may only perturb the training split")
            cad = dict(self.assets[case["furniture_id"]], template=self.shared["template"])
            clean_rt = folder / "runtime"
            output.mkdir(parents=True, exist_ok=True)
            attempt = Path(mkdtemp(prefix=f"{ident}-{occurrence:04d}-", dir=output)) / "runtime"
            receipt = regenerate_n2(clean_rt / "observations.json", clean_rt / "g1/coarse_pose.npz",
                                    cad, occurrence, attempt)
            if receipt["g1_status"] == "fit":
                doc, sample = self.runtime_sample(ident, attempt)
                if ident not in self.train_labels:
                    _, self.train_labels[ident] = load_supervision(
                        folder / "scoring/supervision.json", ident, "train")
                selected.append((sample, prepare_target(doc["cameras"], self.train_labels[ident], sample)))
            else:
                selected.append(self.clean[ident])
            trace.append(dict(receipt, artifact=str(attempt.relative_to(output.parent))))
        return selected, trace

    def validate(self, model):
        candidate, baseline, results = {}, {}, {}
        model.eval()
        # Complete all predictions before consulting any validation labels.
        for ident, (_, sample) in self.validation.items():
            try:
                candidate[ident] = predict_coarse(model, self.body, sample)[3].numpy()
            except ValueError as exc:
                if str(exc) != "Non-finite L4 prediction":
                    raise
        for ident in self.validation:
            _, folder = self.cases[ident]
            _, label = load_supervision(folder / "scoring/supervision.json", ident, "validation")
            with np.load(folder / "runtime/g1/coarse_geometry.npz", allow_pickle=False) as geometry:
                baseline[ident] = joint_errors(geometry["joints"], label["joints"])
            if ident in candidate:
                results[ident] = joint_errors(candidate[ident], label["joints"])
        return selection_score(baseline, results), dict(baseline=baseline, predicted=results)


def joint_errors(joints, target):
    error = np.linalg.norm((joints - target) * 1000., axis=-1)
    return dict(pelvis_mm=float(error[0]), mpjpe55_mm=float(error.mean()))


def verify_frozen_sources(protocol):
    from interaction_generation import acceptance, p4_joint_search

    check_hash(Path(acceptance.__file__), protocol["frozen_verifier_sha256"])
    check_hash(Path(p4_joint_search.__file__), protocol["frozen_solver_sha256"])


def save_state(path, state, arms):
    save_torch(path, dict(schema=RUN_STATE, **state,
                         arms={arm: dict(model=net.state_dict(), optimizer=optimizer.state_dict())
                               for arm, (net, optimizer) in arms.items()}))


def restore_state(path, arms, binding, protocol, execution_sha):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.pop("schema", None) != RUN_STATE or state["binding_sha256"] != binding
            or state["execution_sha256"] != execution_sha):
        raise ValueError("L5 resume state does not match the locked data, protocol or engine")
    models = state.pop("arms")
    step = state["step"]
    if (type(step) is not int or not 0 <= step <= protocol["maximum_updates"]
            or len(state["steps"]) != step or set(models) != set(ARMS)):
        raise ValueError("Invalid paired effective-update state")
    for arm, (model, optimizer) in arms.items():
        model.load_state_dict(models[arm]["model"], strict=True)
        optimizer.load_state_dict(models[arm]["optimizer"])
        updates = {float(entry["step"]) for entry in optimizer.state.values()}
        if updates != ({float(step)} if step else set()):
            raise ValueError("Optimizer counts disagree with the common effective-update count")
    return state


class RunBudget:
    """Durably charge each serial arm, including time lost during interruption."""

    def __init__(self, path, control, state, *, resume):
        self.path, self.control = path, control
        self.binding = state["execution_sha256"]
        self.deadline = state["started_unix"] + control["total_seconds"] - control["scoring_seconds"]
        if resume:
            self.ledger = read_json(path)
            if self.ledger["binding_sha256"] != self.binding or self.ledger["deadline_unix"] != self.deadline:
                raise ValueError("Budget ledger does not match the resumed paired run")
            active = self.ledger["active"]
            if active:
                charge = max(0., time() - active["started_unix"])
                self.seconds[active["arm"]] += charge
                self.ledger["recoveries"].append(dict(active, charged_seconds=charge))
                self.ledger["active"] = None
                write_json(path, self.ledger)
        else:
            self.ledger = dict(binding_sha256=self.binding, deadline_unix=self.deadline,
                               arm_seconds=dict.fromkeys(ARMS, 0.), active=None, recoveries=[])
            write_json(path, self.ledger)

    @property
    def seconds(self):
        return self.ledger["arm_seconds"]

    def require_time(self):
        current = time()
        charged = dict(self.seconds)
        active = self.ledger["active"]
        if active:
            charged[active["arm"]] += max(0., current - active["started_unix"])
        if current >= self.deadline or any(s >= self.control["per_arm_seconds"] for s in charged.values()):
            raise TimeoutError("training_wall_budget_exhausted")

    @contextmanager
    def charge(self, arm):
        started = perf_counter()
        self.ledger["active"] = dict(arm=arm, started_unix=time())
        write_json(self.path, self.ledger)
        try:
            yield
        finally:
            self.seconds[arm] += perf_counter() - started
            self.ledger["active"] = None
            write_json(self.path, self.ledger)


def timed_limit(doc, step, seconds):
    # The timing updates are also real updates. The slower arm sets the common cap.
    forecasts = [floor(max(0., doc["per_arm_seconds"] - seconds[a]) / max(seconds[a] / step, 1.e-9))
                 for a in ARMS]
    return min(doc["maximum_updates"], step + min(forecasts))


def validate_checkpoint(output, data, state, arms, template, cad_shas, budget):
    step = state["step"]
    for arm, (model, _) in arms.items():
        if any(row["step"] == step for row in state["candidates"][arm]):
            continue
        budget.require_time()
        with budget.charge(arm):
            path = output / f"{arm}-step-{step:04d}.pt"
            save_model(path, model, data.body, template, cad_shas, step, state["binding_sha256"], arm)
            loaded, receipt = load_checkpoint(path, data.body, template)
            if receipt["step"] != step or any(not torch.equal(value, loaded.state_dict()[name])
                                              for name, value in model.state_dict().items()):
                raise ValueError("Independent checkpoint reload changed selected model parameters")
            score, rows = data.validate(loaded)
            record = dict(step=step, score=score, path=path.name, sha256=sha256(path), scores=rows)
        budget.require_time()
        state["candidates"][arm].append(record)


def run_paired(output, data, arms, control, binding, started, cad_shas, *, resume=False,
               execution_receipt=None):
    template = data.shared["template"]
    schedule = batch_schedule(list(data.clean), control["seed"], control["distinct_poses_per_batch"],
                              control["maximum_updates"])
    state_path = output / "paired-state.pt"
    binding_sha = digest(binding)
    description = dict(binding_sha256=binding_sha, schedule_sha256=digest(schedule),
                       training=control, inputs=execution_receipt)
    execution_sha = digest(description)
    if resume:
        state = restore_state(state_path, arms, binding_sha, control, execution_sha)
        for arm in ARMS:
            for row in state["candidates"][arm]:
                check_hash(output / row["path"], row["sha256"])
    else:
        write_json(output / "execution.json", description)
        state = dict(binding_sha256=binding_sha, execution_sha256=execution_sha, step=0, started_unix=started,
                     effective_limit=control["maximum_updates"],
                     candidates={arm: [] for arm in ARMS}, steps=[])
        save_state(state_path, state, arms)
    budget = RunBudget(output / "budget.json", control, state, resume=resume)
    log_path = output / "steps.jsonl"
    log_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in state["steps"]), encoding="utf-8")
    indices = vertex_sample(data.body, control["seed"])
    stop = "common_update_limit"
    # Checkpoint selection covers registered intervals and the terminal effective step.
    for index in range(state["step"], state["effective_limit"]):
        step = state["step"]
        batch = schedule[index]
        try:
            if step and step % control["timing_updates"] == 0:
                validate_checkpoint(output, data, state, arms, template, cad_shas, budget)
                if step == control["timing_updates"]:
                    state["effective_limit"] = timed_limit(control, step, budget.seconds)
                save_state(state_path, state, arms)
                if index >= state["effective_limit"]:
                    break
            budget.require_time()
            with budget.charge("N2"):
                perturbed, perturbations = data.n2_batch(batch, output / "n2", check_time=budget.require_time)
            budget.require_time()
            _, trace = paired_update(arms, data.body, indices,
                                     {"N1": [data.clean[ident] for ident, _ in batch], "N2": perturbed},
                                     before_commit=lambda _: budget.require_time(), track=budget.charge)
        except TimeoutError as exc:
            stop = str(exc)
            break
        except (ValueError, FloatingPointError) as exc:
            # Restore the last full pair if an optimizer failed after a peer step.
            previous = restore_state(state_path, arms, binding_sha, control, execution_sha)
            state["step"] = previous["step"]
            stop = str(exc)
            break
        state["step"] = index + 1
        entry = dict(step=index + 1, cases=[list(sample) for sample in batch],
                     arms=trace, perturbations=perturbations)
        state["steps"].append(entry)
        save_state(state_path, state, arms)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        if state["step"] % control["timing_updates"] == 0:
            print(f"L5 paired effective updates: {state['step']}", flush=True)
    if state["step"] and stop == "common_update_limit":
        try:
            validate_checkpoint(output, data, state, arms, template, cad_shas, budget)
        except TimeoutError:
            stop = "validation_budget_exhausted"
    save_state(state_path, state, arms)
    write_json(output / "validation.json", state["candidates"])
    common_steps = set.intersection(*({r["step"] for r in state["candidates"][a]} for a in ARMS))
    selected = {arm: select_checkpoint([r for r in state["candidates"][arm] if r["step"] in common_steps])
                for arm in ARMS}
    success = all(row is not None for row in selected.values()) and (
        stop == "common_update_limit" or "budget_exhausted" in stop)
    write_json(output / "training.json", dict(status="selection_locked" if success else "incomplete",
               effective_updates=dict.fromkeys(ARMS, state["step"]), common_validation_steps=sorted(common_steps),
               projected_common_update_limit=state["effective_limit"], stop=stop,
               budget_deviations=dict(below_maximum=state["step"] < control["maximum_updates"],
                                      timing_updates_completed=min(state["step"], control["timing_updates"]),
                                      arm_overruns_seconds={arm: max(0., duration - control["per_arm_seconds"])
                                                           for arm, duration in budget.seconds.items()},
                                      interrupted_phases=budget.ledger["recoveries"],
                                      training_wall_overrun_seconds=max(0., time() - budget.deadline)),
               started_unix=state["started_unix"], wall_seconds=time() - state["started_unix"],
               execution_sha256=execution_sha,
               training_seconds_by_arm=budget.seconds,
               scoring_deadline_unix=state["started_unix"] + control["total_seconds"],
               blind_supervision_opened=False))
    if success:
        write_json(output / "selection-lock.json", dict(schema=SELECTION_LOCK, **binding,
                   validation_sha256=sha256(output / "validation.json"),
                   training_sha256=sha256(output / "training.json"),
                   common_effective_updates=state["step"],
                   scoring_deadline_unix=state["started_unix"] + control["total_seconds"],
                   selected={arm: {key: row[key] for key in ("path", "sha256", "step", "score")}
                             for arm, row in selected.items()}))
    return success


def fit_l5(dataset, protocol, output, *, zero_update=False, resume=False, authorize=False):
    if zero_update and (resume or authorize):
        raise ValueError("--zero-update is separate from --resume and --start-training")
    if not zero_update and not authorize:
        raise ValueError("Formal L5 updates require explicit --start-training authorization")
    started = time()
    document = read_json(protocol)
    validate_protocol(document)
    verify_frozen_sources(document)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest_path = dataset / "dataset.json"
    manifest_sha = sha256(manifest_path)
    protocol_sha = sha256(protocol)
    manifest = read_json(manifest_path)
    if resume and any(not (output / name).is_file() for name in ("paired-state.pt", "budget.json")):
        raise ValueError("--resume requires a previous L5 paired optimizer state and budget ledger")
    output.mkdir(parents=True, exist_ok=resume)
    with run_lock(output):
        if (output / "selection-lock.json").exists():
            raise ValueError("L5 selection is already sealed")
        ready = verify_protocol(protocol, dataset, output / "start-receipt.json")
        check_hash(protocol, protocol_sha)
        check_hash(manifest_path, manifest_sha)
        if not ready and not zero_update:
            return False
        catalogue = resolve(dataset, manifest["catalogue"])
        check_hash(catalogue, manifest["catalogue_sha256"])
        assets, shared = get_catalogue(catalogue, scope="development")
        data = PublicData(dataset, manifest, BodyModel(shared["template"]), assets, shared)
        arms = initialize_arms(data.body)
        binding = dict(protocol_sha256=protocol_sha, dataset_sha256=manifest_sha,
                       catalogue_sha256=sha256(catalogue), template_sha256=sha256(shared["template"]),
                       backend=document["backend"], promotion=document["promotion"], selection=document["selection"],
                       frozen_verifier_sha256=document["frozen_verifier_sha256"],
                       frozen_solver_sha256=document["frozen_solver_sha256"],
                       engine_sha256=sha256(Path(__file__)))
        scoring = Path(__file__).with_name("l5_score.py")
        binding["score_engine_sha256"] = sha256(scoring)
        cad_shas = sorted({data.cases[ident][0]["cad_sha256"] for ident in data.clean})
        if not resume:
            native = data.zero_results(arms["N1"][0])
            init_a, init_b = (arms[arm][0].state_dict() for arm in ARMS)
            if not all(torch.equal(init_a[key], init_b[key]) for key in init_a):
                raise ValueError("N1 and N2 must share exact initialization")
            path = output / "step-0000.pt"
            save_model(path, arms["N1"][0], data.body, shared["template"], cad_shas, 0, digest(binding), "shared")
            zero, _ = load_checkpoint(path, data.body, shared["template"])
            if data.zero_results(zero) != native:
                raise ValueError("Independent zero checkpoint reload changed the G1 replay")
            write_json(output / "preflight.json", dict(schema="azimuth-l5-zero-update/1",
                       status="pass" if ready else "data_gate_blocked", binding=binding,
                       zero_checks=native, supervision=data.supervision_coverage(), effective_updates=0,
                       common_initialization_exact=True, zero_checkpoint_sha256=sha256(path),
                       blind_supervision_opened=False))
        if zero_update:
            return ready
        package = Path(__file__).resolve().parents[1]
        # Include the implementations and replayed public arrays that aren't directly
        # hashed by the roster. Keep this separate from the shared scoring binding.
        source_hashes = {path.relative_to(package).as_posix(): sha256(path)
                         for path in sorted(package.rglob("*.py"))
                         if "tests" not in path.parts and not path.name.startswith("test_")}
        execution = dict(source_sha256=source_hashes, torch_version=str(torch.__version__),
                         numpy_version=np.__version__, g1_geometry_sha256={
                             ident: sha256(folder / "runtime/g1/coarse_geometry.npz")
                             for ident, (_, folder) in data.cases.items()})
        return run_paired(output, data, arms, document["training"], binding, started, cad_shas,
                          resume=resume, execution_receipt=execution)
