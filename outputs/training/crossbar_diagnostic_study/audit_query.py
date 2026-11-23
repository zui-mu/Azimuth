"""Compare nearest obstacle features at raw and base on the locked B layouts."""
import torch

from run_diagnostics import HERE, LOCK, engine, load_sets, make_geometry_probe
from direct_model import digest, write


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    runtime, source, norm, _ = engine()
    cohorts = load_sets(runtime)
    models = [make_geometry_probe(runtime, source, norm, 343701, tag)[0] for tag in ("raw","base")]
    summary = {}
    for split, data in cohorts.items():
        nearest = [m.extract(data.tokens)[1][:, -128:-112:4] * 50. for m in models]
        split_report = {}
        for tag, ids in (("conflict", torch.arange(1, 16, 2)), ("far", torch.arange(17, 24, 2))):
            a, b = [g[ids] for g in nearest]
            delta = (a - b).abs()
            split_report[tag] = dict(count=len(ids), mean_absolute_delta_mm=float(delta.mean()),
                                     max_absolute_delta_mm=float(delta.max()),
                                     any_negative_raw=int((a < 0).any(-1).sum()),
                                     any_negative_base=int((b < 0).any(-1).sum()),
                                     changed_penetration_status=int(((a < 0).any(-1) != (b < 0).any(-1)).sum()))
        summary[split] = split_report
    result = dict(cohort_sha256=digest(LOCK), geometry_probe_sha256=digest(HERE/"geometry_probe.py"),
                  seed=343701, splits=summary)
    write(HERE / "results/query_audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
