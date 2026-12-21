"""Only the runtime input ledger and its digest cross this process boundary."""
from time import perf_counter

from azimuth.pipeline.candidate_replay import predict
from azimuth.pipeline.prediction import record, write_once
from experiments.candidate_batch import arguments, observe, summarize, tasks


def main():
    args = arguments("predict")
    trace = observe(args)
    work = tasks(args)
    directory = args.directory
    folder = directory / "predictions"
    folder.mkdir()
    seals = {}
    start = perf_counter()
    for task in work:
        key = task["task_id"]
        seals[key] = record(args.project, folder, task, lambda: predict(args.project, task))
        print(key, seals[key]["status"], flush=True)
    summary = summarize([t["task_id"] for t in work], seals)
    digest = write_once(directory / "seal.json", dict(inputs=args.plan_hash, predictions=seals, **summary))
    trace["seconds"] = perf_counter() - start
    write_once(directory / "inference_access_trace.json", trace)
    print(digest, summary)
    if trace["denied"] or summary["success"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
