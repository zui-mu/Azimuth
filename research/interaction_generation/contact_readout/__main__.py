"""Command-line entry for blinded readout and independent edge scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from .backends import MAX_TOKENS, SEED, TEMPERATURE, make_backend
from .protocol import normalize
from .scoring import evaluate

PROMPT_PATH = Path(__file__).with_name("prompt.txt")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
HEX_DIGEST = re.compile(r"[a-f0-9]{64}")


def read_json(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def digest(value):
    return sha256(value).hexdigest()


def dump_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_images(manifest):
    document = read_json(manifest)
    if not isinstance(document, list) or not document:
        raise ValueError("Image manifest must be a nonempty list")
    images = []
    ids = set()
    allowed = {"id", "image", "image_sha256", "image_size", "cohort"}
    for entry in document:
        required = {"id", "image", "image_sha256"}
        if not isinstance(entry, dict) or not required <= entry.keys() <= allowed:
            raise ValueError("An image row can contain only image identity and cohort fields")
        case_id = entry["id"]
        if not isinstance(case_id, str) or not IDENTIFIER.fullmatch(case_id):
            raise ValueError("Image ID must be a safe artifact name")
        if case_id.casefold() in ids:
            raise ValueError(f"Duplicate image ID: {case_id}")
        ids.add(case_id.casefold())
        image_sha = entry["image_sha256"]
        if not isinstance(image_sha, str) or not HEX_DIGEST.fullmatch(image_sha):
            raise ValueError(f"Invalid image SHA-256 for {case_id}")
        path = manifest.parent / entry["image"]
        image = path.read_bytes()
        if not image.startswith(PNG_SIGNATURE):
            raise ValueError(f"Expected original PNG for {case_id}")
        if digest(image) != image_sha:
            raise ValueError(f"Image hash changed for {case_id}")
        images.append((case_id, image_sha, image))
    return images


def mock_transcripts(path, images):
    records = read_json(path)
    if not isinstance(records, dict) or set(records) != {row[0] for row in images}:
        raise ValueError("Mock transcript IDs must match the image manifest")
    if not all(isinstance(record, str) for record in records.values()):
        raise ValueError("Mock transcripts must contain one verbatim string per image")
    return records


def infer(args):
    images = load_images(args.images)
    prompt_bytes = PROMPT_PATH.read_bytes()
    prompt = prompt_bytes.decode("utf-8").strip()
    if args.backend == "mock":
        if args.transcripts is None or args.model or args.base_url or args.live:
            raise ValueError("Mock mode needs --transcripts and uses no provider options")
        mocked = mock_transcripts(args.transcripts, images)
        backend = None
        mode = "mock"
    else:
        if args.transcripts is not None:
            raise ValueError("--transcripts can only be used with the mock backend")
        backend = make_backend(args.backend, args.model, args.base_url)
        mode = "live" if args.live else "dry_run"
        if args.live:
            backend.credential()
            if not 0 < args.timeout <= 600:
                raise ValueError("Live timeout must be between 0 and 600 seconds")

    args.out.mkdir(parents=True, exist_ok=False)
    requests = []
    predictions = []
    for case_id, image_hash, image in images:
        case = {"id": case_id, "image_sha256": image_hash}
        started = perf_counter()
        if backend is None:
            transcript = mocked[case_id]
            status = "ok"
            case["transcript_sha256"] = digest(transcript.encode())
        else:
            payload = backend.payload(prompt, image)
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            case.update(
                request_sha256=digest(encoded),
                endpoint=backend.endpoint,
                generation_fields=payload.get("generationConfig", {
                    key: value for key, value in payload.items() if key not in {"messages", "model"}
                }),
            )
            if not args.live:
                requests.append({**case, "status": "dry_run", "seconds": perf_counter() - started})
                continue
            answer = backend.send(encoded, args.timeout)
            status = answer.status
            transcript = answer.transcript
            if answer.response:
                response_path = args.out / (case_id + ".response.json")
                with response_path.open("xb") as stream:
                    stream.write(answer.response)
            case.update(
                response_sha256=digest(answer.response), finish_reason=answer.finish_reason,
                http_status=answer.http_status, request_id=answer.request_id,
                model_returned=answer.model, usage=answer.usage,
                redacted_response=answer.redacted_response,
            )
        if transcript is not None:
            with (args.out / (case_id + ".transcript.txt")).open("xb") as stream:
                stream.write(transcript.encode())
            case["transcript_sha256"] = digest(transcript.encode())
        observations = normalize(transcript if status == "ok" else None)
        predictions.append({"id": case_id, "image_sha256": image_hash, "status": status, **observations})
        requests.append({**case, "status": status, "seconds": perf_counter() - started})

    receipt = {
        "mode": mode, "backend": args.backend, "model_requested": backend.model if backend else None,
        "image_manifest_sha256": digest(args.images.read_bytes()), "cases": len(images),
        "prompt_file_sha256": digest(prompt_bytes), "prompt_text_sha256": digest(prompt.encode()),
        "sampling_requested": {"temperature": TEMPERATURE, "seed": SEED, "max_tokens": MAX_TOKENS},
        "network_requests": len(requests) if args.live else 0, "requests": requests,
    }
    if backend is None:
        receipt["mock_transcripts_sha256"] = digest(args.transcripts.read_bytes())
    if mode != "dry_run":
        dump_json(args.out / "predictions.json", predictions)
        receipt["predictions_sha256"] = digest((args.out / "predictions.json").read_bytes())
    dump_json(args.out / "receipt.json", receipt)
    print(json.dumps({"mode": mode, "cases": len(images),
                      "statuses": dict(Counter(row["status"] for row in requests))}))


def score(args):
    predictions = read_json(args.predictions)
    references = read_json(args.references)
    report = evaluate(predictions, references)
    report["predictions_sha256"] = digest(args.predictions.read_bytes())
    report["references_sha256"] = digest(args.references.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    dump_json(args.out / "summary.json", report)
    with (args.out / "per_case.jsonl").open("x", encoding="utf-8") as stream:
        for row in report["per_case"]:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(report["totals"]["final"]))


def main(argv=None):
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("infer", help="Read only the image manifest and optional mock transcripts")
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--backend", choices=("mock", "openai", "openrouter", "local", "gemini"), default="mock")
    run.add_argument("--transcripts", type=Path)
    run.add_argument("--model")
    run.add_argument("--base-url")
    run.add_argument("--live", action="store_true", help="Send requests to the selected backend")
    run.add_argument("--timeout", type=float, default=180)
    run.set_defaults(handler=infer)

    scoring = commands.add_parser("score", help="Score saved predictions against a separate reference manifest")
    scoring.add_argument("--predictions", type=Path, required=True)
    scoring.add_argument("--references", type=Path, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    scoring.set_defaults(handler=score)
    args = root.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"contact-readout: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
