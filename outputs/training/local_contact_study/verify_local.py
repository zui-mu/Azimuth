"""Check capture counts, selection integrity, paired schedules and exported outputs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def verify_data(root, sizes):
    result = {}
    for split,(count,views) in sizes.items():
        source = root/"references"/f"{split}.json"
        manifest = read(source)["examples"]
        assert len(manifest) == count
        receipt = read(root/"captures"/f"{split}.json")
        assert receipt["manifest"] == digest(source)
        assert len(receipt["images"]) == count*views*2
        assert receipt["projection_max_px"] < .01
        assert all(digest(root/key) == stamp for key,stamp in receipt["images"].items())
        result[split] = {"poses":count,"images":count*views*2,"camera_views":views,
                         "families":len({row["family"] for row in manifest})}
    return result


def verify_experiment(root, stage, count, sizes):
    metadata = verify_data(root,sizes)
    selection = root/"results/selection.json"
    lock = read(selection)
    assert lock["stage"] == stage
    assert digest(root/"results"/lock["receipt"])==lock["receipt_sha256"]
    assert all(digest(HERE/file)==stamp for file,stamp in lock["scripts"].items())
    assert set(lock["modes"]) == {"A","B","C","D"}
    trials = [mode["trials"] for mode in lock["modes"].values()]
    assert all(len(rows)==count for rows in trials)
    for matched in zip(*trials,strict=True):
        assert len({(x["seed"],x["schedule"],x["initial_sha256"],x["receipt"]) for x in matched})==1
        for row in matched:
            assert digest(root/row["path"])==row["sha256"] and digest(root/row["final_path"])==row["final_sha256"]
            assert row["history"][-1]["step"] == (100 if stage=="pilot" else 400)
    evidence = read(root/"results/evaluation.json")
    assert evidence["selection_sha256"] == digest(selection)
    phase = "val" if stage=="pilot" else "blind"
    rows = evidence["results"][phase]
    assert set(rows) == {"prior","A","B","C","D"}
    assert all(len(mode["cases"])==2*sizes[phase][0] for mode in rows.values())
    assert all(len(row["raw_69"])==69 for mode in rows.values() for row in mode["cases"])
    with Image.open(root/"demo/projection.png") as panel:
        panel.verify()
    assert (root/"demo_blender.log").read_text(encoding="utf-8-sig").count("reopened 10475 body vertices")==4
    return {"checkpoint_trials":count*4,"datasets":metadata,"prediction_cases":len(rows["A"]["cases"]),
            "reports":list(evidence["results"])}


if __name__=="__main__":
    result = {"pilot":verify_experiment(HERE/"pilot","pilot",1,{"train":(16,6),"val":(16,3)})}
    stage = sys.argv[1] if len(sys.argv)>1 else "formal"
    if stage=="formal":
        result["formal"] = verify_experiment(HERE,"formal",3,{"train":(288,6),"val":(32,3),"blind":(64,3)})
        result["axes"] = {name:verify_data(HERE/"axis"/name,{"blind":(16,3)}) for name in ("camera","pose","geometry")}
        text = (HERE/"report.md").read_text(encoding="utf-8-sig")
        for file in re.findall(r'\]\(([^:)]+)\)',text):
            assert file=="verification_formal.json" or (HERE/file).exists(), file
    assert "Ran 122 tests" in (HERE/"project_tests.log").read_text()
    assert "Ran 3 tests" in (HERE/"model_tests.log").read_text()
    for source in HERE.glob("*.py"):
        ast.parse(source.read_text(encoding="utf-8-sig"))
    (HERE/f"verification_{stage}.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

