"""Verify the previous lock and reuse its original registered training/validation split."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

HERE=Path(__file__).resolve().parent
LOCAL=HERE.with_name("local_contact_study")
sys.path.insert(0,str(LOCAL))
from local_data import engine, captures, starts, receipt_of
from assess_local import load_checkpoint
from contact_model import with_geometry
from direct_model import digest, read, write

LOCK=LOCAL/"results/selection.json"
RESULTS=HERE/"results"
CACHE=HERE/"prepared.pt"


def parent():
    seal=read(LOCK)
    assert all(digest(LOCAL/name)==stamp for name,stamp in seal["scripts"].items())
    receipts=LOCAL/"results"/seal["receipt"]
    assert digest(receipts)==seal["receipt_sha256"]
    return seal,read(receipts)


def frozen_source(runtime, source, norm, seed, seal=None):
    if seal is None:
        seal,_=parent()
    row=next(x for x in seal["modes"]["B"]["trials"] if x["seed"]==seed)
    net=load_checkpoint(source,runtime,norm,starts(),LOCAL,row)
    return net,row["sha256"]


def matched(data):
    mapping=defaultdict(dict)
    for i,item in enumerate(data.items):
        row=item["row"]
        key=(row["matched_id"],item["look"])
        variant=row["variant"]
        assert variant in ("a","b") and variant not in mapping[key]
        mapping[key][variant]=i
    groups=defaultdict(list)
    for record in mapping.values():
        assert set(record)=={"a","b"}
        a,b=record["a"],record["b"]
        ra,rb=(data.items[i]["row"] for i in (a,b))
        assert (ra["paired_family"],ra["action"],ra["pair_type"])==(rb["paired_family"],rb["action"],rb["pair_type"])
        groups[ra["pair_type"]].append((a,b))
        if ra.get("paired_geometry_crossbar_collision"):
            assert ra["pair_type"]=="near"
            groups["conflict"].append((a,b))
    assert set(groups)=={"near","far","conflict"}
    return {name:torch.tensor(pairs,dtype=torch.long) for name,pairs in groups.items()}


def pack(data):
    report={name:getattr(data,name) for name in ("tokens","q","t","joints","surfaces","groups","assets","support")}
    report["neutral"]={key:torch.as_tensor(v) for key,v in data.neutral.items()}
    report["items"]=[{k:x[k] for k in ("row","look")} for x in data.items]
    return report


def materialize(runtime, value):
    widgets=[runtime.constraints(asset) for asset in value["assets"].values()]
    assert all(torch.equal(widgets[0].vertex_indices,w.vertex_indices) for w in widgets)
    values=dict(value)
    values["neutral"]={key:v.numpy() for key,v in value["neutral"].items()}
    return SimpleNamespace(**values, widgets=widgets)


def prepare():
    runtime,_,_,locator=engine()
    _, receipts=parent()
    verified=captures(runtime,locator,((LOCAL,"train"),(LOCAL,"val")))
    actual=receipt_of(verified)
    assert all(receipts[p]==sha for p,sha in actual.items())
    groups={name:pack(with_geometry(item[0])) for name,item in zip(("train","val"),verified,strict=True)}
    assert len(groups["train"]["items"])==576 and len(groups["val"]["items"])==64
    torch.save(groups,CACHE)
    write(HERE/"prepared.json",dict(parent_sha256=digest(LOCK), cache_sha256=digest(CACHE), data_receipt=actual))
    print("verified",len(groups["train"]["items"]),len(groups["val"]["items"]),"training/validation view groups",flush=True)


def training_data(runtime):
    receipt=read(HERE/"prepared.json")
    assert receipt["parent_sha256"]==digest(LOCK) and receipt["cache_sha256"]==digest(CACHE)
    values=torch.load(CACHE,weights_only=True,map_location="cpu")
    return materialize(runtime,values["train"]),materialize(runtime,values["val"])


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    prepare()
