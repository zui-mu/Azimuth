"""Check collision, seat and support of the actual fixed-image swaps."""
import torch

from training import HERE, PROTOCOL, RESULTS, Pilot, engine, prepare
from bar_metrics import joint_ok, physical
from direct_model import digest, read, write
from freedom import assess_single


@torch.no_grad()
def main():
    selection = RESULTS / "selection.json"
    lock = read(selection)
    assert lock["protocol_sha256"] == digest(PROTOCOL)
    runtime, source, norm, _ = engine()
    data, pairs = prepare(runtime)
    result = {}
    name = "role_val"
    a, b = pairs[name].unbind(1)
    for mode, records in lock["modes"].items():
        result[mode] = {}
        for entry in records:
            model = Pilot(runtime, source, norm, data, entry["seed"], mode)
            assert model.parent_sha == entry["parent_sha256"]
            selected = HERE / entry["selected"]["path"]
            assert digest(selected) == entry["selected"]["sha256"]
            model.head.load_state_dict(torch.load(selected, weights_only=True, map_location="cpu"))
            rows = []
            for src, dst in ((a,b), (b,a)):
                swaps = model.emit(name, src, dst)
                for i,k,values in zip(src,dst,swaps,strict=True):
                    x = assess_single(runtime,norm,data[name],int(k),values)
                    x["source_id"] = data[name].items[int(i)]["row"]["id"]
                    rows.append(x)
            result[mode][str(entry["seed"])] = dict(count=len(rows),
                physical=sum(physical(x) for x in rows),
                joint=sum(joint_ok(x) for x in rows),
                floor=sum(x["floor_hit"]>.1 for x in rows),
                seat=sum(not x["seat_supported"] for x in rows),
                support=sum(not x["planted"] for x in rows),
                bar=sum(x["crossbar_collision"] for x in rows), cases=rows)
            print(mode,entry["seed"],{k:v for k,v in result[mode][str(entry["seed"])].items() if k!="cases"},flush=True)
    write(RESULTS/"swapped_geometry.json",dict(selection_sha256=digest(selection),modes=result))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
