"""Export RGB and one diagnostic swap of the same held-out input."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LABELS = ("previous","paired_rgb","paired_swapped")


def materialize():
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from follow_model import EVIDENCE,RESULTS,capture,checkpoint,directed_pairs,pair_moves,prior_model,sources
    from evidence_data import FEATURES,labels,read,feet,BASE
    from pose_evidence import conditioned,load_locator
    from direct_model import decode,digest,model_inputs,write
    from demo_evidence import projection
    from train_follow import rank

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    selection = RESULTS/"selection.json"
    comparison = read(RESULTS/"evaluation.json")
    assert digest(selection)==comparison["selection_sha256"]
    picks = read(selection)["modes"]
    mode = min(("paired","paired_masked"),key=lambda key:rank(picks[key]["representative"]))
    representative = picks[mode]["representative"]
    old,base,previous,_ = sources()
    runtime,source,norm = model_inputs()
    locator = load_locator(read(EVIDENCE/"results/locator_selection.json"))
    data,_,observed = capture(runtime,locator,HERE,"blind")
    test = conditioned(data,observed["trained_locator"])
    previous_model = prior_model(source,previous,base[previous["seed"]],False)
    current = checkpoint(source,representative,old[representative["seed"]],base[representative["seed"]],mode)
    pairs = directed_pairs(test)
    with torch.no_grad():
        movement,pelvis,truth,_ = pair_moves(runtime.body,current,norm,test,pairs,torch.arange(3).expand(len(pairs),-1))
        scoring = (((movement-pelvis)*truth).sum(-1)/truth.norm(dim=-1).clamp_min(.0001)).mean(-1)
    index,donor = pairs[scoring.argmax()].tolist()
    item = data.items[index]
    row,look = item["row"],item["look"]
    case = row["id"]
    asset = data.assets[row["furniture"]]
    holder = data.items[donor]["row"]
    normal = test.tokens[index:index+1]
    switched = torch.cat((normal[...,:FEATURES],test.tokens[donor:donor+1,...,FEATURES:]),dim=-1)
    out = HERE/"demo"
    gold = labels(HERE,row)[2][:22]
    image = Image.new("RGB",(1536,1700),(25,33,41))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    draw.text((12,8),"Reference joints for the photos",font=font,fill=(15,215,240))
    draw.text((280,8),"Predicted joints",font=font,fill=(250,112,43))
    ds = {}
    for i,(key,title,model,tokens) in enumerate((
            ("input","Input photos",None,None),
            ("previous","Previous reconstruction",previous_model,normal),
            ("paired_rgb",f"New reconstruction from these photos  ({mode})",current,normal),
            ("paired_swapped",f"Same photos with {holder['action']} lift evidence  (diagnostic)",current,switched))):
        top = 36+411*i
        if model is not None:
            with torch.no_grad():
                q,t,raw = decode(model,tokens,norm)
                checks,joints = runtime.measurement(q[0],t[0],asset)
            if key!="paired_swapped":
                group = "previous_head" if key=="previous" else mode
                measured = next(r for r in comparison["results"]["blind"][group]["cases"]
                                if (r["id"],r["look"])==(case,look))
                torch.testing.assert_close(raw[0],torch.tensor(measured["raw_69"]),atol=3e-6,rtol=0.)
            BASE.base.shared.lift.export(out/key,runtime.body,q[0],t[0])
            heights = BASE.foot_heights(checks)
            ds[key] = dict(floor=checks["ground_penetration_mm"],foot_mm=heights.tolist(),clear=BASE.clear(checks))
        draw.text((12,top),title,font=font,fill=(246,246,246))
        for col,camera in enumerate(item["records"]):
            with Image.open(item["folder"]/camera["image"]) as captured:
                panel=captured.convert("RGB")
            if model is not None:
                panel=projection(panel,camera,gold,joints[:22].tolist())
            image.paste(panel,(512*col,top+24))
    image.save(out/"projection.png")
    write(out/"case.json",dict(id=case,donor=holder["id"],look=look,asset=asset["id"],mode=mode,measurements=ds))


def blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo,read

    root = HERE/"demo"
    asset = read(root/"case.json")["asset"]
    for label in LABELS:
        path = root/label
        export_demo(path/"mesh.npz",HERE/"furniture"/asset,path/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        blender()
    else:
        materialize()
