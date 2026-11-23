"""Export untouched one-pass meshes and matched reprojection panels."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODES = ("A", "B", "C", "D")


def out_for(stage):
    return (HERE/"pilot" if stage=="pilot" else HERE)/"demo"


def render_panel(stage):
    from PIL import Image,ImageDraw,ImageFont
    import torch
    from local_data import captures, engine, starts
    from assess_local import stage_path, load_checkpoint
    from contact_model import MODES, with_geometry
    from direct_model import BASE, feet, digest, read, write
    from demo_evidence import projection
    from assess_margin import evaluate

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    root = stage_path(stage)
    lock = root/"results/selection.json"
    evaluation = read(root/"results/evaluation.json")
    assert digest(lock) == evaluation["selection_sha256"]
    groups = read(lock)["modes"]
    seed = groups["D"]["representative"]["seed"]
    runtime, source, norm, locator = engine()
    data = with_geometry(captures(runtime,locator,((root,"val" if stage=="pilot" else "blind"),))[0][0])
    chosen = {}
    starting = starts()
    results = {}
    for mode in MODES:
        chosen[mode] = next(w for w in groups[mode]["trials"] if w["seed"]==seed)
        model=load_checkpoint(source,runtime,norm,starting,root,chosen[mode])
        results[mode]=evaluate(runtime,model,norm,data)
    def physical(row):
        return row["collision_free"] and row["seat_supported"]
    def joint(row):
        if not row["complete"] or not row["planted"]:
            return False
        if row["action"] not in ("left","right"):
            return True
        feet_gap = row["metrics"]["feet_mm"]
        index = int(row["action"]=="right")
        return feet_gap[index]-feet_gap[1-index]>=8.
    examples=[(i,a,d) for i,(a,d) in enumerate(zip(results["A"]["cases"],results["D"]["cases"],strict=True))
              if data.items[i]["row"]["pair_type"]=="near"]
    i,_,_ = max(examples, key=lambda triplet: (
        joint(triplet[2]) and not joint(triplet[1]), joint(triplet[2]),
        physical(triplet[2]) and not physical(triplet[1]),
        triplet[2]["complete"], physical(triplet[2]),
        triplet[1]["floor_hit"]-triplet[2]["floor_hit"]))
    item = data.items[i]
    asset = feet.geometry(root/"furniture"/item["row"]["furniture"])
    output = out_for(stage)
    output.mkdir(exist_ok=True)
    image_samples = []
    for camera in item["records"]:
        with Image.open(item["folder"]/camera["image"]) as photo:
            image_samples.append(photo.convert("RGB"))
    wh = image_samples[0].size
    width,height=wh
    margin=42
    panel=Image.new("RGB",(3*width,5*(height+margin)),(21,29,41))
    draw=ImageDraw.Draw(panel)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",20)
    checks={}
    tracks = data.joints[i,:22]
    for row,key in enumerate(("input",*MODES)):
        top=row*(height+margin)
        if key!="input":
            est=results[key]["cases"][i]
            check,j=runtime.measurement(torch.tensor(est["pose"]),torch.tensor(est["translation"]),asset)
            assert BASE.clear(check)==est["collision_free"]
            torch.testing.assert_close(j[:22],torch.tensor(est["joints"]),atol=2e-6,rtol=0.)
            BASE.base.shared.lift.export(output/key,runtime.body,torch.tensor(est["pose"]),
                                         torch.tensor(est["translation"]))
            checks[key]=dict(action=est["metrics"]["good"], physical=physical(est), joint=joint(est), collision=est["collision_free"],
                left_mm=est["metrics"]["feet_mm"][0],right_mm=est["metrics"]["feet_mm"][1],
                seat_mm=est["seat_gap_mm"],floor_penetration_mm=est["floor_hit"])
            text=f"{key}     collision check: {'pass' if checks[key]['collision'] else 'fail'}      foot gap L/R: {checks[key]['left_mm']:.1f} / {checks[key]['right_mm']:.1f} mm"
        else:
            text="Inputs     cyan: reference joints     orange: predicted joints"
        draw.text((14,top+9),text,font=font,fill=(250,250,250))
        for col,(cam,photo) in enumerate(zip(item["records"],image_samples,strict=True)):
            view=photo if key=="input" else projection(photo,cam,tracks,est["joints"])
            panel.paste(view,(width*col,top+margin))
    panel.save(output/"projection.png")
    write(output/"case.json",dict(id=item["row"]["id"], look=item["look"], asset=asset["id"],seed=seed,checks=checks))


def blender(stage):
    import bpy
    import numpy as np
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo,read
    demo=out_for(stage)
    root=demo.parent
    asset=root/"furniture"/read(demo/"case.json")["asset"]
    for mode in MODES:
        folder=demo/mode
        scene=folder/"scene.blend"
        export_demo(folder/"mesh.npz",asset,scene)
        bpy.ops.wm.open_mainfile(filepath=str(scene))
        with np.load(folder/"mesh.npz") as expected:
            points=expected["vertices"]
        humans = [obj for obj in bpy.context.scene.objects if obj.type=="MESH" and len(obj.data.vertices)==10475]
        assert len(humans)==1 and points.shape==(10475,3)
        print(mode,"reopened 10475 body vertices",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
    parser.add_argument("stage",choices=("pilot","formal"))
    parser.add_argument("--blender",action="store_true")
    opts=parser.parse_args(args)
    (blender if opts.blender else render_panel)(opts.stage)

