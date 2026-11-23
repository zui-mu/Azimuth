"""Export an illustrative matched lift and both unchanged RGB predictions."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def materialize():
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from amplitude_model import RESULTS
    from evidence_data import BASE,feet,labels
    from direct_model import digest,model_inputs,read,write
    from demo_evidence import projection
    from train_amplitude import rank

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path=RESULTS/"selection.json"
    measured=read(RESULTS/"evaluation.json")
    assert digest(path)==measured["selection_sha256"]
    modes=read(path)["modes"]
    name=min(("split_height","split_pair"),key=lambda key:rank(modes[key]["representative"]))
    data=measured["results"]["blind"]
    rows={r["id"]:r for r in read(HERE/"references/blind.json")["examples"]}

    def error(row):
        side=0 if row["action"]=="left" else 1
        return abs(row["metrics"]["feet_mm"][side]-rows[row["id"]]["height_mm"][row["action"]])

    cases=[(a,b) for a,b in zip(data["old_floor"]["cases"],data[name]["cases"],strict=True)
           if b["action"] in ("left","right")]
    old,new=max(cases,key=lambda p:(p[1]["complete"] and p[1]["planted"] and not (p[0]["complete"] and p[0]["planted"]),
                                     p[1]["collision_free"],error(p[0])-error(p[1])))
    assert (old["id"],old["look"])==(new["id"],new["look"])
    case,look=new["id"],new["look"]
    room=HERE/"captures"/look/"cases"/case/"views"
    original=sorted(read(room/"cameras.json"),key=lambda row:row["id"])
    registered=read(room/"registration.json")
    cameras=feet.local_cameras(original,registered["world_from_furniture"])
    gold=labels(HERE,rows[case])[2][:22]
    asset=feet.geometry(HERE/"furniture"/new["asset"])
    session,_,_=model_inputs()
    output=HERE/"demo"
    panel=Image.new("RGB",(1536,1270),(24,32,39))
    draw=ImageDraw.Draw(panel)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    draw.text((12,9),"Reference joints",font=font,fill=(15,215,240))
    draw.text((178,9),"Predicted joints",font=font,fill=(250,112,43))
    snapshots={}
    for i,(tag,title,row) in enumerate((("input","Input photos",None),("control","Original foot supervision",old),
                                       ("separated",f"Separate foot height targets ({name})",new))):
        top=36+409*i
        if row:
            q,t=torch.tensor(row["pose"]),torch.tensor(row["translation"])
            check,j=session.measurement(q,t,asset)
            torch.testing.assert_close(j[:22],torch.tensor(row["joints"]),atol=2e-6,rtol=0.)
            assert BASE.clear(check)==row["collision_free"]
            BASE.base.shared.lift.export(output/tag,session.body,q,t)
            snaps=BASE.foot_heights(check).tolist()
            snapshots[tag]=dict(foot_mm=snaps,floor_hit=row["floor_hit"],strict=row["complete"] and row["planted"])
            title+=f"    Left sole {snaps[0]:.1f} mm    Right sole {snaps[1]:.1f} mm"
        draw.text((12,top),title,font=font,fill=(246,246,246))
        for col,cam in enumerate(cameras):
            with Image.open(room/cam["image"]) as src:
                photo=src.convert("RGB")
            if row:
                photo=projection(photo,cam,gold,row["joints"])
            panel.paste(photo,(512*col,top+22))
    panel.save(output/"projection.png")
    write(output/"case.json",dict(id=case,look=look,asset=asset["id"],mode=name,
          expected_mm=rows[case]["height_mm"],geometry=snapshots))


def blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo,read

    root=HERE/"demo"
    asset=read(root/"case.json")["asset"]
    for name in ("control","separated"):
        path=root/name
        export_demo(path/"mesh.npz",HERE/"furniture"/asset,path/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        blender()
    else:
        materialize()
