"""Show a selected reconstruction from each held-out furniture kind."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def compare():
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from mix_model import RESULTS
    from evidence_data import BASE,feet,labels
    from direct_model import digest,model_inputs,read,write
    from demo_evidence import projection
    from train_mix import rank

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    path=RESULTS/"selection.json"
    selected=read(path)
    measured=read(RESULTS/"evaluation.json")
    assert measured["selection_sha256"]==digest(path)
    preferred=min(("mixed","mixed_floor"),key=lambda m:rank(selected["modes"][m]["representative"]))
    scores=measured["results"]["blind"]
    baseline=scores["seat_baseline"]["cases"]
    candidate=scores[preferred]["cases"]
    references={r["id"]:r for r in read(HERE/"references/blind.json")["examples"]}
    runtime,_,_=model_inputs()
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    examples={}
    for kind in ("bench","bed"):
        variants=((x,y) for x,y in zip(baseline,candidate,strict=True) if references[y["id"]]["kind"]==kind)
        first,second=max(variants,key=lambda p:(
            p[1]["complete"] and not p[0]["complete"],
            p[1]["collision_free"] and not p[0]["collision_free"],
            p[0]["floor_hit"]-p[1]["floor_hit"]))
        case,look,asset_name=(second[k] for k in ("id","look","asset"))
        assert (first["id"],first["look"])==(case,look)
        folder=HERE/"captures"/look/"cases"/case/"views"
        records=sorted(read(folder/"cameras.json"),key=lambda r:r["id"])
        registration=read(folder/"registration.json")
        cameras=feet.local_cameras(records,registration["world_from_furniture"])
        goal=labels(HERE,references[case])[2][:22]
        asset=feet.geometry(HERE/"furniture"/asset_name)
        output=HERE/"demo"/kind
        image=Image.new("RGB",(1536,1270),(25,33,41))
        draw=ImageDraw.Draw(image)
        draw.text((12,8),"Reference joints",font=font,fill=(15,215,240))
        draw.text((178,8),"Predicted joints",font=font,fill=(250,112,43))
        for n,(tag,title,row) in enumerate((("input","Input photos",None),("previous","Previous seat-supervised head",first),
                                           ("trained",f"Mixed-furniture head ({preferred})",second))):
            top=36+409*n
            if row:
                q,t=torch.tensor(row["pose"]),torch.tensor(row["translation"])
                check,joints=runtime.measurement(q,t,asset)
                torch.testing.assert_close(joints[:22],torch.tensor(row["joints"]),atol=2e-6,rtol=0.)
                assert BASE.clear(check)==row["collision_free"]
                BASE.base.shared.lift.export(output/tag,runtime.body,q,t)
                title+=f"    Floor penetration {row['floor_hit']:.1f} mm"
            draw.text((12,top),title,font=font,fill=(246,246,246))
            for i,camera in enumerate(cameras):
                with Image.open(folder/camera["image"]) as source:
                    photo=source.convert("RGB")
                if row:
                    photo=projection(photo,camera,goal,row["joints"])
                image.paste(photo,(i*512,top+22))
        image.save(output/"projection.png")
        examples[kind]=dict(id=case,look=look,asset=asset_name,model=preferred,
                            measurements={tag:{k:r[k] for k in ("floor_hit","seat_gap_mm","complete","planted")}
                                          for tag,r in (("previous",first),("trained",second))})
    write(HERE/"demo/cases.json",examples)


def blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo,read

    for kind,row in read(HERE/"demo/cases.json").items():
        for key in ("previous","trained"):
            output=HERE/"demo"/kind/key
            export_demo(output/"mesh.npz",HERE/"furniture"/row["asset"],output/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        blender()
    else:
        compare()
