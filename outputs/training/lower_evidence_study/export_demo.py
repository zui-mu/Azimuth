"""Expose a matched blind triplet and its unchanged first predictions."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ("previous_locator","trained_locator","reference")
CAPTIONS = ("Previous RGB locator","Trained RGB locator","Reference points (diagnostic only)")


def build():
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from evidence_data import BASE, feet, labels, read
    from direct_model import model_inputs, write
    from demo_evidence import projection

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    r = read(HERE/"results/evaluation.json")["results"]["blind"]
    views = zip(*(r[name]["cases"] for name in GROUPS),strict=True)
    picked = max(views,key=lambda v:(v[1]["complete"] and not v[0]["complete"],
                                      v[1]["planted"] and not v[0]["planted"],
                                      v[0]["floor_hit"]-v[1]["floor_hit"]))
    case,look,asset_name = (picked[1][k] for k in ("id","look","asset"))
    assert all((item["id"],item["look"])==(case,look) for item in picked)
    asset = feet.geometry(HERE/"furniture"/asset_name)
    runtime,_,_ = model_inputs()
    manifest = next(row for row in read(HERE/"references/blind.json")["examples"] if row["id"]==case)
    gold = labels(HERE,manifest)[2][:22]
    folder = HERE/"captures"/look/"cases"/case/"views"
    cameras = sorted(read(folder/"cameras.json"),key=lambda c:c["id"])
    reg = read(folder/"registration.json")
    local = feet.local_cameras(cameras,reg["world_from_furniture"])
    out = HERE/"demo"
    image = Image.new("RGB",(1536,1690),(25,33,41))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    draw.text((14,8),"Blender reference joints",font=font,fill=(15,215,240))
    draw.text((240,8),"Predicted joints",font=font,fill=(250,112,43))
    for index,title in enumerate(("Input photos",*CAPTIONS)):
        top = 35+410*index
        if index:
            tag, row = GROUPS[index-1],picked[index-1]
            q,t = torch.tensor(row["pose"]),torch.tensor(row["translation"])
            checks,joints = runtime.measurement(q,t,asset)
            torch.testing.assert_close(joints[:22],torch.tensor(row["joints"]),atol=2e-6,rtol=0.)
            assert BASE.clear(checks)==row["collision_free"]
            BASE.base.shared.lift.export(out/tag,runtime.body,q,t)
            title += f"   ·   Floor penetration {row['floor_hit']:.1f} mm"
        draw.text((14,top),title,font=font,fill=(246,246,246))
        for col,cam in enumerate(local):
            with Image.open(folder/cam["image"]) as source:
                photo=source.convert("RGB")
            if index:
                photo=projection(photo,cam,gold,picked[index-1]["joints"])
            image.paste(photo,(col*512,top+23))
    image.save(out/"projection.png")
    write(out/"case.json", dict(id=case,look=look,asset=asset_name,groups=dict(zip(GROUPS,picked,strict=True))))


def export_blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo, read

    root = HERE/"demo"
    asset = read(root/"case.json")["asset"]
    for group in GROUPS:
        folder = root/group
        export_demo(folder/"mesh.npz",HERE/"furniture"/asset,folder/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        export_blender()
    else:
        build()
