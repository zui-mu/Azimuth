"""Export a fixed matched blind example at the two extreme heights."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CASE = "01_reach"
LOOK = "varied"
HEIGHTS = (400,470)
MODES = ("C_control","seat","lower","both")
NAMES = ("C continued","Seat loss","Lower-body prediction","Both changes")


def render_overlay():
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from assess_height import checked_checkpoint
    from direct_data import labels
    from direct_model import BASE, decode, digest, feet, model_inputs, read, write
    from demo_evidence import projection
    from height_model import MODES as flags

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    runtime,source,normals = model_inputs()
    lock = HERE/"results/selection.json"
    verdict = read(HERE/"results/evaluation.json")
    assert verdict["weights_sha256"] == digest(lock)
    choices = read(lock)["modes"]
    results = verdict["results"]["blind"]
    reference = read(HERE/"references/blind.json")["examples"]
    models = {key:checked_checkpoint(source,choices[key]["representative"],flags[key][1]) for key in MODES}
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    panel = Image.new("RGB",(1024,2110),(24,32,40))
    draw = ImageDraw.Draw(panel)
    draw.text((14,9),"Reference joints",font=font,fill=(15,215,240))
    draw.text((177,9),"Reconstructed joints",font=font,fill=(250,112,43))
    output = HERE/"demo"
    summary = {}
    for col,height in enumerate(HEIGHTS):
        asset_id = f"bench_height_blind_{height}"
        case = f"{asset_id}_{CASE}"
        manifest = next(x for x in reference if x["id"]==case)
        asset = feet.geometry(HERE/"furniture"/asset_id)
        location = HERE/"captures"/LOOK/"cases"/case/"views"
        records = sorted(read(location/"cameras.json"),key=lambda x:x["id"])
        registration = read(location/"registration.json")
        cameras = feet.local_cameras(records,registration["world_from_furniture"])
        tokens = runtime.tokens(location,cameras,asset)[None]
        gold = labels(HERE,manifest)[2][:22]
        with Image.open(location/records[1]["image"]) as photo:
            image = photo.convert("RGB")
        x = col*512
        draw.text((x+12,38),f"Input image  ·  {height} mm",font=font,fill=(249,249,249))
        panel.paste(image,(x,62))
        summary[str(height)] = dict(id=case,asset=asset_id,look=LOOK,models={})
        for idx,(name,title) in enumerate(zip(MODES,NAMES,strict=True),1):
            row = next(r for r in results[name]["cases"] if r["id"]==case and r["look"]==LOOK)
            with torch.no_grad():
                q,t,raw = decode(models[name],tokens,normals)
                check,_ = runtime.measurement(q[0],t[0],asset)
            torch.testing.assert_close(raw[0],torch.tensor(row["raw_69"]),atol=3e-6,rtol=0.)
            assert row["collision_free"]==BASE.clear(check)
            BASE.base.shared.lift.export(output/str(height)/name,runtime.body,q[0],t[0])
            top = 38+410*idx
            text = f"{title}   ·   Floor penetration {row['floor_hit']:.1f} mm"
            draw.text((x+12,top),text,font=font,fill=(249,249,249))
            panel.paste(projection(image.copy(),cameras[1],gold,row["joints"]),(x,top+24))
            summary[str(height)]["models"][name] = dict(floor_mm=row["floor_hit"],planted=row["planted"],
                seat_intersection=row["intersecting_triangles"]>0,pose_pass=row["metrics"]["good"],passed=row["complete"])
    panel.save(output/"height_comparison.png")
    write(output/"case.json",summary)


def export_blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo, read

    output = HERE/"demo"
    for height, metadata in read(output/"case.json").items():
        for mode in MODES:
            path = output/height/mode
            export_demo(path/"mesh.npz",HERE/"furniture"/metadata["asset"],path/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        export_blender()
    else:
        render_overlay()
