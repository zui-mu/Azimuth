"""Export a held-out reconstruction plus its paired diagnostic on the same photos."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPORTS = ("previous","normal","swapped")


def materialize():
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from seat_supervision import RESULTS,follow,capture,candidate,load_start,source_states
    from evidence_data import BASE,FEATURES,labels
    from pose_evidence import conditioned,load_locator
    from direct_model import decode,digest,model_inputs,read,write
    from demo_evidence import projection
    from train_seat import rank

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    selected = RESULTS/"selection.json"
    verdict = read(RESULTS/"evaluation.json")
    assert digest(selected)==verdict["selection_sha256"]
    selected_modes = read(selected)["modes"]
    mode = min(("real_seat","both_seats"),key=lambda name:rank(selected_modes[name]["representative"]))
    recons = verdict["results"]["blind"]
    comparison = recons[mode]
    previous_stats = recons["previous_paired"]
    locator = load_locator(read(follow.EVIDENCE/"results/locator_selection.json"))
    runtime,source,norm = model_inputs()
    data,_,signals = capture(runtime,locator,HERE,"blind")
    normal = conditioned(data,signals["trained_locator"])
    keys = {(x["row"]["id"],x["look"]):i for i,x in enumerate(data.items)}
    old,heads,bases,prior,_ = source_states()
    initial = load_start(source,prior["seed"],old,heads,bases)
    net = candidate(source,selected_modes[mode]["representative"],old,heads,bases)
    variants = comparison["swap_contact"]["cases"]
    picked = max(variants,key=lambda value:(
        value["both_physical"] and not previous_stats["cases"][keys[value["id"],value["look"]]]["complete"],
        value["both_physical"],value["both_seats"],value["swapped_lift_correct"]))
    a = keys[picked["id"],picked["look"]]
    b = keys[picked["donor"],picked["look"]]
    source_case, donor_case = data.items[a],data.items[b]
    asset = data.assets[source_case["row"]["furniture"]]
    original = normal.tokens[a:a+1]
    switched = torch.cat((original[...,:FEATURES],normal.tokens[b:b+1,...,FEATURES:]),dim=-1)
    gold = labels(HERE,source_case["row"])[2][:22]
    output = HERE/"demo"
    panel = Image.new("RGB",(1536,1700),(25,33,41))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    draw.text((12,8),"Reference joints in these photos",font=font,fill=(15,215,240))
    draw.text((290,8),"Predicted joints",font=font,fill=(250,112,43))
    details = {}
    lines = (("input","Input photos",None,None),
             ("previous","Previous paired training",initial,original),
             ("normal",f"Seat-supervised output ({mode})",net,original),
             ("swapped",f"Same photos with {donor_case['row']['action']} lift cues (diagnostic)",net,switched))
    for i,(key,name,model,tokens) in enumerate(lines):
        top = 36+411*i
        if model is not None:
            with torch.no_grad():
                q,t,raw=decode(model,tokens,norm)
                geometry,joints=runtime.measurement(q[0],t[0],asset)
            if key!="swapped":
                saved = (previous_stats if key=="previous" else comparison)["cases"][a]
                torch.testing.assert_close(raw[0],torch.tensor(saved["raw_69"]),atol=3e-6,rtol=0.)
            gap = BASE.seat_gap(geometry)
            feet = BASE.foot_heights(geometry).tolist()
            name += f"   ·   Seat gap {gap:.1f} mm" if gap is not None else ""
            BASE.base.shared.lift.export(output/key,runtime.body,q[0],t[0])
            details[key] = dict(gap_mm=gap,feet_mm=feet,floor_mm=geometry["ground_penetration_mm"],
                                collision_free=BASE.clear(geometry))
        draw.text((12,top),name,font=font,fill=(246,246,246))
        for col,camera in enumerate(source_case["records"]):
            with Image.open(source_case["folder"]/camera["image"]) as handle:
                photo=handle.convert("RGB")
            if model is not None:
                photo=projection(photo,camera,gold,joints[:22].tolist())
            panel.paste(photo,(512*col,top+24))
    panel.save(output/"projection.png")
    write(output/"case.json",dict(id=picked["id"],donor=picked["donor"],look=picked["look"],
          asset=asset["id"],mode=mode,measurements=details))


def blender():
    sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
    from render_cases import export_demo,read

    root = HERE/"demo"
    asset = read(root/"case.json")["asset"]
    for mode in EXPORTS:
        folder = root/mode
        export_demo(folder/"mesh.npz",HERE/"furniture"/asset,folder/"scene.blend")


if __name__=="__main__":
    if "--blender" in sys.argv:
        blender()
    else:
        materialize()
