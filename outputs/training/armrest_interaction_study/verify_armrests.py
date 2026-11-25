"""Replay pilot reference poses and exercise palm detector counterexamples."""
import json
import numpy as np
import torch

from armrest_reference import (
    ACTIONS, HERE, ROOT, SIDES, BodyModel, assess_mesh, furniture, load_pose, measure_palms,
    mesh, palm_regions, physical_pass, write,
)


def main():
    torch.set_num_threads(3)
    body = BodyModel(ROOT/"model/smplx/SMPLX_NEUTRAL.npz")
    regions = palm_regions(body)
    assets = {level: furniture.geometry(HERE/"furniture"/("armchair_"+level))
              for level in ("low", "high")}
    rows = json.loads((HERE/"references/pilot.json").read_text())["examples"]
    assert len(rows) == len({r["id"] for r in rows}) == 20
    records = {}
    for row in rows:
        level = row["furniture"].split("_")[-1]
        asset = assets[level]
        folder = HERE/"references/cases"/row["id"]/"reference"
        q,t = load_pose(folder/"pose.npz")
        v,j = mesh(body,q,t)
        with np.load(folder/"mesh.npz",allow_pickle=False) as stored:
            np.testing.assert_allclose(v,stored["vertices"],atol=2e-6,rtol=0)
            np.testing.assert_allclose(j,stored["joints"],atol=2e-6,rtol=0)
            np.testing.assert_array_equal(body.faces,stored["faces"])
        physics = assess_mesh(v,body.faces,asset,body.template)
        assert physical_pass(physics), row["id"]
        feet = [gap for pair in physics["feet_gap_mm"].values() for gap in pair.values()]
        assert all(-.1 <= gap <= 5 for gap in feet), (row["id"],feet)
        palms = measure_palms(v,asset,regions)
        assert all(report["contact"] == (row["action"]==side+"_rest") for side,report in palms.items())
        records[row["family"],row["action"],level] = (palms,physics,v,j,q,t)
    pairs = []
    for fam in sorted({r["family"] for r in rows}):
        for action in ACTIONS:
            low = records[fam,action,"low"]
            high = records[fam,action,"high"]
            dz = {side:(high[0][side]["palm_z_m"]-low[0][side]["palm_z_m"])*1000 for side in SIDES}
            if action.endswith("_rest"):
                side = action.split("_")[0]
                assert 47 <= dz[side] <= 53, (fam,action,dz)
            else:
                np.testing.assert_array_equal(low[4], high[4])
                np.testing.assert_array_equal(low[5], high[5])
            if action.endswith("_reach"):
                side = action.split("_")[0]
                wrist = 20 if side == "left" else 21
                neutral = records[fam,"neutral","low"][3]
                assert low[3][wrist,1]-neutral[wrist,1] > .15, (fam,action)
            pairs.append(dict(family=fam,action=action,palm_displacement_mm=dz))

    # These synthetic displacements are detector unit checks, not training examples.
    asset = assets["low"]
    for side in SIDES:
        supported = records["pilot_01",side+"_rest","low"][2]
        region_indices = np.concatenate(list(regions[side].values()))
        for label,offset in (("hover", [0,0,.04]), ("past_end", [0,.25,0]),
                             ("under_surface",[0,0,-.04]), ("past_side",[.12,0,0])):
            shifted = supported.copy()
            shifted[region_indices] += offset
            assert not measure_palms(shifted,asset,regions)[side]["contact"], label
        # A single contact patch, with the other two clearly hovering, is insufficient.
        shifted = supported.copy()
        shifted[np.concatenate([regions[side]["heel"],regions[side]["radial"]]),2] += .03
        assert not measure_palms(shifted,asset,regions)[side]["contact"]
        swapped = {s: dict(patches) for s,patches in regions.items()}
        swapped[side]["radial"], swapped[side]["ulnar"] = regions[side]["ulnar"], regions[side]["radial"]
        assert not measure_palms(supported,asset,swapped)[side]["contact"]

    physics = [x[1] for x in records.values()]
    all_seats = [g for record in physics for g in record["seat_gap_mm"].values()]
    all_feet = [g for record in physics for foot in record["feet_gap_mm"].values() for g in foot.values()]
    report = dict(examples=len(records),families=2,supported_hands=8,noncontact_hands=32,
        detector_negative_controls=12,complete_mesh_physics_pass=len(records),
        max_furniture_sampled_penetration_mm=max(r["maximum_sampled_penetration_mm"] for r in physics),
        max_ground_penetration_mm=max(r["ground_penetration_mm"] for r in physics),
        seat_gap_mm=[min(all_seats),max(all_seats)],feet_gap_mm=[min(all_feet),max(all_feet)],pairs=pairs)
    write(HERE/"references/pilot_verification.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
