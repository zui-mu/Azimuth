"""Change one visible factor at a time in the frozen fresh Eevee cases."""

import argparse
from pathlib import Path
import sys

from mathutils import Vector


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_appearance_cases as capture


VARIANTS = {
    "standard": "fresh_eevee_standard",
    "material_only": "fresh_eevee_material_only",
    "light_only": "fresh_eevee_light_only",
}


def configure_lights(scene):
    # Match the light recipe in warm_directional_eevee, with the original materials.
    lights = (
        ("Key", (-2.0, 2.8, 3.0), 860., 2.3, (1., .83, .67)),
        ("Fill", (2.4, 1.1, 1.6), 280., 2.8, (.67, .79, 1.)),
        ("Rim", (1.2, -2.5, 2.1), 470., 2.0, (.92, .97, 1.)),
    )
    target = Vector((0., .16, .33))
    for name, position, power, size, color in lights:
        light = scene.objects[name]
        light.location = position
        light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()
        light.data.energy, light.data.size, light.data.color = power, size, color


def configure_materials(scene, actor):
    # Keep the original lights, and match the warm-directional material recipe.
    capture.appearance_material(actor.data.materials[0], (.30, .37, .43, 1.), .78)
    floor = scene.objects["Preview ground"]
    capture.appearance_material(floor.data.materials[0], (.34, .27, .20, 1.), .88)


def run(variant):
    study = capture.STUDY
    original_plan_path = study / "captures/fresh_eevee/capture_plan.json"
    original_plan = capture.read_json(original_plan_path)
    output = study / "captures" / VARIANTS[variant]
    metadata_path = output / "diagnostic_recipe.json"
    metadata = {"changed_factor": variant,
                "lights": "warm_directional" if variant == "light_only" else "original",
                "body_and_floor_materials": "warm_directional" if variant == "material_only" else "original",
                "original_fresh_eevee_plan_sha256": capture.digest(original_plan_path),
                "recipe_sha256": capture.digest(Path(__file__))}
    if metadata_path.exists() and capture.read_json(metadata_path) != metadata:
        raise ValueError(f"Diagnostic render settings changed in {output}")
    output.mkdir(parents=True, exist_ok=True)
    capture.write_json(metadata_path, metadata)

    original_add_human = capture.add_human

    def add_human(scene, vertices, faces):
        actor = original_add_human(scene, vertices, faces)
        if variant == "light_only":
            configure_lights(scene)
        elif variant == "material_only":
            configure_materials(scene, actor)
        return actor

    # The original renderer and fingerprints remain intact. Scene changes apply
    # only inside this variant, after it loads a clean copy of chair.blend.
    capture.add_human = add_human
    try:
        records = original_plan["camera_records"]
        capture.render(study / "new_reference", output, [r["capture"] for r in records], records,
                       "BLENDER_EEVEE", "diagnostic_" + variant, {"test"})
    finally:
        capture.add_human = original_add_human


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    for mode in args.variants:
        run(mode)
