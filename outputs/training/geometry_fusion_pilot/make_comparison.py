"""Compose the validation inputs and the identically framed Blender renders."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEMO = Path(__file__).resolve().parent / "results" / "demo"
FONT = Path("C:/Windows/Fonts/msyh.ttc")


def label(draw, xy, text, size, color):
    draw.text(xy, text, font=ImageFont.truetype(str(FONT), size), fill=color)


def panel(sheet, source, rectangle):
    x, y, width, height = rectangle
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    sheet.paste(image, (x + (width - image.width) // 2, y + (height - image.height) // 2))


def main():
    metrics = json.loads((DEMO / "metrics.json").read_text(encoding="utf-8"))
    width, height = 1088, 1037
    sheet = Image.new("RGB", (width, height), "#f4f5f6")
    draw = ImageDraw.Draw(sheet)
    label(draw, (30, 16), f"留出验证姿态 · {metrics['pose_id']}", 29, "#172631")
    label(draw, (30, 59), "三张输入图", 19, "#455864")
    columns = (30, 379, 728)
    for x, camera in zip(columns, metrics["camera_ids"]):
        panel(sheet, DEMO / "input" / "images" / f"{camera}.png", (x, 88, 330, 156))
        label(draw, (x, 249), camera, 17, "#455864")

    variants = (("reference", "参考姿态"), ("baseline", "原模型"), ("geometry", "相机几何模型"))
    for x, (variant, title) in zip(columns, variants):
        label(draw, (x, 287), title, 24, "#172631")
        if variant == "reference":
            detail = "Blender 合成真值"
        else:
            error = metrics["models"][variant]["mesh_mpvpe_mm"]
            detail = f"平均顶点误差 {error:.1f} mm"
        label(draw, (x, 322), detail, 17, "#455864")
        panel(sheet, DEMO / f"{variant}_front.png", (x, 352, 330, 330))
        panel(sheet, DEMO / f"{variant}_side.png", (x, 692, 330, 330))
    destination = DEMO / "comparison.png"
    sheet.save(destination)
    print(destination)


if __name__ == "__main__":
    main()
