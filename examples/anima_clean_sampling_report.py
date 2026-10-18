"""Render a completed clean-sampling probe and measure image differences."""

import argparse
import json
from pathlib import Path


ARMS = ("euler40", "euler80", "euler160", "tail52")
TITLES = ("Euler 40", "Euler 80", "Euler 160", "40 + clean tail: 52 evaluations")


def display_image(path):
    from PIL import Image

    with Image.open(path) as source:
        if source.mode == "RGBA":
            return Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("RGB")
        return source.convert("RGB").copy()


def difference(first, second):
    import numpy as np
    from skimage.metrics import structural_similarity

    a, b = (np.asarray(value).astype(np.float64) / 255 for value in (first, second))
    mse = float(((b-a)**2).mean())
    return {"mse": mse, "mae_255": float(abs(b-a).mean()*255),
            "psnr_db": None if mse == 0 else float(-10*np.log10(mse)),
            "ssim": float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rois", type=Path)
    args = parser.parse_args()
    from PIL import Image, ImageDraw, ImageFont

    output = args.output
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    if not report.get("completed"):
        raise ValueError("Generation has not completed")
    rois = json.loads(args.rois.read_text(encoding="utf-8")) if args.rois else {}
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    metrics = {"reference": "Euler160 is a higher-step comparison, not ground truth or proof of convergence.",
               "display": "RGBA composited on white; raw PNGs retained", "cases": {}}

    def draw_columns(draw, top):
        for col, (arm, title) in enumerate(zip(ARMS, TITLES)):
            x = 12 + col * (cell + 12)
            key = report["cases"][0]["label"] + "_" + arm
            final = report["generations"][key]["sigmas"][-2]
            draw.text((x, top), title, font=small, fill="white")
            draw.text((x, top+23), f"Last evaluation sigma={final:.6f}", font=small, fill="#bdcad8")

    images = {}
    for case in report["cases"]:
        label = case["label"]
        images[label] = {arm: display_image(output / f"{label}_{arm}.png") for arm in ARMS}
        metrics["cases"][label] = {}
        for arm in ARMS:
            result = {}
            for reference in ("euler160", "euler40"):
                values = {"full_frame": difference(images[label][reference], images[label][arm])}
                for roi_name, box in rois.get(label, {}).items():
                    values[roi_name] = difference(images[label][reference].crop(box), images[label][arm].crop(box))
                result["versus_" + reference] = values
            metrics["cases"][label][arm] = result
    for cell, filename in ((448, "matrix.png"), (1024, "matrix_full_resolution.png")):
        header, row_label, gap = 238, 34, 12
        sheet = Image.new("RGB", (4*cell+5*gap, header+len(report["cases"])*(cell+row_label+gap)+46), "#171b21")
        draw = ImageDraw.Draw(sheet)
        lines = [
            f"Run184 checkpoint step {report['checkpoint_step']} | sha256 {report['checkpoint_sha256'][:16]}",
            "Anima flat ssDiT: 28 blocks, patch2, N=1024, D=2048 | U-Net / SDXL-like / refiner OFF",
            "Qwen-Image 2.1 VAE: 64ch / 16x | native normalized latent [1,64,1,64,64]; bridge80ch | full decode",
            f"1024x1024 | Euler | CFG {report['guidance_scale']} | seed {report['seed']} | {report['attention_requested']} (masked calls native) | TF32 OFF",
            "FP32 weights/state/CFG/Euler/VAE; BF16 DiT | identical frozen weights, text and CUDA FP32 noise",
            "Tail52: preserve first 36 intervals; split final 4 intervals (t<=0.259758) into 4 each",
            f"Full-frame cells shown at {100*cell/1024:.2f}% | raw PNGs + prompts + sigma lists: report.json",
        ]
        for i, line in enumerate(lines):
            draw.text((12, 8+25*i), line, font=font, fill="white")
        draw_columns(draw, 187)
        for row, case in enumerate(report["cases"]):
            y = header + row*(cell+row_label+gap)
            draw.text((12, y), case["character"].replace("\\", "") + " | same full-body prompt", font=font, fill="white")
            for col, arm in enumerate(ARMS):
                image = images[case["label"]][arm]
                if cell != 1024:
                    image = image.resize((cell, cell), Image.Resampling.LANCZOS)
                sheet.paste(image, (gap+col*(cell+gap), y+row_label))
        draw.text((12, sheet.height-34), "Training continued concurrently. Each column is freshly generated from the same fixed checkpoint.", font=small, fill="#bdcad8")
        sheet.save(output / filename)

    cell = 320
    for roi_name in ("face", "clothing", "background"):
        if not rois:
            break
        header, row_label, gap = 116, 46, 12
        sheet = Image.new("RGB", (4*cell+5*gap, header+len(report["cases"])*(cell+row_label+gap)), "#171b21")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f"{roi_name.title()} detail | fixed 160x160 ROI, 2x nearest-neighbor enlargement", font=font, fill="white")
        draw.text((12, 34), f"Step {report['checkpoint_step']}, seed {report['seed']} | same geometry/codec/precision as matrix.png", font=small, fill="#bdcad8")
        draw_columns(draw, 63)
        for row, case in enumerate(report["cases"]):
            label = case["label"]
            box = rois[label][roi_name]
            assert box[2]-box[0] == box[3]-box[1] == 160
            y = header+row*(cell+row_label+gap)
            draw.text((12, y), f"{case['character'].replace(chr(92), '')} | ROI {box}", font=small, fill="white")
            for col, arm in enumerate(ARMS):
                crop = images[label][arm].crop(box).resize((cell, cell), Image.Resampling.NEAREST)
                sheet.paste(crop, (gap+col*(cell+gap), y+row_label))
        sheet.save(output / f"{roi_name}_detail_matrix.png")
    metrics["rois"] = rois
    (output / "differences.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved full-frame/detail matrices and differences.json to", output.resolve())
    for label, values in metrics["cases"].items():
        print(label, "tail52 versus40:", json.dumps(values["tail52"]["versus_euler40"]))


if __name__ == "__main__":
    main()
