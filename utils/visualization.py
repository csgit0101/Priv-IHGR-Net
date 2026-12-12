from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def local_deviation(clean, original, valid):
    return (clean[..., -4:, :] - original[..., -4:, :]).square().mean(dim=-1).masked_fill(
        ~valid[..., None], float("nan"),
    )


def save_gei_comparison(path, rows, target, reconstructions, indices):
    columns = ["Target GEI", *reconstructions]
    side, tile_width, tile_height = 140, 108, 168
    image = Image.new("RGB", (side + len(columns) * tile_width, 28 + len(indices) * tile_height), "white")
    draw = ImageDraw.Draw(image)
    for column, title in enumerate(columns):
        draw.text((side + column * tile_width, 8), title, fill="black")
    for line, index in enumerate(indices):
        top = 28 + line * tile_height
        draw.text((8, top + 10), rows[index].sequence_id, fill="black")
        values = [target[index], *(item[index] for item in reconstructions.values())]
        for column, gei in enumerate(values):
            pane = Image.fromarray((np.asarray(gei).clip(0, 1) * 255).astype(np.uint8))
            pane = pane.resize((88, 128), Image.Resampling.NEAREST)
            image.paste(pane, (side + column * tile_width, top))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_local_case(path, sequence_id, x, valid, aligned, shuffled, reliability, contribution, deviations, shuffled_deviations):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    foreground = np.stack([region.mean(axis=(1, 2)) for region in np.split(x, 4, axis=1)], axis=1)
    foreground[~valid] = np.nan
    np.savez_compressed(
        path, sequence_id=sequence_id, valid=valid, foreground=foreground,
        risk_aligned=aligned.T, risk_shuffled=shuffled.T, raw_reliability=reliability.T, contribution=contribution.T,
        deviation_aligned=deviations.T, deviation_shuffled=shuffled_deviations.T,
    )

    palettes = np.array([[44, 15, 69], [61, 98, 141], [54, 165, 131], [235, 223, 70]])
    panels = (
        ("Foreground strips", foreground.T, 1.0), ("Aligned risk", aligned.T, 1.0),
        ("Shuffled risk", shuffled.T, 1.0), ("Aligned local deviation", deviations.T, 0.122),
        ("Shuffled local deviation", shuffled_deviations.T, 0.122),
    )
    output = Image.new("RGB", (510, 475), "white")
    draw = ImageDraw.Draw(output)
    for panel, (title, values, high) in enumerate(panels):
        top = panel * 94
        scaled = np.nan_to_num(np.clip(values / high, 0, 1)) * (len(palettes) - 1)
        color = np.stack([np.interp(scaled, np.arange(len(palettes)), palettes[:, k]) for k in range(3)], axis=-1)
        color[:, ~valid] = [220, 220, 220]
        plot = Image.fromarray(color.astype(np.uint8)).resize((450, 60), Image.Resampling.NEAREST)
        draw.text((30, top + 5), title, fill="black")
        output.paste(plot, (30, top + 24))
    output.save(path.with_suffix(".png"))
