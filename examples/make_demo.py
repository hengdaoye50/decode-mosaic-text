"""Generate synthetic pixelated text and a local case; no external data needed."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def choose_font():
    for path in ("C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).is_file():
            return path
    raise ValueError("Pass --font with the path of a local Chinese font.")


def make(folder, font_path, stride=2):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    font_path = str(Path(font_path).resolve())
    font = ImageFont.truetype(font_path, 24)
    paper = Image.new("L", (256, 206), 240)
    draw = ImageDraw.Draw(paper)
    draw.text((16, 30), "蓝色书签", font=font, anchor="ls", fill=24)
    lines = ["海边散步", "周末看展", "请到B厅集合"]
    grids = []
    for j, text in enumerate(lines):
        y = 44 + j * 52
        draw.text((19, y+29), text, font=font, anchor="ls", fill=24)
        grids.append(dict(origin=[19, y+29], grid=[12, y, 10 if j < 2 else 14, 3]))
    # Independent fixture: direct block means on native Pillow output.
    a = np.array(paper)
    for item in grids:
        x, y, w, h = item["grid"]
        for row in range(y, y+h*12, 12):
            for col in range(x, x+w*12, 12):
                tile = a[row:row+12, col:col+12]
                tile[:] = round(tile[::stride, ::stride].mean())
    Image.fromarray(a).save(folder / "synthetic.png")
    doc = dict(image="synthetic.png", profile=dict(
        font=font_path, engine="pillow", size=24, scale=1, block=[12,12],
        bg=240, fg=24, noise=1),
        anchors=[dict(box=[16,5,112,37], origin=[16,30], text="蓝色书签")],
        trials=[dict(size=22, stride=1), dict(stride=1), dict(stride=2)],
        calibration=[dict(**grids[0], text=lines[0])],
        lines=[
            dict(**grids[1], id="fixed", pattern="周??展",
                 choices={"1": "六日末", "2": "办逛看观"}),
            dict(**grids[2], id="mixed",
                 candidates=["请到A厅集合", "请到B厅集合", "请到D厅集合", "请到大厅集合"])
        ])
    (folder / "case.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--font", help="path to a CJK font with 24-pixel full-width Chinese")
    ap.add_argument("--out", type=Path, default=Path("demo-local"))
    args = ap.parse_args()
    if any((args.out / name).exists() for name in ["synthetic.png", "case.json"]):
        ap.error("choose a fresh --out directory to keep existing demo files")
    make(args.out, args.font or choose_font())
    print(args.out / "case.json")
