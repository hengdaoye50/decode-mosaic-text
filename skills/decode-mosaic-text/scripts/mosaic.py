"""Measure a screenshot, calibrate common parameters, rank candidate lines locally."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from model import Line, Raster, estimate_axis, gray


def image(path):
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise ValueError("crop a smaller region without scaling before analysis")
        return np.asarray(im.convert("RGB"))


def inspect(rgb, box):
    h, w = rgb.shape[:2]
    left, top, right, bottom = box or (0, 0, w, h)
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("roi must be inside the image")
    area = rgb[top:bottom, left:right]
    return dict(size=[w, h], roi=[left, top, right, bottom],
                x=estimate_axis(area, 1, left), y=estimate_axis(area, 0, top))


def anchor_error(rgb, profile, anchor, raster):
    """Score only pixels that were explicitly marked visible."""
    x0, y0, x1, y1 = anchor["box"]
    if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
        raise ValueError("anchor box outside image")
    conf = {**profile, **anchor}
    target = gray(rgb[y0:y1, x0:x1], conf.get("channel", "luma"))
    x, base = anchor["origin"]
    a = raster.paint(target.shape, anchor["text"], x-x0, base-y0)
    levels = conf.get("palette", [conf["bg"], conf["fg"]])
    pred = np.interp(a, np.linspace(0, 1, len(levels)), levels)
    if np.ptp(target) <= 2:
        raise ValueError("visible anchor has no contrast")
    return float(np.mean((target-pred)**2))


def run(rgb, doc, top=5, beam=64, detail=False):
    base = doc["profile"]
    overrides = doc.get("trials", [{}])
    anchors = doc.get("anchors", [])
    known = doc.get("calibration", [])
    if not overrides or not 1 <= top <= 100:
        raise ValueError("need profiles and top within 1..100")
    if len(overrides) > 1 and not (anchors or known):
        raise ValueError("use independent anchors or known calibration lines before selecting a trial")
    if not known and len(overrides) > 1:
        sampling = ("block", "pitch", "shift", "stride", "phase", "bias", "adjust")
        settings = {tuple(str(tr.get(k, base.get(k))) for k in sampling) for tr in overrides}
        if len(settings) > 1:
            raise ValueError("sampling trials need a known pixelated calibration line")
    trials = []
    for idx, opts in enumerate(overrides):
        prof = {**base, **opts}
        raster = Raster(prof)
        a = [anchor_error(rgb, prof, item, raster) for item in anchors]
        b = []
        for item in known:
            line = Line(rgb, prof, item, raster)
            if line.reason():
                raise ValueError("calibration region has insufficient information")
            error, _, _ = line.score(item["text"])
            b.append(error**2)
        trials.append(dict(index=idx, visible_rmse=float(np.sqrt(np.mean(a))) if a else None,
                           known_rmse=float(np.sqrt(np.mean(b))) if b else None,
                           loss=float(np.sqrt(np.mean(a+b))) if a or b else None))
    trials.sort(key=lambda tr: tr["loss"] or 0.)
    index = trials[0]["index"]
    prof = {**base, **overrides[index]}
    raster = Raster(prof)
    rows = []
    for item in doc.get("lines", []):
        line = Line(rgb, prof, item, raster)
        candidates = item.get("candidates", [])
        if not isinstance(candidates, list):
            raise ValueError("candidates must be an array of strings")
        result = line.rank(candidates, top, beam)
        if detail:
            result["observed"] = np.where(line.valid, line.obs, -1).round(3).tolist()
            if result["ranked"]:
                prediction, _ = line.predict(result["ranked"][0]["text"])
                result["predicted"] = (prediction + line.bg + line.bias).round(3).tolist()
        rows.append(result)
    return dict(selected=index, trials=trials, lines=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    inspect_cmd = commands.add_parser("inspect", help="estimate periods and absolute phases")
    inspect_cmd.add_argument("input", type=Path)
    inspect_cmd.add_argument("--roi", nargs=4, type=int, metavar=("LEFT","TOP","RIGHT","BOTTOM"))
    rank_cmd = commands.add_parser("rank", help="evaluate a local JSON case")
    rank_cmd.add_argument("case", type=Path)
    rank_cmd.add_argument("--top", type=int, default=5)
    rank_cmd.add_argument("--beam", type=int, default=64)
    rank_cmd.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    try:
        if args.action == "inspect":
            result = inspect(image(args.input), args.roi)
        else:
            doc = json.loads(args.case.read_text(encoding="utf-8-sig"))
            base = args.case.resolve().parent
            for opts in [doc["profile"], *doc.get("trials", [])]:
                if "font" in opts and (base / opts["font"]).is_file():
                    opts["font"] = str(base / opts["font"])
            result = run(image(base / doc["image"]), doc, args.top, args.beam, args.detail)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
