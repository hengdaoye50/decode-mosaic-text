"""Geometry, forward projection and bounded search for a single line."""
import math
from itertools import product

import numpy as np

from raster import Raster


def gray(rgb, channel):
    if channel == "luma":
        return np.dot(rgb, [.299, .587, .114])
    return np.asarray(rgb, float)[..., {"r": 0, "g": 1, "b": 2}[channel]]


def estimate_axis(image, axis, origin, low=5, high=42):
    """Score edge alignments, penalizing sub-harmonics and one-edge 'grids'."""
    diff = np.max(np.abs(np.diff(image.astype(float), axis=axis)), axis=2)
    edge = np.median(diff, axis=1-axis)
    x = np.arange(1, len(edge) + 1) + origin
    weight = np.maximum(edge - max(np.median(edge), .5), 0)
    if not weight.any():
        return []
    peaks = np.where((weight > 0) & (weight >= np.r_[0, weight[:-1]]) &
                     (weight > np.r_[weight[1:], 0]))[0]
    if len(peaks) < 2:
        return []
    strengths = np.minimum(weight[peaks], 2 * np.median(weight[peaks]))
    candidates = []
    for step in range(low, min(high, len(x)) + 1):
        phase = np.arange(step)
        dist = np.abs((x[peaks, None] - phase + step/2) % step - step/2)
        agreement = np.maximum(0., 1. - dist / 1.8)
        hits = (dist <= 1).sum(0)
        score = (strengths @ agreement / strengths.sum()) * np.sqrt(
            np.minimum(1., hits * step / len(x)))
        best = int(score.argmax())
        if hits[best] >= 2:
            candidates.append(dict(period=step, phase=best, edges=int(hits[best]),
                                   score=round(float(score[best]), 4)))
    return sorted(candidates, key=lambda item: -item["score"])[:5]


def weights(coords, centers, pitch, stride, phase):
    """Box integration over selected samples, including partial boundary samples."""
    dx = coords[None, :] - np.asarray(centers)[:, None]
    # A stride-wide footprint begins on each sampled pixel.
    overlap = np.minimum(dx + stride, pitch) - np.maximum(dx, 0)
    return (np.maximum(overlap, 0) * ((coords % stride) == phase) / pitch).astype("f")


def read_cells(rgb, line, profile):
    x, y, cols, rows = line["grid"]
    bw, bh = line.get("block", profile.get("block", [18, 18]))
    if not all(isinstance(z, int) for z in (x, y, cols, rows, bw, bh)):
        raise ValueError("grid and block require integers")
    if min(bw, bh) < 3 or min(cols, rows) < 1 or x < 0 or y < 0:
        raise ValueError("invalid grid coordinates")
    if x + cols*bw > rgb.shape[1] or y + rows*bh > rgb.shape[0]:
        raise ValueError("grid extends outside the image")
    channel = line.get("channel", profile.get("channel", "luma"))
    pix = gray(rgb[y:y+bh*rows, x:x+bw*cols], channel)
    inset = min(bh, bw) // 4
    cells = pix.reshape(rows, bh, cols, bw).transpose(0, 2, 1, 3)
    if inset:
        cells = cells[:, :, inset:-inset, inset:-inset]
    target = np.median(cells, (2, 3))
    spread = np.median(np.abs(cells-target[:, :, None, None]), (2, 3))
    valid = spread <= line.get("max_mad", 5)
    for row, col, sx, sy in line.get("samples", []):
        if not (0 <= row < rows and 0 <= col < cols and
                x+col*bw <= sx < x+(col+1)*bw and y+row*bh <= sy < y+(row+1)*bh):
            raise ValueError("sample must be inside its cell")
        target[row, col] = gray(rgb[sy, sx], channel)
        valid[row, col] = True
    for row, col in line.get("ignore", []):
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError("ignore index outside grid")
        valid[row, col] = False
    return target, valid, spread


class Line:
    def __init__(self, rgb, profile, spec, raster=None):
        self.spec = spec
        self.raster = raster or Raster(profile)
        self.profile = profile
        self.x, self.baseline = spec["origin"]
        self.gx, self.gy, self.cols, self.rows = spec["grid"]
        self.obs, self.valid, self.mad = read_cells(rgb, spec, profile)
        config = {**profile, **spec}
        self.pitch = config.get("pitch", config.get("block", [18, 18]))
        self.step = int(config.get("stride", 1))
        self.phase = config.get("phase", [0, 0])
        self.offset = config.get("shift", [0., 0.])
        if self.step not in (1, 2, 3, 4) or min(self.pitch) < self.step:
            raise ValueError("invalid stride or pitch")
        if any(not isinstance(n, int) or not 0 <= n < self.step for n in self.phase):
            raise ValueError("phase should be integers between 0 and stride - 1")
        self.offset = np.array(self.offset) + np.array(config.get("adjust", [0., 0.]))
        self.bias = float(config.get("bias", 0))
        self.bg = float(config["bg"])
        fg = float(config["fg"])
        if abs(fg-self.bg) < 5:
            raise ValueError("text and background need contrast")
        self.lut = np.array(config.get("palette", [self.bg, fg]), float)
        if self.lut.ndim != 1 or len(self.lut) < 2 or not np.isfinite(self.lut).all():
            raise ValueError("palette needs at least two finite brightness values")
        if abs(self.bg-self.lut[0]) > .1 or abs(fg-self.lut[-1]) > .1:
            raise ValueError("palette endpoints must match bg and fg")
        self.target = self.obs - self.bg - self.bias
        self.count = int(self.valid.sum())
        self.noise = float(config.get("noise", 1.))
        if self.noise <= 0:
            raise ValueError("noise must be positive")
        self.reference = spec.get("width")
        self.tolerance = float(spec.get("width_tol", 2.))
        self.min_cells = int(config.get("min_cells", 4))
        self._cache = {}

    def reason(self):
        if self.count < max(2, self.min_cells):
            return "insufficient_cells"
        if np.ptp(self.obs[self.valid]) <= 2 * self.noise:
            return "flat_or_opaque"
        return None

    def projection(self, axis, lo, n):
        i = 0 if axis == "x" else 1
        start, count = (self.gx, self.cols) if not i else (self.gy, self.rows)
        edge = start + self.offset[i]
        return weights(np.arange(lo, lo+n), edge + np.arange(count)*self.pitch[i],
                       self.pitch[i], self.step, self.phase[i])

    def coverage(self, mask):
        return np.interp(mask, np.linspace(0, 1, len(self.lut)), self.lut) - self.bg

    def predict(self, text):
        """Repaint the entire line, including letters crossing a mosaic boundary."""
        if not text or len(text) > 256 or any(not c.isprintable() for c in text):
            raise ValueError("need one printable line of 1..256 characters")
        width = self.raster.measure(text)
        pad = 2 * self.raster.size + 4
        left = math.floor(self.x) - pad
        top = self.baseline - pad
        shape = (pad*2, math.ceil(width) + pad*2)
        if width < 0 or shape[0]*shape[1] > 10_000_000:
            raise ValueError("invalid or oversized raster")
        canvas = self.raster.paint(shape, text, self.x-left, self.baseline-top)
        px = self.projection("x", left, shape[1])
        py = self.projection("y", top, shape[0])
        return py @ self.coverage(canvas) @ px.T, width

    def score(self, text):
        prediction, width = self.predict(text)
        observed = self.valid
        delta = (prediction-self.target)[observed]
        if not len(delta):
            raise ValueError("no usable cells")
        return float(np.sqrt(np.mean(delta**2))), width, prediction

    def part(self, pos, choices):
        """Projection for each glyph in an equal-advance slot."""
        raster = self.raster
        left = int(self.x + pos*raster.size) - raster.pad
        top = self.baseline - raster.size - raster.pad
        if choices not in self._cache:
            batch = []
            py = self.projection("y", top, raster.size + 2*raster.pad)
            for char in choices:
                if abs(raster.width(char)-raster.size) > .05:
                    raise ValueError(f"non-square glyph {char!r}: use candidates for mixed widths")
                batch.append(py @ self.coverage(raster.glyph(char)))
            self._cache[choices] = np.array(batch, dtype=np.float32)
        data = self._cache[choices]
        return data @ self.projection("x", left, data.shape[-1]).T

    def search(self, beam):
        """Rank full-width hypotheses. Close each cell after its last contributor."""
        pat = self.spec["pattern"]
        if not 1 <= len(pat) <= 64 or int(self.x) != self.x:
            raise ValueError("search requires 1..64 fixed-width slots and an integer origin")
        alphabet = self.spec.get("alphabet")
        if alphabet == "gb2312":
            alphabet = "".join(bytes([a,b]).decode("gb2312", errors="ignore")
                               for a in range(176,216) for b in range(161,255))
        if not alphabet and "?" in pat and not self.spec.get("choices"):
            raise ValueError("supply alphabet or choices for ?")
        sets = []
        for i, ch in enumerate(pat):
            variants = self.spec.get("choices", {}).get(str(i), alphabet) if ch == "?" else ch
            if not isinstance(variants, str) or not 1 <= len(variants) <= 8000:
                raise ValueError("each slot needs 1..8000 possible glyphs")
            sets.append("".join(dict.fromkeys(variants)))
        if self.rows*self.cols > 1024 or not 1 <= beam <= 1024:
            raise ValueError("split large grids or reduce beam to 1..1024")
        total = sum(len(s) for s in set(sets))
        if total * self.raster.size * self.rows > 4_000_000 or max(map(len, sets)) * self.rows * self.cols > 12_000_000:
            raise ValueError("split large grids or reduce beam to 1..1024")
        # The last slot with ink in a column determines when its residual is final.
        last = np.full(self.cols, -1)
        for i, choices in enumerate(sets):
            possible = self.part(i, choices)
            last[np.any(abs(possible) > 1e-6, axis=(0, 1))] = i
        texts, residuals = [""], -self.target[None].copy()
        for i, choices in enumerate(sets):
            variants = self.part(i, choices)
            live = self.valid & (last[None, :] > i)
            closed = self.valid & ~live
            trials = []
            # Process small batches. Retain a lower bound on overshoot in shared cells.
            direction = np.sign(self.lut[-1]-self.bg)
            budget = max(1, 700000 // (len(texts)*self.rows*self.cols))
            for j in range(0, len(choices), budget):
                err = residuals[:, None] + variants[None, j:j+budget]
                cost = (err[:, :, closed]**2).sum(2)
                cost += (np.maximum(err[:, :, live]*direction, 0)**2).sum(2)
                indices = np.argsort(cost, axis=None, kind="stable")[:beam]
                u, v = np.unravel_index(indices, cost.shape)
                trials.extend((float(cost[a,b]), int(a), int(b+j)) for a,b in zip(u,v))
            keep = sorted(trials)[:beam]
            texts = [texts[a]+choices[b] for _,a,b in keep]
            residuals = np.stack([residuals[a]+variants[b] for _,a,b in keep])
        return texts

    def rank(self, candidates, top, beam):
        result = dict(id=self.spec.get("id"), cells=self.count,
                      excluded=int(self.valid.size-self.count), status=self.reason(),
                      ranked=[])
        if result["status"]:
            return result
        if "tokens" in self.spec:
            parts = self.spec["tokens"]
            if not isinstance(parts, list) or not parts or len(parts) > 64:
                raise ValueError("tokens requires 1..64 literal or alternative spans")
            spans = []
            for token in parts:
                opts = [token] if isinstance(token, str) else token
                if not isinstance(opts, list) or not opts or not all(isinstance(x, str) for x in opts):
                    raise ValueError("each token must be text or a non-empty list of strings")
                spans.append(list(dict.fromkeys(opts)))
            if math.prod(map(len, spans)) > 10000:
                raise ValueError("narrow the alternatives to at most 10000 combinations")
            candidates = list(candidates) + ["".join(seq) for seq in product(*spans)]
        if "pattern" in self.spec:
            candidates = list(candidates) + self.search(beam)
        scores = []
        rejected = 0
        for text in dict.fromkeys(candidates):
            if self.reference is not None and abs(self.raster.measure(text)-self.reference) > self.tolerance:
                rejected += 1
                continue
            rms, width, prediction = self.score(text)
            scores.append((rms, text, width, prediction))
        result["width_rejected"] = rejected
        result["tested"] = len(scores)
        if not scores:
            result["status"] = "no_compatible_candidate"
            return result
        scores.sort(key=lambda entry: (entry[0], entry[1]))
        best = scores[0][0]
        gap = scores[1][0] - best if len(scores) > 1 else None
        result["gap"] = round(gap, 4) if gap is not None else None
        if best > 3*self.noise:
            result["status"] = "poor_fit"
        elif gap is None:
            result["status"] = "single_candidate"
        elif gap <= self.noise:
            result["status"] = "ambiguous"
        else:
            result["status"] = "separated_in_set"
        for rms, text, width, pred in scores[:top]:
            error = np.where(self.valid, abs(pred-self.target), -1)
            worst = np.unravel_index(error.argmax(), error.shape)
            result["ranked"].append(dict(text=text, rmse=round(rms, 4), width=round(width, 3),
                                         worst_rc=list(map(int, worst)), max_error=round(float(error[worst]), 3)))
        jitter = float(self.spec.get("jitter", 0))
        if jitter > 0 and len(scores) > 1:
            if jitter > 2:
                raise ValueError("jitter must be at most two pixels")
            original = self.offset
            winners = []
            try:
                for delta in ((-jitter, 0), (jitter, 0), (0, -jitter), (0, jitter)):
                    self.offset = original + delta
                    winners.append(min((self.score(s)[0], s) for _, s, _, _ in scores)[1])
            finally:
                self.offset = original
            result["shift_winners"] = winners
            if result["status"] == "separated_in_set" and any(s != scores[0][1] for s in winners):
                result["status"] = "unstable"
        return result
