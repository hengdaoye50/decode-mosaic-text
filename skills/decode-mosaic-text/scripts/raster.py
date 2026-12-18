"""Local, baseline-relative glyph masks. Nothing is read outside the chosen font."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Raster:
    """One glyph at a time, with quarter-pixel positioning and optional antialias LUT."""

    def __init__(self, opts):
        self.size = int(opts["size"])
        if not 5 <= self.size <= 192:
            raise ValueError("size should be 5..192 pixels")
        self.engine = opts.get("engine", "pillow")
        self.layout = opts.get("layout", "run" if self.engine == "pillow" else "glyph")
        if self.layout not in ("run", "glyph") or (self.engine == "directwrite" and self.layout != "glyph"):
            raise ValueError("use glyph for DirectWrite, run or glyph for Pillow")
        self.advance = opts.get("advances", {})
        self.offsets = opts.get("offsets", {})
        if self.layout == "run" and (self.advance or self.offsets):
            raise ValueError("per-character adjustments need layout=glyph")
        self.scale = int(opts.get("scale", 4))
        if self.scale not in (1, 2, 4, 8):
            raise ValueError("scale must be 1, 2, 4 or 8")
        if self.engine == "directwrite":
            from winfont import Face
            self.face = Face(opts["font"], self.size)
        elif self.engine == "pillow":
            self.font = ImageFont.truetype(str(opts["font"]), self.size * self.scale,
                                           index=int(opts.get("index", 0)))
            # Reject unsupported characters instead of ranking identical tofu boxes.
            missing = self.font.getmask("\U0010ffff")
            self.missing = (missing.size, bytes(missing))
        else:
            raise ValueError("engine must be pillow or directwrite")
        self.pad = self.size // 2 + 2

    @lru_cache(maxsize=8192)
    def width(self, ch):
        if ch in self.advance:
            return float(self.advance[ch])
        if self.engine == "directwrite":
            return self.face.width(ch)
        return self.font.getlength(ch) / self.scale

    @lru_cache(maxsize=4096)
    def glyph(self, ch, phase=0):
        """Return a 0..1 coverage mask. Its baseline is at pad + size."""
        n, pad = self.size, self.pad
        w, h = n * 2 + pad * 2, n + pad * 2
        xo, yo = self.offsets.get(ch, [0, 0])
        fx = float(xo) + phase / 4
        if self.engine == "directwrite":
            src, left, top = self.face.mask(ch, fx, yo)
            a = np.zeros((h, w), np.float32)
            x, y = pad + left, pad + n + top
            if src.size:
                if min(x, y) < 0 or x + src.shape[1] > w or y + src.shape[0] > h:
                    raise ValueError(f"glyph outside raster: {ch!r}")
                a[y:y+src.shape[0], x:x+src.shape[1]] = src
            return a
        self.check(ch)
        s = self.scale
        canvas = Image.new("L", (w*s, h*s))
        ImageDraw.Draw(canvas).text((round((pad + fx)*s), round((pad+n+yo)*s)),
                                    ch, fill=255, font=self.font, anchor="ls")
        arr = np.asarray(canvas, dtype=np.float32) / 255
        if s > 1:
            arr = (arr >= .5).reshape(h, s, w, s).mean((1, 3), dtype=np.float32)
        return arr

    def place(self, text, x, baseline):
        for ch in text:
            pos, phase = divmod(round(x * 4), 4)
            yield pos - self.pad, baseline - self.size - self.pad, self.glyph(ch, phase)
            x += self.width(ch)

    @lru_cache(maxsize=8192)
    def check(self, ch):
        raw = self.font.getmask(ch)
        if not ch.isspace() and (raw.size, bytes(raw)) == self.missing:
            raise ValueError(f"missing glyph {ch!r} in selected font")

    def measure(self, text):
        if self.layout == "run":
            return self.font.getlength(text) / self.scale
        return sum(self.width(ch) for ch in text)

    def paint(self, shape, text, x, baseline):
        if self.layout == "run":
            for ch in text:
                self.check(ch)
            h, w = shape
            s = self.scale
            if h*w*s*s > 24_000_000:
                raise ValueError("split long text or reduce scale")
            canvas = Image.new("L", (w*s, h*s))
            ImageDraw.Draw(canvas).text((round(x*s), round(baseline*s)), text,
                                        fill=255, font=self.font, anchor="ls")
            mask = np.asarray(canvas, dtype=np.float32) / 255
            if s == 1:
                return mask
            return (mask >= .5).reshape(h, s, w, s).mean((1, 3), dtype=np.float32)
        a = np.zeros(shape, dtype=np.float32)
        for left, top, g in self.place(text, x, baseline):
            x0, x1 = max(left, 0), min(left+g.shape[1], shape[1])
            y0, y1 = max(top, 0), min(top+g.shape[0], shape[0])
            if x1 > x0 and y1 > y0:
                view = a[y0:y1, x0:x1]
                np.maximum(view, g[y0-top:y1-top, x0-left:x1-left], out=view)
        return a
