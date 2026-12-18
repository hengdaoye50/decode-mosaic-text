"""Minimal IDWriteFactory2 grayscale rendering of horizontal, unshaped glyphs."""
import ctypes as ct
import uuid

import numpy as np

P, U, I, F = ct.c_void_p, ct.c_uint32, ct.c_int32, ct.c_float
ref = ct.byref


def call(obj, slot, types=(), *args):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(P))).contents
    fn = ct.WINFUNCTYPE(I, P, *types)(table[slot])
    status = fn(obj, *args)
    if status < 0:
        raise OSError(f"DirectWrite method {slot} failed: 0x{status & 0xffffffff:08X}")


class Run(ct.Structure):
    _fields_ = [("face", P), ("size", F), ("count", U), ("indices", P),
                ("advances", P), ("offsets", P), ("sideways", I), ("direction", U)]


class Face:
    def __init__(self, family, size):
        if not hasattr(ct, "windll"):
            raise ValueError("DirectWrite needs Windows. Use the pillow engine with a local font file.")
        self.size = size
        self.owned = []
        iid = uuid.UUID("0439fc60-ca44-4994-8dee-3a9af7b732ec").bytes_le
        self.factory = self.alloc()
        create = ct.windll.dwrite.DWriteCreateFactory
        create.argtypes = [U, P, P]
        create.restype = I
        if create(0, iid, ref(self.factory)) < 0:
            raise OSError("IDWriteFactory2 unavailable")
        collection = self.alloc()
        call(self.factory, 3, (P, I), ref(collection), 0)
        index, found = U(), I()
        call(collection, 5, (ct.c_wchar_p, P, P), family, ref(index), ref(found))
        if not found.value:
            raise ValueError(f"font family unavailable: {family}")
        family_obj, font, self.face = self.alloc(), self.alloc(), self.alloc()
        call(collection, 4, (U, P), index, ref(family_obj))
        call(family_obj, 7, (U, U, U, P), 400, 5, 0, ref(font))
        call(font, 13, (P,), ref(self.face))
        # IDWriteFontFace::GetMetrics returns void.
        metrics = (ct.c_ushort * 10)()
        table = ct.cast(self.face, ct.POINTER(ct.POINTER(P))).contents
        ct.WINFUNCTYPE(None, P, P)(table[8])(self.face, ref(metrics))
        self.units = metrics[0]

    def alloc(self):
        obj = P()
        self.owned.append(obj)
        return obj

    def close(self):
        while self.owned:
            obj = self.owned.pop()
            if obj.value:
                call(obj, 2)

    def __del__(self):
        if getattr(self, "owned", None):
            self.close()

    def index(self, c):
        result = ct.c_ushort()
        call(self.face, 11, (P, U, P), ref(U(ord(c))), 1, ref(result))
        if not result.value:
            raise ValueError(f"missing glyph {c!r} in DirectWrite font")
        return result

    def width(self, c):
        metrics = (I * 7)()
        call(self.face, 10, (P, U, P, I), ref(self.index(c)), 1, ref(metrics), 0)
        return metrics[1] * self.size / self.units

    def mask(self, c, x, y):
        idx, analysis = self.index(c), P()
        run = Run(self.face, self.size, 1, ct.addressof(idx), None, None, 0, 0)
        # NATURAL_SYMMETRIC, NATURAL, DEFAULT, GRAYSCALE.
        call(self.factory, 30, (P, P, U, U, U, U, F, F, P),
             ref(run), None, 5, 0, 0, 1, x, y, ref(analysis))
        try:
            rect = (I * 4)()
            call(analysis, 3, (U, P), 0, ref(rect))
            l, t, r, b = rect
            a = np.zeros((b-t, r-l), dtype=np.uint8)
            if a.size:
                call(analysis, 4, (U, P, P, U), 0, ref(rect), a.ctypes.data, a.size)
            return np.rint(a.astype(np.float32) / 16) / 16, l, t
        finally:
            call(analysis, 2)
