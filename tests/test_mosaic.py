import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "skills/decode-mosaic-text/scripts"), str(ROOT / "examples")]
from make_demo import choose_font, make
from mosaic import image, inspect, run
from PIL import Image, ImageDraw, ImageFont
from model import weights
from raster import Raster


class TestGrid(unittest.TestCase):
    def test_stride_phase(self):
        x = np.arange(24)
        for stride in (1, 2, 3):
            for phase in range(stride):
                w = weights(x, np.array([phase]), 12, stride, phase)
                self.assertAlmostEqual(float((w @ x)[0]), x[phase:phase+12:stride].mean(), places=5)

    def test_fractional_pitch(self):
        w = weights(np.arange(100), np.array([4.3, 22.2, 40.1]), 17.9, 2, 1)
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-6)

    def test_phase_in_image_coordinates(self):
        rng = np.random.default_rng(87)
        img = np.zeros((100, 130, 3), np.uint8)
        img[5:95, 7:127] = rng.integers(0, 255, (9, 12, 3), dtype=np.uint8).repeat(10, 0).repeat(10, 1)
        result = inspect(img, [7, 5, 127, 95])
        for axis, phase in (("x", 7), ("y", 5)):
            self.assertEqual(result[axis][0]["period"], 10)
            self.assertEqual(result[axis][0]["phase"], phase)

    def test_blank_image(self):
        self.assertEqual(inspect(np.zeros((100, 90, 3)), None)["x"], [])


class TestEnglish(unittest.TestCase):
    def test_proportional_text(self):
        for name in ["arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
            try:
                font = ImageFont.truetype(name, 23)
                break
            except OSError:
                continue
        else:
            self.skipTest("no Latin test font")
        canvas = Image.new("L", (240, 48), 241)
        ImageDraw.Draw(canvas).text((9, 31), "Meet at West!", font=font, fill=21, anchor="ls")
        blocks = np.array(canvas).reshape(4, 12, 20, 12).mean((1, 3)).round()
        rgb = np.repeat(blocks.repeat(12, 0).repeat(12, 1)[:, :, None], 3, 2)
        spec = dict(grid=[0,0,20,4], origin=[9,31], jitter=.25,
                    tokens=[["Meet", "Meat", "meet"], [" ", "  "], "at ", ["West", "East"], ["!", "?"]])
        profile = dict(font=name, size=23, scale=1, bg=241, fg=21, block=[12,12])
        result = run(rgb, dict(profile=profile, lines=[spec]))["lines"][0]
        self.assertEqual(result["tested"], 24)
        self.assertEqual(result["ranked"][0]["text"], "Meet at West!")
        self.assertLess(result["ranked"][0]["rmse"], .6)
        self.assertEqual(result["status"], "separated_in_set")


class TestCases(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.font = os.environ.get("MOSAIC_TEST_FONT") or choose_font()
        self.doc = make(self.path, self.font)
        self.rgb = image(self.path / "synthetic.png")

    def test_anchor_calibration_and_held_out_lines(self):
        for stride in (1, 2):
            with self.subTest(stride=stride):
                doc = make(self.path, self.font, stride)
                result = run(image(self.path / doc["image"]), doc, detail=True)
                self.assertEqual(result["selected"], stride)
                a, b = result["lines"]
                self.assertEqual(a["tested"], 12)
                self.assertEqual(a["ranked"][0]["text"], "周末看展")
                self.assertEqual(b["ranked"][0]["text"], "请到B厅集合")
                self.assertLess(a["ranked"][0]["rmse"], 1)
                self.assertLess(b["ranked"][0]["rmse"], 1)

    def test_unseen_sampling_cannot_be_calibrated_with_only_clean_type(self):
        self.doc.pop("calibration")
        with self.assertRaisesRegex(ValueError, "sampling"):
            run(self.rgb, self.doc)

    def test_shift_sensitivity_and_beam(self):
        line = self.doc["lines"][0]
        line.update(jitter=.25, alphabet="天地日月周星海末看读明早")
        line.pop("choices")
        first = run(self.rgb, self.doc, beam=16)["lines"][0]
        self.assertEqual(len(first["shift_winners"]), 4)
        self.assertEqual(first["ranked"][0]["text"], "周末看展")
        self.assertLessEqual(first["tested"], 16)

    def test_solid_redaction(self):
        self.rgb = self.rgb.copy()
        self.rgb[96:132] = 30
        item = run(self.rgb, self.doc)["lines"][0]
        self.assertEqual(item["status"], "flat_or_opaque")
        self.assertEqual(item["ranked"], [])

    def test_unknown_content_cannot_choose_profile(self):
        self.doc.pop("anchors")
        self.doc.pop("calibration")
        with self.assertRaises(ValueError):
            run(self.rgb, self.doc)

    def test_width_gate_and_single_candidate(self):
        self.doc["lines"][1].update(width=400, width_tol=0)
        result = run(self.rgb, self.doc)["lines"][1]
        self.assertEqual(result["status"], "no_compatible_candidate")
        self.doc["lines"][1].pop("width")
        self.doc["lines"][1]["candidates"] = ["请到B厅集合"] * 3
        self.assertEqual(run(self.rgb, self.doc)["lines"][1]["status"], "single_candidate")

    def test_colliding_candidates(self):
        # Only the first two letters are visible in this crop.
        self.doc["lines"][0] = dict(grid=[12,96,4,3], origin=[19,125],
                                    candidates=["周末看展", "周末散步"])
        a = run(self.rgb, self.doc)["lines"][0]
        self.assertEqual(a["gap"], 0)
        self.assertEqual(a["status"], "ambiguous")

    def test_mask_and_bounds(self):
        spec = self.doc["lines"][0]
        spec.update(ignore=[[0,0]], samples=[[1,2,40,110]])
        a = run(self.rgb, self.doc, detail=True)["lines"][0]
        self.assertEqual(a["cells"], 29)
        self.assertEqual(a["observed"][0][0], -1)
        spec.update(samples=[[1,2,0,0]])
        with self.assertRaises(ValueError):
            run(self.rgb, self.doc)
        spec.update(grid=[0,0,999,3])
        with self.assertRaises(ValueError):
            run(self.rgb, self.doc)

    def test_noise_and_weak_evidence(self):
        self.doc["lines"][0].update(grid=[12, 96, 1, 2])
        self.doc["lines"][1].update(candidates=["松林深处", "另一个地点"])
        a, b = run(self.rgb, self.doc)["lines"]
        self.assertEqual(a["status"], "insufficient_cells")
        self.assertEqual(b["status"], "poor_fit")

    def test_mixed_width_search_guard(self):
        self.doc["lines"][0].update(pattern="周?看展", choices={"1":"B"})
        with self.assertRaises(ValueError):
            run(self.rgb, self.doc)

    @unittest.skipUnless(sys.platform == "win32", "Windows DirectWrite only")
    def test_windows_engine(self):
        r = Raster(dict(font="Microsoft YaHei", engine="directwrite", size=28))
        self.assertAlmostEqual(r.width("河"), 28)
        self.assertLess(r.width("C"), 28)
        self.assertGreater(r.glyph("河").sum(), 0)
        self.assertTrue(np.allclose(r.glyph("河")*16, np.round(r.glyph("河")*16)))


if __name__ == "__main__":
    unittest.main()
