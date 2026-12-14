"""No GPU, VGGT model or external photos required."""
from contextlib import chdir
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import import_views as pipeline


def prediction(frames, args):
    n, h, w, _ = frames.shape
    extr = np.tile(np.eye(4)[:3], (n, 1, 1))
    extr[:, 0, 3] = np.arange(n) * .2
    k = np.tile([[600., 0., w/2], [0., 600., h/2], [0., 0., 1.]], (n, 1, 1))
    depth = np.full((n, h, w), 4., dtype=np.float32)
    return extr, k, depth, np.ones_like(depth), .25


def photos(folder):
    folder.mkdir()
    for i in (10, 2, 4, 5, 6):
        Image.new("RGB", (40, 30), color=(i, 2, 4)).save(folder / f"{i}.PNG")
    # EXIF 6 rotates clockwise. The left red stripe should become a top stripe.
    im = Image.new("RGB", (30, 40), color="blue")
    im.paste("red", (0, 0, 15, 40))
    exif = Image.Exif()
    exif[274] = 6
    im.save(folder / "1.jpg", exif=exif, quality=100)


def fake_command(command, check):
    out = Path(command[command.index("--out") + 1])
    out.mkdir()
    products = ["gaussians.pt", "fit.json"] if command[1] == "src/fit.py" else [f"{i}.npz" for i in range(6)]
    for name in products:
        (out / name).write_bytes(b"mock")


class ImportViews(unittest.TestCase):
    def test_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "photos"
            photos(folder)
            files = pipeline.inventory(folder)
            self.assertEqual([f["name"] for f in files][:2], ["1.jpg", "2.PNG"])
            result = pipeline.read_images(folder, files)
            self.assertEqual(result.shape, (6, 378, 504, 3))
            self.assertGreater(result[0, 50, 200, 0], 245)
            self.assertGreater(result[0, -50, 200, 2], 245)
            (folder / "1.jpg").unlink()
            with self.assertRaises(ValueError):
                pipeline.inventory(folder)

    def test_common_scale_and_degenerate(self):
        pose, k, depth, conf, _ = prediction(np.zeros((6, 3, 4, 3)), None)
        depth[0, 0, 0] = np.nan
        normalized, z, validity, scale, baseline = pipeline.normalize(pose, k, depth, conf)
        self.assertEqual(scale, .25)
        self.assertGreater(baseline, 0.)
        self.assertEqual(z[0, 0, 0], 0.)
        self.assertEqual(validity[0, 0, 0], 0.)
        np.testing.assert_allclose(normalized[:, 0, 3], pose[:, 0, 3] * scale)
        self.assertTrue(np.all(z[z > 0] == 1))
        pose[:, 0, 3] = 0
        with self.assertRaises(ValueError):
            pipeline.normalize(pose, k, depth, conf)

    def test_import_fit_resume_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), \
                patch.object(pipeline, "predict", side_effect=prediction) as predict, \
                patch.object(pipeline.subprocess, "run", side_effect=fake_command) as build:
            photos(Path("photos"))
            args = pipeline.parse_args(["--scene", "desk", "--images", "photos", "--build", "--max-points", "60"])
            pipeline.run(args)
            pipeline.run(args)
            self.assertEqual(predict.call_count, 1)
            self.assertEqual(build.call_count, 2)
            out = Path("outputs/stage3/desk")
            self.assertTrue((out / "fit/gaussians.pt").exists())
            self.assertEqual(len(list((out / "regions").glob("*.npz"))), 6)
            with np.load("data/stage3/desk/cameras.npz") as cams, np.load(out / "vggt6.npz") as init:
                np.testing.assert_array_equal(cams["train"], np.arange(6))
                self.assertEqual(len(cams["test"]), 0)
                self.assertEqual(cams["w2c"].shape, (6, 4, 4))
                np.testing.assert_array_equal(cams["w2c"], init["w2c"])
                np.testing.assert_array_equal(cams["K"], init["K"])
                self.assertEqual(init["xyz"].shape, (60, 3))
                self.assertEqual(set(init["source"]), set(range(6)))
            args.steps = 3
            with self.assertRaises(FileExistsError):
                pipeline.run(args)
            args.steps = 1200
            Image.new("RGB", (30, 40), "black").save("photos/10.PNG")
            with self.assertRaises(FileExistsError):
                pipeline.run(args)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(predict.call_count, 1)

    def test_foreign_scene_and_bad_name(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.object(pipeline, "predict") as predict:
            photos(Path("photos"))
            args = pipeline.parse_args(["--scene", "../desk", "--images", "photos"])
            with self.assertRaises(ValueError):
                pipeline.run(args)
            args.scene = "desk"
            old = Path("outputs/stage3/desk")
            old.mkdir(parents=True)
            (old / "old.txt").write_text("previous")
            with self.assertRaises(FileExistsError):
                pipeline.run(args)
            self.assertEqual((old / "old.txt").read_text(), "previous")
            predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
