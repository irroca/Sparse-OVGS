import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from export_editor import encode_scores, export


def decode(encoded):
    return np.frombuffer(base64.b64decode(encoded, validate=True), dtype="<f4")


class ExportEditor(unittest.TestCase):
    def test_threshold(self):
        scores = torch.tensor([-.05, 0., .075, .15, .2], requires_grad=True)
        np.testing.assert_allclose(decode(encode_scores(scores)), [0., 0., .25, .5, 2/3], rtol=1e-6)
        scores = torch.tensor([.4, .8, .01])
        np.testing.assert_allclose(decode(encode_scores(scores)), [.5, 1., .0125])
        np.testing.assert_array_equal(decode(encode_scores(torch.zeros(3))), np.zeros(3))
        for invalid in (torch.zeros(2, 1), torch.empty(0), torch.tensor([float("nan")])):
            with self.assertRaises(ValueError):
                encode_scores(invalid)

    def test_round_trip(self):
        xyz = torch.tensor([[.3, .4, 1.], [.4, .6, 2.]])
        # +45 degrees around Z rotates diag(4,1,9) to [[2.5,1.5],[1.5,2.5]] in XY.
        quat = torch.tensor([[1., 0., 0., 0.], [np.cos(np.pi/8), 0., 0., np.sin(np.pi/8)]])
        scale = torch.tensor([[1., 2., 3.], [2., 1., 3.]])
        alpha = torch.tensor([.12, .87])
        rgb = torch.tensor([[1., 0., .2], [.1, 1., .3]])
        k = torch.eye(3).repeat(2, 1, 1)
        k[1, 0, 2] = 252.
        poses = torch.eye(4).repeat(2, 1, 1)
        poses[1, 1, 3] = 3.
        model = dict(gaussians=(xyz, quat, scale, alpha, rgb), K=k, w2c=poses, ids=[12, 31],
                     scene="茶桌", width=504, height=378)
        features = torch.zeros(2, 16)
        features[0, :2] = torch.tensor([3., 4.])
        scores = torch.tensor([[.5, 0.], [1., .15]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested/scene.js"
            export(model, features, ["cup", "茶"], scores, path, first=1)
            raw = path.read_text()
            self.assertTrue(raw.startswith("window.OVGS=") and raw.endswith(";\n"))
            data = json.loads(raw.removeprefix("window.OVGS=").removesuffix(";\n"))
            with self.assertRaises(ValueError):
                export(model, features, ["cup"], scores, path)
            self.assertEqual(path.read_text(), raw)
        self.assertEqual((data["name"], data["width"], data["height"], data["n"], data["dim"]),
                         ("茶桌", 504, 378, 2, 16))
        self.assertEqual(data["views"][0]["name"], "frame_00031.png")
        self.assertEqual(data["views"][0]["K"][2], 252.)
        self.assertEqual(data["views"][0]["w2c"][7], 3.)
        np.testing.assert_allclose(decode(data["xyz"]).reshape(2, 3), xyz)
        np.testing.assert_allclose(decode(data["cov"]).reshape(2, 6),
                                   [[1, 0, 0, 4, 0, 9], [2.5, 1.5, 0, 2.5, 0, 9]], atol=1e-6)
        np.testing.assert_allclose(decode(data["rgba"]).reshape(2, 4), np.column_stack((rgb, alpha)))
        feats = decode(data["features"]).reshape(2, 16)
        np.testing.assert_allclose(feats[0, :2], [.6, .8])
        self.assertFalse(feats[1].any())
        self.assertEqual(data["queries"][1]["text"], "茶")
        np.testing.assert_array_equal(decode(data["queries"][0]["scores"]), [.5, 1.])
        np.testing.assert_array_equal(decode(data["queries"][1]["scores"]), [0., .5])


if __name__ == "__main__":
    unittest.main()
