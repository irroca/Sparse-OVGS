"""Serialize a fitted 3DGS and its per-Gaussian selection fields for the WebGL editor."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    data = np.asarray(value, dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("Editor data must be finite")
    return data


def _encoded(value):
    return base64.b64encode(_array(value).tobytes(order="C")).decode("ascii")


def encode_scores(scores):
    """Map max(.15, peak/2) to slider value .50 for a single text query."""
    scores = _array(scores)
    if scores.ndim != 1 or not scores.size:
        raise ValueError("Expected a nonempty vector of per-Gaussian scores")
    return _encoded(np.clip(scores / max(.30, float(scores.max())), 0., 1.))


def export(model, features, queries, scores, path, first=0):
    """Write window.OVGS to path. first is a zero-based position in the camera list."""
    xyz, quat, scale, alpha, rgb = map(_array, model["gaussians"])
    features, scores = _array(features), _array(scores)
    n = len(xyz)
    if (not n or xyz.shape != (n, 3) or quat.shape != (n, 4) or scale.shape != (n, 3)
            or rgb.shape != (n, 3) or alpha.shape not in ((n,), (n, 1))):
        raise ValueError("Invalid shapes for fitted Gaussians")
    if features.ndim != 2 or features.shape[0] != n or not features.shape[1]:
        raise ValueError("Expected one instance feature vector per Gaussian")
    if scores.shape != (n, len(queries)) or not all(isinstance(q, str) for q in queries):
        raise ValueError("Expected one score per Gaussian and text query")
    # gsplat stores wxyz. Columns of R are the principal axes in world coordinates.
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    axes = rotation * scale[:, None, :]
    cov = axes @ axes.transpose(0, 2, 1)
    i, j = np.triu_indices(3)
    rgba = np.column_stack((rgb, alpha))
    # Normalize nonzero vectors before cosine lookup, preserving unseen zero rows.
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    unit = np.divide(features, norm, out=np.zeros_like(features), where=norm > 0)

    k, w2c = _array(model["K"]), _array(model["w2c"])
    ids = model["ids"]
    names = model.get("names", [f"frame_{int(idx):05d}.png" for idx in ids])
    count = len(ids)
    if (k.shape != (count, 3, 3) or w2c.shape != (count, 4, 4)
            or len(names) != count or not 0 <= first < count):
        raise ValueError("Invalid camera data or initial view index")
    views = [dict(name=str(names[v]), K=k[v].ravel().tolist(), w2c=w2c[v].ravel().tolist())
             for v in range(count)]
    views.insert(0, views.pop(first))
    scene = dict(name=str(model["scene"]), width=int(model["width"]), height=int(model["height"]),
                 n=n, xyz=_encoded(xyz), cov=_encoded(cov[:, i, j]), rgba=_encoded(rgba),
                 features=_encoded(unit), dim=features.shape[1], views=views,
                 queries=[dict(text=q, scores=encode_scores(scores[:, col])) for col, q in enumerate(queries)])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "scene.js"
        with pending.open("w", encoding="utf-8") as stream:
            stream.write("window.OVGS=")
            json.dump(scene, stream, allow_nan=False, separators=(",", ":"))
            stream.write(";\n")
        pending.replace(path)
    return path
