"""Post-hoc same-category confusion on co-annotated pairs in a single image."""
import numpy as np


PAIRS = (
    ("rubber duck with hat", "rubber duck with buoy"),
    ("red toy chair", "green toy chair"),
    ("red apple", "green apple"),
    ("dark cup", "frog cup"),
    ("large clamp", "extra large clamp"),
)
_PARTNER = {a: b for pair in PAIRS for a, b in (pair, pair[::-1])}


def distractor(query):
    """Return the other exact dataset label, or None for an unpaired query."""
    return _PARTNER.get(query)


def _mask(field):
    return field >= max(.15, .5 * float(field.max()))


def assess(field, base, target, neighbor):
    """Measure coverage of the two exclusive masks at native and equal areas.

    The equal-area budget counts all thresholded baseline pixels, including
    background and overlaps. Ties crossing the cutoff are sampled uniformly
    in expectation. A flat map therefore has chance-level equal-area coverage
    when the budget is nonzero. An empty exclusive region has undefined coverage.
    """
    field, base = np.asarray(field), np.asarray(base)
    target, neighbor = np.asarray(target, dtype=bool), np.asarray(neighbor, dtype=bool)
    if field.ndim != 2 or not field.size or not (field.shape == base.shape == target.shape == neighbor.shape):
        raise ValueError("Expected four matching nonempty 2D arrays")
    if not np.isfinite(field).all() or not np.isfinite(base).all():
        raise ValueError("Responses must be finite")
    native = _mask(field)
    k = int(_mask(base).sum())
    if k:
        cutoff = np.partition(field, field.size - k, axis=None)[field.size - k]
        above, tied = field > cutoff, field == cutoff
        fraction = (k - int(above.sum())) / int(tied.sum())
    else:
        above = tied = np.zeros_like(native)
        fraction = 0.

    def coverage(region):
        n = int(region.sum())
        if not n:
            return n, None, None
        raw = int((native & region).sum())
        expected = int((above & region).sum()) + fraction * int((tied & region).sum())
        return n, raw / n, expected / n

    nt, tr, eqtr = coverage(target & ~neighbor)
    nn, nc, eqnc = coverage(neighbor & ~target)
    return dict(area=int(native.sum()), base_area=k, area_tie=int(0 < fraction < 1),
                target_pixels=nt, neighbor_pixels=nn, target_recall=tr, neighbor_coverage=nc,
                equal_target_recall=eqtr, equal_neighbor_coverage=eqnc)
