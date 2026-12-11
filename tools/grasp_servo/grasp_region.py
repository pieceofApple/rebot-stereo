"""Evaluate a spherical target against measured parallel-jaw contact surfaces."""

import numpy as np


def sphere_contact_margins(pads, center, radius):
    """Return signed margins to bilateral contact, in the input length unit.

    Each pad is a rectangle measured at the current opening. Supply its corners
    in order: near bottom, far bottom, far top, near top. Both rectangles must
    use the same physical ordering. The sphere is modeled as rigid.
    """
    pads = np.asarray(pads, dtype=float)
    center = np.asarray(center, dtype=float)
    if (pads.shape != (2, 4, 3) or center.shape != (3,)
            or not np.isfinite(pads).all() or not np.isfinite(center).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("finite pad rectangles and a positive spherical radius are required")

    along = (pads[:, 1] - pads[:, 0]).mean(axis=0)
    length = np.linalg.norm(along)
    if length == 0:
        raise ValueError("pad length is degenerate")
    along /= length
    across = pads[1].mean(axis=0) - pads[0].mean(axis=0)
    across -= (across @ along) * along
    opening = np.linalg.norm(across)
    if opening == 0:
        raise ValueError("pad opening is degenerate")
    across /= opening
    height = np.cross(along, across)

    margins = {}
    for name, axis in (("length", along), ("height", height)):
        projected = pads @ axis
        low = projected.min(axis=1).max()
        high = projected.max(axis=1).min()
        coordinate = center @ axis
        margins[name + "_low"] = float(coordinate - low)
        margins[name + "_high"] = float(high - coordinate)

    projected = pads @ across
    coordinate = center @ across
    margins["left_clearance"] = float(coordinate - radius - projected[0].max())
    margins["right_clearance"] = float(projected[1].min() - coordinate - radius)
    return margins


def classify_contact(margins, uncertainty):
    """Classify using bounds on each measured margin, in the same units."""
    if margins.keys() != uncertainty.keys():
        raise ValueError("each margin needs a measurement uncertainty bound")
    bounds = np.asarray(list(uncertainty.values()), dtype=float)
    if not np.isfinite(bounds).all() or np.any(bounds < 0):
        raise ValueError("measurement uncertainty must be finite and nonnegative")
    if any(value + uncertainty[key] < 0 for key, value in margins.items()):
        return "outside"
    if all(value - uncertainty[key] > 0 for key, value in margins.items()):
        return "inside"
    return "undetermined"


if __name__ == "__main__":
    import json
    import sys

    measurement = json.load(sys.stdin)
    margins = sphere_contact_margins(
        measurement["pads"], measurement["center"], measurement["radius"],
    )
    print(json.dumps({
        "classification": classify_contact(margins, measurement["uncertainty"]),
        "margins": margins,
    }, indent=2))
