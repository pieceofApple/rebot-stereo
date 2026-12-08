"""Bounded position feedback using an independently observed tool pose."""
import numpy as np


def correct_position(desired, correction, move, measure, report, *,
                     tolerance=0.004, max_step=0.012, max_offset=0.04, iterations=5,
                     orientation_limit=0.12):
    """Reuse the accumulated translation offset and stop on invalid observations."""
    offset = np.asarray(correction, dtype=float).copy()
    for attempt in range(iterations + 1):
        observed = np.asarray(measure(), dtype=float)
        if observed.shape != (4, 4) or not np.isfinite(observed).all():
            raise RuntimeError("no valid independent end-link pose")
        rotation_error = desired[:3, :3].T @ observed[:3, :3]
        angle = np.arccos(np.clip((np.trace(rotation_error) - 1) / 2, -1., 1.))
        if angle > orientation_limit:
            raise RuntimeError(f"visual tool orientation error {np.degrees(angle):.1f} degrees")
        delta = desired[:3, 3] - observed[:3, 3]
        error = float(np.linalg.norm(delta))
        report(attempt, error, offset)
        if error <= tolerance:
            return offset
        if attempt == iterations:
            break
        offset += delta * min(1., max_step / error)
        if np.linalg.norm(offset) > max_offset:
            raise RuntimeError("visual correction exceeds the configured translation limit")
        command = desired.copy()
        command[:3, 3] += offset
        move(command)
    raise RuntimeError("visual correction did not converge")
