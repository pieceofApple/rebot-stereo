#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the gripper-exclusion / border filters.

Run from the repo root:

    python3 -m unittest tools.hggd.test_segment_filters -v

These tests only touch the numpy helpers; no camera, model or checkpoint
is needed (importing stereo_hggd does load the module, though).
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "depth"))

import stereo_hggd as hg  # noqa: E402


class TouchesBorderTest(unittest.TestCase):
    def test_center_is_inside(self):
        m = np.zeros((60, 80), bool)
        m[20:40, 30:50] = True
        self.assertFalse(hg.touches_border(m, 2))

    def test_bottom_edge_is_clipped(self):
        m = np.zeros((60, 80), bool)
        m[45:60, 30:50] = True      # reaches row 59
        self.assertTrue(hg.touches_border(m, 2))

    def test_left_edge_is_clipped(self):
        m = np.zeros((60, 80), bool)
        m[20:40, 0:10] = True
        self.assertTrue(hg.touches_border(m, 3))

    def test_empty(self):
        self.assertFalse(hg.touches_border(np.zeros((10, 10), bool), 2))


class ExclusionMaskTest(unittest.TestCase):
    def test_normalised_roi_hits_bottom_right(self):
        excl = hg.exclusion_mask((100, 200), ["0.5,0.5,1,1"])
        self.assertEqual(int(excl.sum()), 50 * 100)
        self.assertTrue(excl[99, 199])
        self.assertTrue(excl[50, 100])
        self.assertFalse(excl[49, 100])
        self.assertFalse(excl[99, 99])

    def test_pixel_roi(self):
        excl = hg.exclusion_mask((100, 200), ["100,50,200,100"])
        self.assertEqual(int(excl.sum()), 100 * 50)
        self.assertTrue(excl[50, 100])
        self.assertFalse(excl[50, 99])

    def test_multiple_rois_union(self):
        excl = hg.exclusion_mask((100, 100), ["0,0,20,20", "70,70,100,100"])
        self.assertEqual(int(excl.sum()), 400 + 900)

    def test_empty(self):
        self.assertFalse(hg.exclusion_mask((10, 10), None).any())


class _Array:
    """Minimal torch-tensor stand-in: ``masks.data.cpu().numpy()``."""

    def __init__(self, array):
        self._array = array

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _Result:
    def __init__(self, masks):
        self.masks = type("_Masks", (), {"data": _Array(masks)})()


class SegmentAllMasksTest(unittest.TestCase):
    def _mask(self, shape, x0, y0, x1, y1):
        m = np.zeros(shape, np.float32)
        m[y0:y1, x0:x1] = 1.0
        return m

    def test_exclusion_removes_only_gripper_pixels(self):
        shape = (100, 100)
        # one big target that the gripper partially covers in the corner
        target = self._mask(shape, 10, 10, 90, 90)
        # a separate gripper blob in the bottom-right
        gripper = self._mask(shape, 55, 65, 100, 100)
        res = _Result(np.stack([target, gripper]))
        exclude = hg.exclusion_mask(shape, ["0.55,0.65,1.0,1.0"])
        union, masks = hg.segment_all_masks(
            res, shape, (0, 0, 100, 100), min_area=0.0, max_area=1.0,
            exclude=exclude)
        self.assertIsNotNone(union)
        self.assertEqual(len(masks), 1)
        # the target body remains, but no excluded pixel survives
        self.assertTrue(masks[0][20, 20])
        self.assertFalse((masks[0] & exclude).any())
        # the target corner outside the gripper is still there
        self.assertTrue(masks[0][80, 20])

    def test_drop_border_rejects_clipped_hardware(self):
        shape = (100, 100)
        inside = self._mask(shape, 10, 10, 40, 40)
        clipped = self._mask(shape, 60, 60, 100, 100)
        res = _Result(np.stack([inside, clipped]))
        union, masks = hg.segment_all_masks(
            res, shape, (0, 0, 100, 100), min_area=0.0,
            drop_border=True, border_px=2)
        self.assertEqual(len(masks), 1)
        self.assertTrue(masks[0][20, 20])
        self.assertFalse(masks[0][80, 80])

    def test_without_filters_both_are_kept(self):
        shape = (100, 100)
        a = self._mask(shape, 10, 10, 40, 40)
        b = self._mask(shape, 60, 60, 100, 100)
        res = _Result(np.stack([a, b]))
        union, masks = hg.segment_all_masks(
            res, shape, (0, 0, 100, 100), min_area=0.0)
        self.assertEqual(len(masks), 2)


class GeometricGraspTest(unittest.TestCase):
    def test_too_wide_is_rejected(self):
        fp = dict(center=[0.0, 0.0], width=0.20, length=0.30,
                  theta=0.0, z_mm=300.0, pixel=[10.0, 10.0], n=100)
        self.assertIsNone(
            hg.geometric_grasp(fp, max_width=0.09, min_width=0.01))

    def test_graspable_width_is_kept(self):
        fp = dict(center=[0.0, 0.0], width=0.07, length=0.30,
                  theta=0.0, z_mm=300.0, pixel=[10.0, 10.0], n=100)
        g = hg.geometric_grasp(fp, max_width=0.09, min_width=0.01)
        self.assertIsNotNone(g)
        self.assertAlmostEqual(g["width"], 0.07)

    def test_too_narrow_is_rejected(self):
        fp = dict(center=[0.0, 0.0], width=0.001, length=0.30,
                  theta=0.0, z_mm=300.0, pixel=[10.0, 10.0], n=100)
        self.assertIsNone(
            hg.geometric_grasp(fp, max_width=0.09, min_width=0.01))


if __name__ == "__main__":
    unittest.main(verbosity=2)