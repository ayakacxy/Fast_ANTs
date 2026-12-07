"""Verification for separable z-strip ring-buffer unmasked FP32 CC."""

import unittest

import numpy as np
from numba import config as numba_config, get_num_threads, set_num_threads


def _capped_worker_list(counts):
    cap = max(1, int(numba_config.NUMBA_NUM_THREADS))
    return tuple(dict.fromkeys(max(1, min(int(c), cap)) for c in counts))

from fast_ants.backends.cpu.fp32.metrics.cc_queue import cc_pair_gradient32
from fast_ants.backends.cpu.fp32.metrics.cc_separable import cc_separable_gradient32


class CCSeparable32Tests(unittest.TestCase):
    def test_matches_reference_across_geometries_radii_dc_and_reused_dirty_buffers(self):
        rng = np.random.default_rng(7903)
        axial_shift = np.diag([0.5, -0.5, 0.5]).astype(np.float32)
        oblique_shift = np.array(
            [[0.47, -0.19, 0.08], [0.16, 0.53, -0.11], [-0.07, 0.09, 0.49]],
            np.float32,
        )
        spacing = np.array([0.8, 1.3, 2.1], np.float32)
        previous = get_num_threads()
        try:
            for shape in ((1, 3, 4), (4, 5, 7), (7, 9, 13)):
                f0 = rng.uniform(0.2, 0.8, shape).astype(np.float32)
                m0 = rng.uniform(0.1, 0.9, shape).astype(np.float32)
                valid = np.ones(shape, np.bool_)
                for kind in ('ordinary', 'dc', 'flat'):
                    fixed, moving = f0.copy(), m0.copy()
                    if kind == 'dc':
                        fixed += np.float32(4096.0)
                        moving -= np.float32(8192.0)
                    elif kind == 'flat':
                        fixed.fill(np.float32(1e6))
                        moving.fill(np.float32(-2e6))
                    fixed.setflags(write=False)
                    moving.setflags(write=False)
                    for shift in (axial_shift, oblique_shift):
                        for radius in (0, 1, 2, 9):
                            expected = cc_pair_gradient32(
                                fixed, moving, valid, radius, shift, spacing
                            )
                            out_f = np.full((3, *shape), np.nan, np.float32)
                            out_r = np.full((3, *shape), np.float32(999.0), np.float32)
                            for threads in _capped_worker_list((1, 2, 4)):
                                set_num_threads(threads)
                                actual = cc_separable_gradient32(
                                    fixed,
                                    moving,
                                    radius,
                                    shift,
                                    spacing,
                                    out_forward=out_f,
                                    out_reverse=out_r,
                                )
                                with self.subTest(
                                    shape=shape,
                                    kind=kind,
                                    axial=np.allclose(shift, axial_shift),
                                    radius=radius,
                                    threads=threads,
                                ):
                                    self.assertIs(actual[2], out_f)
                                    self.assertIs(actual[3], out_r)
                                    self.assertEqual(actual[1], expected[1])
                                    self.assertAlmostEqual(
                                        float(actual[0]), float(expected[0]), delta=2e-6
                                    )
                                    for a, b in zip(actual[2:], expected[2:]):
                                        self.assertTrue(np.isfinite(a).all())
                                        np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-4)
        finally:
            set_num_threads(previous)

    def test_rejects_mismatched_reusable_buffers(self):
        fixed = np.ones((4, 5, 6), np.float32)
        moving = np.ones((4, 5, 6), np.float32)
        shift = np.diag([0.5, 0.5, 0.5]).astype(np.float32)
        spacing = np.ones(3, np.float32)
        bad = np.empty((3, 4, 5, 5), np.float32)
        with self.assertRaises(ValueError):
            cc_separable_gradient32(fixed, moving, 2, shift, spacing, out_forward=bad)


if __name__ == '__main__':
    unittest.main()
