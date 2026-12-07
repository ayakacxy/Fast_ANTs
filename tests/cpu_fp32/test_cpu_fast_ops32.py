"""Unit tests for optimized CPU FP32 and common parallel fast paths."""

import unittest

import numpy as np
from numba import config as numba_config, get_num_threads, set_num_threads


def _cap_threads(count):
    return max(1, min(int(count), int(numba_config.NUMBA_NUM_THREADS)))


def _capped_worker_list(counts):
    return tuple(dict.fromkeys(_cap_threads(c) for c in counts))

from fast_ants import DisplacementField, Grid, Image
from fast_ants.backends.cpu.common.reductions import maximum_norm, minmax
from fast_ants.backends.cpu.fp32.fields import (
    compose_fields32,
    invert_field32,
    scale_update32,
    scaled_compose_fields32,
)
from fast_ants.backends.cpu.fp32.gaussian_sections import coefficients32, section_lines32
from fast_ants.backends.cpu.fp32.inverse import InverseWorkspace32
from fast_ants.backends.cpu.fp32.metrics.cc_queue import cc_pair_gradient32
from fast_ants.backends.cpu.fp32.metrics.cc_separable import cc_separable_gradient32
from fast_ants.backends.cpu.fp32.metrics.mattes import MattesMetric32
from fast_ants.pipeline.models32 import LinearModel32


class CPUFastOps32Tests(unittest.TestCase):
    def test_parallel_maximum_norm_and_minmax_match_serial_and_nonfinite(self):
        rng = np.random.default_rng(3201)
        field = rng.normal(0.0, 2.5, (3, 18, 56, 60))
        spacing = np.array([0.85, 1.15, 1.45], np.float64)
        flat = rng.uniform(-50.0, 120.0, 65537)
        previous = get_num_threads()
        try:
            set_num_threads(1)
            ref_max = maximum_norm(field, spacing)
            ref_mm = minmax(flat)
            set_num_threads(_cap_threads(4))
            par_max = maximum_norm(field, spacing)
            par_mm = minmax(flat)
            self.assertAlmostEqual(par_max, ref_max, places=13)
            self.assertEqual(par_mm, ref_mm)

            field_inf = field.copy()
            field_inf[1, 9, 20, 25] = np.inf
            set_num_threads(1)
            inf_serial = maximum_norm(field_inf, spacing)
            set_num_threads(_cap_threads(4))
            self.assertEqual(maximum_norm(field_inf, spacing), inf_serial)

            flat_nan = flat.copy()
            flat_nan[32100] = np.nan
            set_num_threads(1)
            nan_serial = minmax(flat_nan)
            set_num_threads(_cap_threads(4))
            nan_par = minmax(flat_nan)
            self.assertTrue(np.isnan(nan_par[0]) == np.isnan(nan_serial[0]))
            self.assertTrue(np.isnan(nan_par[1]) == np.isnan(nan_serial[1]))
        finally:
            set_num_threads(previous)

    def test_mattes32_dense_interior_affine_and_rigid_match_masked_reference(self):
        ang = 0.17
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([0.9, 1.1, 1.3])
        matrix[:3, 3] = [8.0, -12.0, 5.0]
        shape = (24, 36, 40)
        grid = Grid(shape, matrix)
        z, y, x = np.indices(shape, dtype=np.float32)
        core = ((z - 12.0) ** 2 / 64.0 + (y - 18.0) ** 2 / 144.0 + (x - 20.0) ** 2 / 196.0) <= 1.0
        fixed_arr = np.where(core, np.sin(0.2 * x) + np.cos(0.15 * y) + 0.05 * z + 2.0, 0.0).astype(np.float32)
        moving_arr = np.where(core, np.sin(0.2 * x + 0.07) + np.cos(0.15 * y - 0.04) + 0.05 * z + 2.2, 0.0).astype(np.float32)
        fixed = Image(fixed_arr, grid)
        moving = Image(moving_arr, grid)
        mask = Image(np.ones(shape, np.float32), grid)

        fused = MattesMetric32(fixed, moving, bins=32)
        ref = MattesMetric32(fixed, moving, bins=32, moving_mask=mask)
        tests = (
            (LinearModel32('Rigid', grid.center), np.array([0.03, -0.02, 0.04, 0.4, -0.3, 0.2], np.float64)),
            (LinearModel32('Affine', grid.center), np.array([0.99, 0.01, -0.01, -0.01, 1.01, 0.01, 0.01, -0.01, 0.98, 0.3, -0.2, 0.1], np.float64)),
        )
        previous = get_num_threads()
        try:
            for workers in _capped_worker_list((1, 4)):
                set_num_threads(workers)
                for model, params in tests:
                    for deriv in (False, True):
                        actual = fused.evaluate(model, params, derivative=deriv)
                        expected = ref.evaluate(model, params, derivative=deriv)
                        self.assertEqual(actual.valid_points, expected.valid_points)
                        self.assertAlmostEqual(actual.value, expected.value, delta=1e-6)
                        if deriv:
                            np.testing.assert_allclose(actual.derivative, expected.derivative, rtol=1e-5, atol=1e-6)
        finally:
            set_num_threads(previous)

    def test_packed_nonorm_inverse_scaled_compose_and_worker_gaussian_sections32(self):
        rng = np.random.default_rng(3202)
        shape = (18, 22, 24)
        grid = Grid(shape, np.diag([0.8, 1.2, 1.5, 1.0]))
        values = rng.normal(0.0, 0.15, (3, *shape)).astype(np.float32)
        values[:, 0, :, :] = 0.0; values[:, -1, :, :] = 0.0
        values[:, :, 0, :] = 0.0; values[:, :, -1, :] = 0.0
        values[:, :, :, 0] = 0.0; values[:, :, :, -1] = 0.0
        forward = DisplacementField(values, grid)
        inner = DisplacementField(rng.normal(0.0, 0.1, (3, *shape)).astype(np.float32), grid)

        ws_unpacked = InverseWorkspace32(shape, packed=False)
        ws_packed = InverseWorkspace32(shape, packed=True)
        out_a = np.empty_like(values)
        out_b = np.empty_like(values)
        inv_a = invert_field32(forward, max_iterations=8, _workspace=ws_unpacked, _output=out_a)
        inv_b = invert_field32(forward, max_iterations=8, _workspace=ws_packed, _output=out_b)
        self.assertEqual(inv_a.stop_reason, inv_b.stop_reason)
        self.assertEqual(inv_a.history, inv_b.history)
        np.testing.assert_array_equal(inv_a.field.data, inv_b.field.data)

        scaled, details = scale_update32(forward, 0.12)
        composed_ref = compose_fields32(scaled, inner)
        composed_out = np.empty_like(values)
        composed_fused = scaled_compose_fields32(forward, details['scale'], inner, _output=composed_out)
        self.assertIs(composed_fused.data, composed_out)
        np.testing.assert_array_equal(composed_fused.data, composed_ref.data)

        lines = rng.normal(0.0, 1.0, (1024, 64)).astype(np.float32)
        coeff = coefficients32(2.0)
        previous = get_num_threads()
        try:
            set_num_threads(1)
            sec_ref = section_lines32(lines, coeff)
            set_num_threads(_cap_threads(4))
            sec_par = section_lines32(lines, coeff)
            np.testing.assert_allclose(sec_par, sec_ref, rtol=1e-6, atol=1e-6)
        finally:
            set_num_threads(previous)

    def test_cc_separable32_oblique_ystrip_matches_queue_reference(self):
        rng = np.random.default_rng(3203)
        shape = (18, 44, 36)
        fixed = rng.uniform(0.2, 1.2, shape).astype(np.float32)
        moving = rng.uniform(0.1, 1.3, shape).astype(np.float32)
        valid = np.ones(shape, np.bool_)
        oblique_shift = np.array(
            [[0.46, -0.18, 0.07], [0.15, 0.52, -0.10], [-0.06, 0.08, 0.48]],
            np.float32,
        )
        spacing = np.array([0.85, 1.25, 1.9], np.float32)
        expected = cc_pair_gradient32(fixed, moving, valid, 2, oblique_shift, spacing)
        out_f = np.empty((3, *shape), np.float32)
        out_r = np.empty((3, *shape), np.float32)
        previous = get_num_threads()
        try:
            for workers in _capped_worker_list((1, 4)):
                set_num_threads(workers)
                actual = cc_separable_gradient32(
                    fixed, moving, 2, oblique_shift, spacing, out_forward=out_f, out_reverse=out_r
                )
                self.assertAlmostEqual(float(actual[0]), float(expected[0]), delta=2e-6)
                np.testing.assert_allclose(actual[2], expected[2], rtol=1e-4, atol=2e-5)
                np.testing.assert_allclose(actual[3], expected[3], rtol=1e-4, atol=2e-5)
        finally:
            set_num_threads(previous)

    def test_cc_separable32_2d_grid_determinism_and_invert_pull32(self):
        from fast_ants.backends.cpu.fp32.fields import invert_field32
        from fast_ants.core.fields import DisplacementField
        from fast_ants.core.types import Grid, Image

        rng = np.random.default_rng(3209)
        ang = 0.19
        mat = np.eye(4)
        mat[:3, :3] = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([0.85, 1.15, 1.45])
        shape = (19, 37, 41)
        grid = Grid(shape, mat)
        fixed = rng.uniform(0.1, 1.1, shape).astype(np.float32)
        moving = rng.uniform(0.1, 1.1, shape).astype(np.float32)
        shift = (grid.lps_to_index[:3, :3] @ np.diag(grid.spacing_xyz * 0.5)).astype(np.float32)
        spacing = grid.spacing_xyz.astype(np.float32)

        previous = get_num_threads()
        try:
            set_num_threads(1)
            v1, c1, f1, r1 = cc_separable_gradient32(fixed, moving, 2, shift, spacing)
            for workers in _capped_worker_list((2, 4, 8)):
                set_num_threads(workers)
                vw, cw, fw, rw = cc_separable_gradient32(fixed, moving, 2, shift, spacing)
                self.assertEqual(cw, c1)
                self.assertEqual(np.float32(vw).view(np.uint32), np.float32(v1).view(np.uint32))
                np.testing.assert_array_equal(fw.view(np.uint32), f1.view(np.uint32))
                np.testing.assert_array_equal(rw.view(np.uint32), r1.view(np.uint32))
        finally:
            set_num_threads(previous)

        disp = rng.normal(0.0, 0.15, (3, *shape)).astype(np.float32)
        disp[:, 0, :, :] = 0; disp[:, -1, :, :] = 0
        disp[:, :, 0, :] = 0; disp[:, :, -1, :] = 0
        disp[:, :, :, 0] = 0; disp[:, :, :, -1] = 0
        inv_res = invert_field32(DisplacementField(disp, grid), max_iterations=6)
        self.assertTrue(np.isfinite(inv_res.field.data).all())
        pulled = self._pull32(Image(moving, grid), inv_res.field)
        self.assertTrue(np.isfinite(pulled.data).all())

    def _pull32(self, image, field):
        from fast_ants.backends.cpu.fp32.images import pull_image32
        return pull_image32(image, image.grid, field=field)


if __name__ == '__main__':
    unittest.main()
