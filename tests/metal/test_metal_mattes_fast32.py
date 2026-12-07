"""Opt-in device checks for packed/dense/zero-support Metal Mattes optimizations."""

import os
import unittest

import numpy as np

from fast_ants.core.results import NoValidSamplesError
from fast_ants.core.types import Grid, Image
from fast_ants.pipeline.models32 import LinearModel32


@unittest.skipUnless(os.environ.get('FAST_ANTS_TEST_METAL') == '1',
                     'Metal device tests require explicit opt-in')
class MetalMattesFast32Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fast_ants.backends.metal.ops import MetalOps
        from fast_ants.backends.metal.metrics.mattes.metric import MetalMattesMetric
        from fast_ants.backends.metal.runtime import MetalContext, DEFAULT_OPTIMIZATIONS, mx
        if not mx.metal.is_available():
            raise unittest.SkipTest('An accessible Apple GPU is required')
        cls.ops_type = MetalOps
        cls.metric_type = MetalMattesMetric
        cls.context_type = MetalContext
        cls.default_opts = DEFAULT_OPTIMIZATIONS
        cls.mx = mx

    def test_gpu_zero_support_matches_cpu_reference_with_edge_and_nonfinite_cases(self):
        from fast_ants.backends.cpu.fp32.metrics.background import zero_support32 as cpu_zero_support
        from fast_ants.backends.metal.metrics.mattes.background import zero_support32 as gpu_zero_support

        rng = np.random.default_rng(2026)
        arr = np.zeros((11, 13, 15), dtype=np.float32)
        arr[4:7, 5:8, 6:9] = rng.normal(0.0, 1.0, (3, 3, 3)).astype(np.float32)
        arr[0, 0, 0] = np.float32(-0.0)
        arr[1, 2, 3] = np.float32(np.nan)
        arr[9, 11, 13] = np.float32(np.inf)

        expected = cpu_zero_support(arr)
        ctx = self.context_type(())
        actual = ctx.download(gpu_zero_support(ctx, ctx.upload(arr)), 'zero_support_test')
        np.testing.assert_array_equal(actual, expected)

    def _make_pair(self, shape_zyx=(128, 128, 64), *, oblique=False, dc_offset=0.0):
        matrix = np.eye(4)
        if oblique:
            angle = 0.21
            matrix[:3, :3] = np.array([
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]) @ np.diag([1.1, 0.9, 1.4])
            matrix[:3, 3] = [15.0, -22.0, 9.0]
        grid = Grid(shape_zyx, matrix)
        nz, ny, nx = shape_zyx
        z, y, x = np.indices(shape_zyx)
        # Keep substantial exact-zero background so metal_zero_support exercises its fast branch.
        core = ((z - nz / 2.0) ** 2 / (nz / 3.0) ** 2
                + (y - ny / 2.0) ** 2 / (ny / 3.0) ** 2
                + (x - nx / 2.0) ** 2 / (nx / 3.0) ** 2) <= 1.0
        fixed = np.where(core, np.sin(0.15 * x) + np.cos(0.12 * y) + 0.05 * z + 2.0, 0.0)
        moving = np.where(core, np.sin(0.15 * x + 0.08) + np.cos(0.12 * y - 0.07) + 0.05 * z + 2.5, 0.0)
        if dc_offset != 0.0:
            fixed = np.where(core, fixed + dc_offset, 0.0)
            moving = np.where(core, moving + dc_offset, 0.0)
        return Image(fixed.astype(np.float32), grid), Image(moving.astype(np.float32), grid)

    def test_fast_value_and_derivative_match_streamed_baseline(self):
        fast_only = ('packed_mi_geometry', 'dense_integer_mi', 'metal_zero_support', 'fast_mi_derivative')
        baseline_opts = tuple(o for o in self.default_opts if o not in fast_only)
        for oblique, dc_offset, kind in (
            (False, 0.0, 'Rigid'),
            (True, 0.0, 'Affine'),
            (False, 4096.0, 'Affine'),
        ):
            with self.subTest(oblique=oblique, dc_offset=dc_offset, kind=kind):
                fixed, moving = self._make_pair(oblique=oblique, dc_offset=dc_offset)
                model = LinearModel32(kind, fixed.grid.center)
                if kind == 'Rigid':
                    params = np.array([0.04, -0.03, 0.05, 1.2, -0.8, 0.5], dtype=np.float32)
                else:
                    params = np.array([
                        0.98, 0.02, -0.01,
                        -0.02, 1.01, 0.015,
                        0.01, -0.01, 0.99,
                        1.1, -0.9, 0.6,
                    ], dtype=np.float32)

                ctx_ref = self.context_type(baseline_opts)
                ops_ref = self.ops_type(ctx_ref)
                metric_ref = self.metric_type(ops_ref, ops_ref.image(fixed), ops_ref.image(moving), bins=32)
                metric_ref._device_control_mode = True

                ctx_fast = self.context_type(self.default_opts)
                ops_fast = self.ops_type(ctx_fast)
                metric_fast = self.metric_type(ops_fast, ops_fast.image(fixed), ops_fast.image(moving), bins=32)
                metric_fast._device_control_mode = True

                val_ref = metric_ref.evaluate(model, params, derivative=False)
                val_fast = metric_fast.evaluate(model, params, derivative=False)
                self.assertEqual(val_fast.valid_points, val_ref.valid_points)
                self.assertAlmostEqual(val_fast.value, val_ref.value, delta=5e-6)

                der_ref = metric_ref.evaluate(model, params, derivative=True)
                der_fast = metric_fast.evaluate(model, params, derivative=True)
                self.assertEqual(der_fast.valid_points, der_ref.valid_points)
                self.assertAlmostEqual(der_fast.value, der_ref.value, delta=5e-6)
                np.testing.assert_allclose(der_fast.gradient, der_ref.gradient, atol=5e-5, rtol=1e-4)

    def test_fast_path_preserves_zero_valid_and_out_of_domain_errors(self):
        fixed, moving = self._make_pair((32, 32, 32))
        ctx = self.context_type(self.default_opts)
        ops = self.ops_type(ctx)
        metric = self.metric_type(ops, ops.image(fixed), ops.image(moving), bins=32)
        metric._device_control_mode = True
        model = LinearModel32('Rigid', fixed.grid.center)
        far_params = np.array([0.0, 0.0, 0.0, 5000.0, 5000.0, 5000.0], dtype=np.float32)
        with self.assertRaises(NoValidSamplesError):
            metric.evaluate(model, far_params, derivative=False)
        with self.assertRaises(NoValidSamplesError):
            metric.evaluate(model, far_params, derivative=True)


if __name__ == '__main__':
    unittest.main()
