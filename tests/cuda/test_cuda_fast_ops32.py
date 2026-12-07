"""Focused unit tests for fused CUDA fast-path kernels and numerical stability guards."""

import os
import unittest
import numpy as np

from fast_ants.core.types import Grid, Image
from fast_ants.core.fields import DisplacementField


def _cpu_zero_support32(volume):
    """Reference CPU definition: full [i-1, i+2]^3 support has only exact +-0.0f."""
    nz, ny, nx = volume.shape
    exact_zero = (volume == 0.0) & np.isfinite(volume)
    out = np.zeros_like(exact_zero)
    for z in range(nz):
        z0, z1 = max(0, z - 1), min(nz, z + 3)
        for y in range(ny):
            y0, y1 = max(0, y - 1), min(ny, y + 3)
            for x in range(nx):
                x0, x1 = max(0, x - 1), min(nx, x + 3)
                out[z, y, x] = bool(np.all(exact_zero[z0:z1, y0:y1, x0:x1]))
    return out


@unittest.skipUnless(os.environ.get('FAST_ANTS_TEST_CUDA') == '1',
                     'CUDA device tests require explicit opt-in')
class CUDAFastOps32Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fast_ants.backends.cuda.ops import CUDAOps
        cls.ops_type = CUDAOps

    def setUp(self):
        self.ops = self.ops_type()
        self.ctx = self.ops.context
        self.rng = np.random.default_rng(2026)

    def _axial_grid(self, shape=(13, 15, 17), spacing=(0.9, 1.2, 1.6)):
        affine = np.eye(4)
        affine[:3, :3] = np.diag(spacing)
        affine[:3, 3] = [12.5, -18.0, 6.25]
        return Grid(shape, affine)

    def _oblique_grid(self, shape=(13, 15, 17), spacing=(0.9, 1.2, 1.6), angle=0.23):
        affine = np.eye(4)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                        [np.sin(angle), np.cos(angle), 0.0],
                        [0.0, 0.0, 1.0]])
        affine[:3, :3] = rot @ np.diag(spacing)
        affine[:3, 3] = [-11.0, 24.5, -7.75]
        return Grid(shape, affine)

    def test_zero_support32_handles_neg_zero_nonfinite_and_edges(self):
        from fast_ants.backends.cuda.metrics.mattes.background import zero_support32
        data = np.zeros((9, 11, 13), np.float32)
        data[0, 0, 0] = np.float32(-0.0)
        data[4, 5, 6] = np.float32(1e-7)
        data[7, 2, 2] = np.float32(np.nan)
        data[2, 8, 9] = np.float32(np.inf)
        expected = _cpu_zero_support32(data)
        actual = self.ctx.download(zero_support32(self.ctx, self.ctx.upload(data, 'zs_in')), 'zs_out')
        np.testing.assert_array_equal(actual, expected)

    def test_stream_mattes_value_deriv_graph_and_zero_support_gating(self):
        from fast_ants.backends.cuda.metrics.mattes.metric import CUDAMattesMetric
        from fast_ants.pipeline.models32 import LinearModel32

        for grid in (self._axial_grid((13, 15, 17)), self._oblique_grid((13, 15, 17))):
            z, y, x = np.indices(grid.shape_zyx)
            fixed_arr = (0.5 + 0.18 * np.sin(0.5 * x) + 0.12 * np.cos(0.4 * y) + 0.03 * z).astype(np.float32)
            moving_arr = (0.45 + 0.16 * np.sin(0.5 * x + 0.08) + 0.14 * np.cos(0.4 * y - 0.1) + 0.025 * z).astype(np.float32)
            for zero_bg in (False, True):
                mov = moving_arr.copy()
                if zero_bg:
                    mov[:6, :8, :] = 0.0  # > 25% exact zeros -> activates zero_support32
                else:
                    mov[0, 0, 0] = 0.0    # < 1% exact zeros -> leaves zero_support32 inactive
                fixed_img = self.ops.image(Image(fixed_arr, grid))
                moving_img = self.ops.image(Image(mov, grid))
                ref = CUDAMattesMetric(self.ops, fixed_img, moving_img, bins=32, optimized=False)
                opt = CUDAMattesMetric(self.ops, fixed_img, moving_img, bins=32, optimized=True)
                opt._device_control_mode = True
                if zero_bg and grid is not None:
                    shift = grid.lps_to_index[:3, :3] @ np.diag(grid.spacing_xyz * 0.5)
                    expects_zs = bool(np.isfinite(shift).all() and np.all(np.abs(shift) <= 1.0))
                    self.assertEqual(opt._moving_zero_support is not None, expects_zs)
                else:
                    self.assertIsNone(opt._moving_zero_support)
                for kind in ('Rigid', 'Affine'):
                    model = LinearModel32(kind, grid.center)
                    p = model.identity_parameters()
                    p[-3:] = [0.12, -0.09, 0.07]
                    if kind == 'Rigid':
                        p[:3] = [0.02, -0.015, 0.01]
                    else:
                        p[:2] += [0.012, -0.008]
                    for deriv in (False, True):
                        r = ref.evaluate(model, p, deriv)
                        o1 = opt.evaluate(model, p, deriv)
                        o2 = opt.evaluate(model, p, deriv)
                        self.assertEqual(o1.valid_points, r.valid_points)
                        self.assertEqual(o2.valid_points, r.valid_points)
                        np.testing.assert_allclose(o1.value, r.value, rtol=1e-5, atol=1e-5)
                        np.testing.assert_allclose(o2.value, r.value, rtol=1e-5, atol=1e-5)
                        np.testing.assert_allclose(o1.derivative, r.derivative, rtol=2e-4, atol=1e-5)
                        np.testing.assert_allclose(o2.derivative, o1.derivative, rtol=1e-6, atol=1e-6)
                model = LinearModel32('Affine', grid.center)
                p0 = model.identity_parameters()
                p1 = p0.copy()
                p1[-1] += 0.15
                batch = opt.evaluate_values_many(model, (p0, p1))
                np.testing.assert_allclose(batch, [ref.evaluate(model, p0, False).value,
                                                   ref.evaluate(model, p1, False).value], rtol=1e-5, atol=1e-5)

        # Extreme oblique shear/anisotropy exceeds |shift| <= 1.0 and must disable zero_support32
        extreme_grid = self._oblique_grid((9, 11, 13), (0.3, 1.5, 2.0), angle=0.6)
        zero_mov = np.zeros(extreme_grid.shape_zyx, np.float32)
        zero_mov[-3:, -3:, -3:] = 1.0
        ex_f = self.ops.image(Image(np.linspace(0.1, 1.0, int(np.prod(extreme_grid.shape_zyx)),
                                                dtype=np.float32).reshape(extreme_grid.shape_zyx), extreme_grid))
        ex_m = self.ops.image(Image(zero_mov, extreme_grid))
        ex_opt = CUDAMattesMetric(self.ops, ex_f, ex_m, bins=32, optimized=True)
        self.assertIsNone(ex_opt._moving_zero_support)

    def test_unmasked_cc_inline_gradients_dc_offset_flat_and_fallbacks(self):
        from fast_ants.backends.cuda.runtime import cp
        from fast_ants.backends.cuda.metrics.cc import window
        from fast_ants.core.results import NoValidSamplesError

        # Test axial inline, oblique inline (max|shift| < 2), and extreme anisotropic oblique precomputed fallback
        grids = [
            ('axial', self._axial_grid((13, 15, 17), (1.0, 1.0, 1.0))),
            ('oblique_inline', self._oblique_grid((13, 15, 17), (0.9, 1.2, 1.4), angle=0.3)),
            ('oblique_pregrad', self._oblique_grid((11, 13, 15), (0.3, 1.5, 2.0), angle=0.6)),
        ]
        for label, grid in grids:
            with self.subTest(label=label):
                f_arr = (100000.0 + self.rng.normal(0.0, 2.5, size=grid.shape_zyx)).astype(np.float32)
                m_arr = (-50000.0 + self.rng.normal(0.0, 3.0, size=grid.shape_zyx)).astype(np.float32)
                f_img = self.ops.image(Image(f_arr, grid))
                m_img = self.ops.image(Image(m_arr, grid))
                all_valid = self.ctx.call('test_all_valid', 'out0[i]=true;', {}, [f_img.data.shape],
                                          f_img.data.size, [cp.bool_])
                for radius in (0, 2, 4, 5):
                    ref_fwd, ref_rev = self.ops.cc_pair(f_img, m_img, radius, all_valid)
                    opt_fwd, opt_rev = self.ops.cc_pair(f_img, m_img, radius, None, _defer_control=(radius == 2))
                    self.assertEqual(opt_fwd.valid_points, ref_fwd.valid_points)
                    self.assertAlmostEqual(opt_fwd.value, ref_fwd.value, places=6)
                    np.testing.assert_allclose(self.ops.download_field(opt_fwd.update).data,
                                               self.ops.download_field(ref_fwd.update).data, atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(self.ops.download_field(opt_rev.update).data,
                                               self.ops.download_field(ref_rev.update).data, atol=1e-5, rtol=1e-5)
                # Constant images should produce flat-window CC value -1.0 and zero updates
                const_f = self.ops.image(Image(np.full(grid.shape_zyx, 42.0, np.float32), grid))
                const_m = self.ops.image(Image(np.full(grid.shape_zyx, -7.0, np.float32), grid))
                cf, cr = self.ops.cc_pair(const_f, const_m, 2, None)
                self.assertAlmostEqual(cf.value, -1.0, places=6)
                np.testing.assert_array_equal(self.ops.download_field(cf.update).data, 0.0)
                np.testing.assert_array_equal(self.ops.download_field(cr.update).data, 0.0)

        self.assertTrue(window.is_axial_unit_shift(self._axial_grid()))
        self.assertFalse(window.is_axial_unit_shift(self._oblique_grid()))
        with self.assertRaises(NoValidSamplesError):
            g = self._axial_grid()
            img = self.ops.image(Image(np.ones(g.shape_zyx, np.float32), g))
            self.ops.cc_pair(img, img, 2, self.ctx.upload(np.zeros(g.shape_zyx, np.bool_), 'zmask', np.bool_))

        # Multi-block separable r=2 CC (dz > 16, nx > 32, ny > 4) across axial and oblique grids
        for label, grid in (('sep_axial', self._axial_grid((19, 21, 37), (0.9, 1.1, 1.4))),
                            ('sep_oblique', self._oblique_grid((19, 21, 37), (0.9, 1.2, 1.4), angle=0.25))):
            with self.subTest(label=label):
                f_arr = (4096.0 + self.rng.normal(0.0, 2.0, size=grid.shape_zyx)).astype(np.float32)
                m_arr = (-2048.0 + self.rng.normal(0.0, 2.5, size=grid.shape_zyx)).astype(np.float32)
                f_img = self.ops.image(Image(f_arr, grid))
                m_img = self.ops.image(Image(m_arr, grid))
                all_valid = self.ctx.call('test_all_valid_large', 'out0[i]=true;', {}, [f_img.data.shape],
                                          f_img.data.size, [cp.bool_])
                ref_fwd, ref_rev = self.ops.cc_pair(f_img, m_img, 2, all_valid)
                opt_fwd, opt_rev = self.ops.cc_pair(f_img, m_img, 2, None, _defer_control=True)
                self.assertEqual(opt_fwd.valid_points, ref_fwd.valid_points)
                self.assertAlmostEqual(opt_fwd.value, ref_fwd.value, places=5)
                np.testing.assert_allclose(self.ops.download_field(opt_fwd.update).data,
                                           self.ops.download_field(ref_fwd.update).data, atol=2e-5, rtol=1e-5)
                np.testing.assert_allclose(self.ops.download_field(opt_rev.update).data,
                                           self.ops.download_field(ref_rev.update).data, atol=2e-5, rtol=1e-5)

    def test_3d_gradient_axial_filtering_scaled_compose_and_nonorm_inverse(self):
        from fast_ants.backends.cuda import filtering, reductions
        from fast_ants.backends.cuda.fields import kernels
        from fast_ants.backends.cuda.images import gradient
        from fast_ants.backends.cpu.fp32.filtering import smooth_field32

        grid = self._axial_grid((13, 15, 17), (0.8, 1.1, 1.5))
        data = self.rng.normal(size=grid.shape_zyx).astype(np.float32)
        img = self.ops.image(Image(data, grid))
        shift = grid.lps_to_index[:3, :3] @ np.diag(grid.spacing_xyz * 0.5)
        g_axial = self.ctx.download(self.ops.gradient(img), 'g_ax')
        g_general = self.ctx.download(gradient(self.ctx, img.data, shift + 1e-9, grid.spacing_xyz), 'g_gen')
        np.testing.assert_allclose(g_axial, g_general, atol=1e-6, rtol=1e-6)

        field_np = self.rng.normal(size=(3, *grid.shape_zyx)).astype(np.float32)
        field_np[:, 0] = field_np[:, -1] = 0
        field_np[:, :, 0] = field_np[:, :, -1] = 0
        field_np[:, :, :, 0] = field_np[:, :, :, -1] = 0
        field = self.ops.field(DisplacementField(field_np, grid))
        for var in (0.15, 3.0):
            sm_gpu = self.ops.download_field(self.ops.smooth_field(field, var)).data
            sm_cpu = smooth_field32(DisplacementField(field_np, grid), var).data
            np.testing.assert_array_equal(sm_gpu.view(np.uint32), sm_cpu.view(np.uint32))

        # Verify Y-tile shared-memory smooth_field path (ny > 16, bitwise match with CPU)
        y_grid = self._axial_grid((11, 35, 37), (0.8, 1.1, 1.5))
        y_field_np = self.rng.normal(size=(3, *y_grid.shape_zyx)).astype(np.float32)
        y_field_gpu = self.ops.field(DisplacementField(y_field_np, y_grid))
        for var in (0.2, 3.0):
            sm_y_gpu = self.ops.download_field(self.ops.smooth_field(y_field_gpu, var)).data
            sm_y_cpu = smooth_field32(DisplacementField(y_field_np, y_grid), var).data
            np.testing.assert_array_equal(sm_y_gpu.view(np.uint32), sm_y_cpu.view(np.uint32))

        inner_np = (field_np * 0.25).astype(np.float32)
        inner = self.ops.field(DisplacementField(inner_np, grid))
        scaled, _ = self.ops.scale(field, 0.2)
        ref_comp = self.ops.download_field(self.ops.compose(scaled, inner)).data
        max_vec = reductions.maximum_vector(self.ctx, field.data, grid.spacing_xyz)
        fac = kernels.scale_factor_device(self.ctx, max_vec, grid.spacing_xyz, 0.2)
        inv = grid.lps_to_index[:3, :3]
        opt_comp = self.ctx.download(kernels.scaled_compose_device(
            self.ctx, field.data, inner.data, inv @ grid.index_to_lps[:3, :3],
            inv @ (grid.origin - grid.origin), inv, fac), 'opt_sc')
        np.testing.assert_allclose(opt_comp, ref_comp, atol=1e-6, rtol=1e-6)

        # Nonorm residual + inverse step match original norms-buffered path
        res_ref, norms_ref, ctrl_ref = kernels.residual_controls(self.ctx, field.data, inner.data, inv, grid.spacing_xyz)
        res_nr, bmeta = kernels.residual_tiles_nonorm(self.ctx, field.data, inner.data, inv, grid.spacing_xyz)
        ctrl_nr = reductions.nonorm_pair_merge(self.ctx, [bmeta])
        np.testing.assert_array_equal(self.ctx.download(res_nr, 'rnr').view(np.uint32),
                                      self.ctx.download(res_ref, 'rref').view(np.uint32))
        np.testing.assert_allclose(self.ctx.download(ctrl_nr, 'cnr')[0],
                                   self.ctx.download(ctrl_ref, 'cref'), atol=1e-6, rtol=1e-6)
        step_ref = kernels.inverse_step_device(self.ctx, inner.data, res_ref, norms_ref,
                                               ctrl_ref.reshape(1, 2), 0, np.float32(0.75), True)
        step_nr = kernels.inverse_step_device_nonorm(self.ctx, inner.data, res_nr, grid.spacing_xyz,
                                                     ctrl_nr, 0, np.float32(0.75), True)
        np.testing.assert_allclose(self.ctx.download(step_nr, 'snr'),
                                   self.ctx.download(step_ref, 'sref'), atol=1e-6, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
