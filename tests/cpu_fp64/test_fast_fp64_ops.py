"""Verification for optimized CPU FP64 Mattes, separable CC, and fused filtering."""

import unittest

import numpy as np
from numba import config as numba_config, get_num_threads, set_num_threads


def _cap_threads(count):
    return max(1, min(int(count), int(numba_config.NUMBA_NUM_THREADS)))


def _capped_worker_list(counts):
    return tuple(dict.fromkeys(_cap_threads(c) for c in counts))

from fast_ants.core.fields import DisplacementField
from fast_ants.core.results import NoValidSamplesError
from fast_ants.core.transforms import AffineTransform
from fast_ants.core.types import Grid, Image
from fast_ants.backends.cpu.fp64.filter_kernels import (
    convolve_field_axis,
    mix_field_and_zero_boundary,
)
from fast_ants.backends.cpu.fp64.filtering import smooth_field, smooth_image
from fast_ants.backends.cpu.fp64.fields import (
    _InversionWorkspace,
    compose_fields,
    invert_field,
    jacobian_determinant,
    scale_update,
    scaled_compose_fields,
)
from fast_ants.backends.cpu.fp64.metrics.cc import neighborhood_cc, neighborhood_cc_pair
from fast_ants.backends.cpu.fp64.metrics.linear_fused import zero_support64
from fast_ants.backends.cpu.fp64.metrics.mattes import MattesMetric
from fast_ants.pipeline.gaussian import discrete_gaussian_kernel
from fast_ants.pipeline.models64 import ComposedLinearModel, LinearModel


class FastFP64OpsTests(unittest.TestCase):
    def test_zero_support64_matches_cropped_neighborhoods_and_rejects_nonfinite(self):
        data = np.zeros((6, 8, 10), np.float64)
        data[2:4, 3:5, 4:7] = 1.5
        data[0, 0, 0] = -0.0
        data[1, 1, 1] = np.nan
        data[5, 7, 9] = np.inf
        actual = zero_support64(data)
        expected = np.empty(data.shape, np.bool_)
        for z, y, x in np.ndindex(data.shape):
            block = data[max(0, z - 1):z + 3, max(0, y - 1):y + 3, max(0, x - 1):x + 3]
            expected[z, y, x] = not np.any(block != 0.0)
        np.testing.assert_array_equal(actual, expected)

    def test_streaming_mattes_matches_masked_reference_across_geometries_and_models(self):
        threads = get_num_threads()
        try:
            for shape, oblique, dc in (
                ((13, 15, 17), False, 0.0),
                ((11, 13, 15), True, 4096.0),
                ((128, 128, 64), False, 0.0),
            ):
                matrix = np.eye(4)
                if oblique:
                    ang = 0.19
                    matrix[:3, :3] = np.array([
                        [np.cos(ang), -np.sin(ang), 0.0],
                        [np.sin(ang), np.cos(ang), 0.0],
                        [0.0, 0.0, 1.0],
                    ]) @ np.diag([0.8, 1.2, 1.7])
                    matrix[:3, 3] = [14.0, -21.0, 7.0]
                else:
                    matrix[:3, :3] = np.diag([0.9, 1.1, 1.3])
                grid = Grid(shape, matrix)
                nz, ny, nx = shape
                z, y, x = np.indices(shape, dtype=np.float64)
                core = (
                    (z - nz / 2.0) ** 2 / max(1.0, (nz / 3.0) ** 2)
                    + (y - ny / 2.0) ** 2 / max(1.0, (ny / 3.0) ** 2)
                    + (x - nx / 2.0) ** 2 / max(1.0, (nx / 3.0) ** 2)
                ) <= 1.0
                fixed_arr = np.where(core, np.sin(0.2 * x) + np.cos(0.15 * y) + 0.07 * z + 2.0 + dc, 0.0)
                moving_arr = np.where(core, np.sin(0.2 * x + 0.06) + np.cos(0.15 * y - 0.05) + 0.06 * z + 2.3 + dc, 0.0)
                fixed = Image(fixed_arr, grid)
                moving = Image(moving_arr, grid)
                mask = Image(np.ones(shape, np.float64), grid)

                fused = MattesMetric(fixed, moving, bins=32)
                ref = MattesMetric(fixed, moving, bins=32, moving_mask=mask)
                if shape[0] < 64:
                    models_params = (
                        (LinearModel('Rigid', grid.center), np.array([0.04, -0.02, 0.03, 0.4, -0.3, 0.2])),
                        (
                            ComposedLinearModel(
                                'Affine',
                                grid.center,
                                AffineTransform.centered(np.diag([0.98, 1.01, 0.99]), [0.1, -0.1, 0.05], grid.center),
                            ),
                            np.array([0.99, 0.01, -0.01, -0.01, 1.01, 0.01, 0.01, -0.01, 0.98, 0.2, -0.15, 0.1]),
                        ),
                    )
                else:
                    models_params = (
                        (LinearModel('Affine', grid.center), np.array([0.99, 0.013, 0.004, -0.011, 1.0, 0.012, -0.003, -0.014, 0.99, 0.31, -0.23, 0.17])),
                    )
                for model, params in models_params:
                    for workers in _capped_worker_list((1, 4)):
                        set_num_threads(workers)
                        for deriv in (False, True):
                            with self.subTest(shape=shape, oblique=oblique, model=type(model).__name__, workers=workers, deriv=deriv):
                                actual = fused.evaluate(model, params, derivative=deriv)
                                expected = ref.evaluate(model, params, derivative=deriv)
                                self.assertEqual(actual.valid_points, expected.valid_points)
                                self.assertLess(abs(actual.value - expected.value), 1e-11)
                                np.testing.assert_allclose(actual.derivative, expected.derivative, rtol=1e-10, atol=1e-11)
                if shape[0] >= 64:
                    self.assertTrue(fused._fused_zero_support is not None and fused._fused_zero_support is not False)
                    saved_zs = fused._fused_zero_support
                    fused._fused_zero_support = False
                    nozs = fused.evaluate(models_params[0][0], models_params[0][1], derivative=True)
                    fused._fused_zero_support = saved_zs
                    withzs = fused.evaluate(models_params[0][0], models_params[0][1], derivative=True)
                    self.assertEqual(withzs.valid_points, nozs.valid_points)
                    self.assertLess(abs(withzs.value - nozs.value), 1e-12)
                    np.testing.assert_allclose(withzs.derivative, nozs.derivative, rtol=1e-11, atol=1e-12)

                far = LinearModel('Rigid', grid.center)
                with self.assertRaises(NoValidSamplesError):
                    fused.evaluate(far, np.array([0.0, 0.0, 0.0, 5000.0, 5000.0, 5000.0]), derivative=False)
        finally:
            set_num_threads(threads)

    def _centered_cc_oracle(self, fixed_arr, moving_arr, grad_f, grad_m, radii):
        nz, ny, nx = fixed_arr.shape
        rx, ry, rz = radii if isinstance(radii, tuple) else (radii, radii, radii)
        fwd = np.zeros((3, nz, ny, nx), np.float64)
        rev = np.zeros((3, nz, ny, nx), np.float64)
        fs = 0.0
        eps = np.finfo(np.float64).eps
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    fblk = fixed_arr[max(0, z - rz):min(nz, z + rz + 1),
                                     max(0, y - ry):min(ny, y + ry + 1),
                                     max(0, x - rx):min(nx, x + rx + 1)]
                    mblk = moving_arr[max(0, z - rz):min(nz, z + rz + 1),
                                      max(0, y - ry):min(ny, y + ry + 1),
                                      max(0, x - rx):min(nx, x + rx + 1)]
                    df = fblk - fblk.mean()
                    dm = mblk - mblk.mean()
                    ff = float(np.sum(df * df))
                    mm = float(np.sum(dm * dm))
                    fm = float(np.sum(df * dm))
                    prod = ff * mm
                    score = fm * fm / prod if abs(prod) > eps else 1.0
                    fs -= score
                    if ff > eps and mm > eps:
                        cf = fixed_arr[z, y, x] - fblk.mean()
                        cm = moving_arr[z, y, x] - mblk.mean()
                        fw = 2.0 * fm / prod * (cf - fm / mm * cm)
                        rw = 2.0 * fm / prod * (cm - fm / ff * cf)
                        fwd[:, z, y, x] = fw * grad_m[:, z, y, x]
                        rev[:, z, y, x] = rw * grad_f[:, z, y, x]
        return fs / fixed_arr.size, fwd, rev

    def test_separable_cc_pair_matches_reference_and_supports_dirty_buffer_reuse(self):
        rng = np.random.default_rng(6401)
        threads = get_num_threads()
        try:
            for oblique in (False, True):
                matrix = np.eye(4)
                if oblique:
                    ang = 0.23
                    matrix[:3, :3] = np.array([
                        [np.cos(ang), -np.sin(ang), 0.0],
                        [np.sin(ang), np.cos(ang), 0.0],
                        [0.0, 0.0, 1.0],
                    ]) @ np.diag([0.7, 1.3, 2.1])
                    matrix[:3, 3] = [17.0, -33.0, 9.0]
                else:
                    matrix[:3, :3] = np.diag([0.75, 1.25, 2.0])
                for shape in ((4, 5, 7), (7, 9, 13)):
                    grid = Grid(shape, matrix)
                    f0 = rng.uniform(0.2, 0.8, shape)
                    m0 = rng.uniform(0.1, 0.9, shape)
                    for kind in ('normal', 'dc', 'flat'):
                        fixed_arr, moving_arr = f0.copy(), m0.copy()
                        if kind == 'dc':
                            fixed_arr += 4096.0
                            moving_arr -= 8192.0
                        elif kind == 'flat':
                            fixed_arr.fill(1e6)
                            moving_arr.fill(-2e6)
                        fixed = Image(fixed_arr, grid)
                        moving = Image(moving_arr, grid)
                        for radius in (0, 2, (1, 2, 0), 9):
                            if kind == 'dc':
                                # Compare large-DC inputs against centered oracle; old sum-of-squares
                                # neighborhood_cc suffers ~1e-8 catastrophic cancellation on large DC.
                                ref_norm_f = neighborhood_cc(Image(f0, grid), Image(m0, grid), radius)
                                ref_norm_m = neighborhood_cc(Image(m0, grid), Image(f0, grid), radius)
                                ref_val, ref_fwd, ref_rev = self._centered_cc_oracle(
                                    fixed_arr, moving_arr, ref_norm_m.update.data, ref_norm_f.update.data, radius
                                )
                                # Compute exact gradient_at_points via zero-dc finite differences for centered oracle.
                                from fast_ants.backends.cpu.common.geometry import grid_points
                                from fast_ants.backends.cpu.fp64.gradients import gradient_at_points
                                gf = np.empty((3, *shape), np.float64)
                                gm = np.empty((3, *shape), np.float64)
                                for zz in range(shape[0]):
                                    pts = grid_points(grid.index_to_lps, shape, zz, zz + 1)
                                    gf[:, zz] = gradient_at_points(Image(f0, grid), pts).T.reshape(3, *shape[1:])
                                    gm[:, zz] = gradient_at_points(Image(m0, grid), pts).T.reshape(3, *shape[1:])
                                ref_val, ref_fwd, ref_rev = self._centered_cc_oracle(fixed_arr, moving_arr, gf, gm, radius)
                                expected_count = fixed_arr.size
                            else:
                                ref_f = neighborhood_cc(fixed, moving, radius)
                                ref_m = neighborhood_cc(moving, fixed, radius)
                                ref_val, ref_fwd, ref_rev = ref_f.value, ref_f.update.data, ref_m.update.data
                                expected_count = ref_f.valid_points
                            out_f = np.full((3, *shape), np.nan, np.float64)
                            out_r = np.full((3, *shape), 777.0, np.float64)
                            for workers in _capped_worker_list((1, 4)):
                                set_num_threads(workers)
                                fwd, rev = neighborhood_cc_pair(
                                    fixed, moving, radius, out_forward=out_f, out_reverse=out_r
                                )
                                with self.subTest(oblique=oblique, shape=shape, kind=kind, radius=radius, workers=workers):
                                    self.assertIs(fwd.update.data, out_f)
                                    self.assertIs(rev.update.data, out_r)
                                    self.assertEqual(fwd.valid_points, expected_count)
                                    self.assertEqual(rev.valid_points, expected_count)
                                    self.assertLess(abs(fwd.value - ref_val), 1e-11)
                                    self.assertLess(abs(rev.value - ref_val), 1e-11)
                                    self.assertTrue(np.isfinite(out_f).all() and np.isfinite(out_r).all())
                                    np.testing.assert_allclose(fwd.update.data, ref_fwd, atol=1e-10, rtol=1e-10)
                                    np.testing.assert_allclose(rev.update.data, ref_rev, atol=1e-10, rtol=1e-10)
        finally:
            set_num_threads(threads)

    def test_fused_field_smoothing_and_chunked_recursive_smoothing(self):
        rng = np.random.default_rng(6402)
        grid = Grid((18, 22, 26), np.eye(4))
        field_data = rng.normal(0.0, 1.0, (3, *grid.shape_zyx))
        field = DisplacementField(field_data, grid)
        threads = get_num_threads()
        try:
            for workers in _capped_worker_list((1, 4)):
                set_num_threads(workers)
                buffers = [np.empty_like(field_data), np.empty_like(field_data)]
                for variance in (0.0, 0.25, 3.0):
                    if variance == 0.0:
                        expected = field_data.copy()
                    else:
                        v = field_data
                        for dim in range(3):
                            k = discrete_gaussian_kernel(variance, grid.shape_xyz[dim])
                            v = convolve_field_axis(v, k, dim)
                        w = 1.0 - variance / 0.5 if variance < 0.5 else 1.0
                        expected = mix_field_and_zero_boundary(v, field_data, w)
                    got_nobuf = smooth_field(field, variance)
                    got_buf = smooth_field(field, variance, _buffers=buffers)
                    np.testing.assert_allclose(got_nobuf.data, expected, atol=1e-13, rtol=1e-13)
                    np.testing.assert_allclose(got_buf.data, expected, atol=1e-13, rtol=1e-13)
                    self.assertFalse(np.shares_memory(got_nobuf.data, field.data))

            img_data = rng.normal(0.0, 1.0, (24, 28, 32))
            img = Image(img_data, Grid((24, 28, 32), np.eye(4)))
            set_num_threads(1)
            ref_img = smooth_image(img, 1.2)
            set_num_threads(_cap_threads(4))
            par_img = smooth_image(img, 1.2)
            np.testing.assert_allclose(par_img.data, ref_img.data, atol=1e-12, rtol=1e-12)
        finally:
            set_num_threads(threads)

    def test_packed_nonorm_inverse_scaled_compose_and_jacobian_det64(self):
        rng = np.random.default_rng(6403)
        ang = 0.15
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([0.85, 1.15, 1.4])
        shape = (18, 22, 24)
        grid = Grid(shape, matrix)
        values = rng.normal(0.0, 0.12, (3, *shape))
        values[:, 0, :, :] = 0.0; values[:, -1, :, :] = 0.0
        values[:, :, 0, :] = 0.0; values[:, :, -1, :] = 0.0
        values[:, :, :, 0] = 0.0; values[:, :, :, -1] = 0.0
        forward = DisplacementField(values, grid)
        inner = DisplacementField(rng.normal(0.0, 0.08, (3, *shape)), grid)

        ws_unpacked = _InversionWorkspace(shape, packed=False)
        ws_packed = _InversionWorkspace(shape, packed=True)
        out_a = np.empty_like(values)
        out_b = np.empty_like(values)
        inv_a = invert_field(forward, max_iterations=8, _workspace=ws_unpacked, _output=out_a)
        inv_b = invert_field(forward, max_iterations=8, _workspace=ws_packed, _output=out_b)
        self.assertEqual(inv_a.stop_reason, inv_b.stop_reason)
        self.assertEqual(inv_a.history, inv_b.history)
        np.testing.assert_array_equal(inv_a.field.data, inv_b.field.data)

        scaled, details = scale_update(forward, 0.1)
        ref_comp = compose_fields(scaled, inner)
        out_comp = np.empty_like(values)
        valid_comp = np.empty(shape, np.bool_)
        fused_comp = scaled_compose_fields(forward, details['scale'], inner, _output=out_comp, _valid=valid_comp)
        self.assertIs(fused_comp.data, out_comp)
        np.testing.assert_array_equal(fused_comp.data, ref_comp.data)

        jdet = jacobian_determinant(forward)
        inv_lin = grid.lps_to_index[:3, :3]
        expected_det = np.empty(shape, np.float64)
        for z, y, x in np.ndindex(shape):
            d_idx = np.zeros((3, 3), np.float64)
            for ax, idx, sz in ((0, x, shape[2]), (1, y, shape[1]), (2, z, shape[0])):
                lo, hi = max(idx - 1, 0), min(idx + 1, sz - 1)
                if hi > lo:
                    for c in range(3):
                        if ax == 0:
                            delta = values[c, z, y, hi] - values[c, z, y, lo]
                        elif ax == 1:
                            delta = values[c, z, hi, x] - values[c, z, lo, x]
                        else:
                            delta = values[c, hi, y, x] - values[c, lo, y, x]
                        d_idx[c, ax] = delta / (hi - lo)
            jmat = d_idx @ inv_lin + np.eye(3)
            expected_det[z, y, x] = np.linalg.det(jmat)
        np.testing.assert_allclose(jdet, expected_det, rtol=1e-13, atol=1e-13)

    def test_oblique_cc_pair64_ystrip_fast_shift_matches_slow_origin_path(self):
        rng = np.random.default_rng(6404)
        ang = 0.21
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([0.85, 1.2, 1.75])
        shape = (18, 44, 36)
        grid_fast = Grid(shape, matrix)
        far_matrix = matrix.copy()
        far_matrix[:3, 3] = [2e7, -2e7, 1e7]
        grid_slow = Grid(shape, far_matrix)

        f_arr = rng.uniform(0.2, 1.2, shape)
        m_arr = rng.uniform(0.1, 1.3, shape)
        threads = get_num_threads()
        try:
            set_num_threads(_cap_threads(4))
            ref_f, ref_r = neighborhood_cc_pair(Image(f_arr, grid_slow), Image(m_arr, grid_slow), 2)
            fwd, rev = neighborhood_cc_pair(Image(f_arr, grid_fast), Image(m_arr, grid_fast), 2)
            self.assertAlmostEqual(fwd.value, ref_f.value, delta=1e-9)
            self.assertAlmostEqual(rev.value, ref_r.value, delta=1e-9)
            np.testing.assert_allclose(fwd.update.data, ref_f.update.data, rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(rev.update.data, ref_r.update.data, rtol=1e-8, atol=1e-8)
        finally:
            set_num_threads(threads)

    def test_cc_pair64_2d_grid_determinism_and_invert_pull64(self):
        from fast_ants.backends.cpu.fp64.fields import invert_field
        from fast_ants.backends.cpu.fp64.metrics.cc_pair import local_cc_pair
        from fast_ants.backends.cpu.fp64.sampling import apply_image
        from fast_ants.core.fields import DisplacementField
        from fast_ants.core.transforms import CompositeTransform

        rng = np.random.default_rng(6409)
        ang = 0.22
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([0.85, 1.2, 1.6])
        shape = (19, 37, 41)
        grid = Grid(shape, matrix)
        f_arr = rng.uniform(0.2, 1.2, shape)
        m_arr = rng.uniform(0.1, 1.3, shape)
        radii = np.array([2, 2, 2], np.int64)
        threads = get_num_threads()
        try:
            set_num_threads(1)
            fs1, rs1, fw1, rw1 = local_cc_pair(f_arr, m_arr, radii, grid.index_to_lps,
                                               grid.origin, grid.lps_to_index[:3, :3], grid.spacing_xyz)
            for workers in _capped_worker_list((2, 4, 8)):
                set_num_threads(workers)
                fsw, rsw, fww, rww = local_cc_pair(f_arr, m_arr, radii, grid.index_to_lps,
                                                   grid.origin, grid.lps_to_index[:3, :3], grid.spacing_xyz)
                self.assertEqual(fsw, fs1)
                self.assertEqual(rsw, rs1)
                np.testing.assert_array_equal(fww, fw1)
                np.testing.assert_array_equal(rww, rw1)
        finally:
            set_num_threads(threads)

        disp = rng.normal(0.0, 0.15, (3, *shape))
        disp[:, 0, :, :] = 0.0; disp[:, -1, :, :] = 0.0
        disp[:, :, 0, :] = 0.0; disp[:, :, -1, :] = 0.0
        disp[:, :, :, 0] = 0.0; disp[:, :, :, -1] = 0.0
        inv = invert_field(DisplacementField(disp, grid), max_iterations=6)
        self.assertTrue(np.isfinite(inv.field.data).all())
        pulled = apply_image(Image(m_arr, grid), grid, fixed_to_moving=inv.field)
        self.assertTrue(np.isfinite(pulled.data).all())
        pulled_comp = apply_image(
            Image(m_arr, grid), grid,
            fixed_to_moving=CompositeTransform((AffineTransform.centered(np.eye(3), [0.1, -0.2, 0.15], grid.center), inv.field)),
        )
        self.assertTrue(np.isfinite(pulled_comp.data).all())


if __name__ == '__main__':
    unittest.main()
