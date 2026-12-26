uint gid = thread_position_in_grid.x, lane = gid % 32u, task = gid / 32u;
uint begin = task_begins[task], end = task_ends[task];
bool safe_meta = meta[1] && meta[2];
threadgroup int tg_mi[32];
threadgroup uint tg_nzg[32];
threadgroup float tg_w[128];
threadgroup float tg_dw[128];
threadgroup float tg_int[32u * P];
float2 acc_j = float2(0);
float2 acc_d[P];
for (uint p = 0; p < P; p++) acc_d[p] = float2(0);
uint row_count = 0, bad = 0;
uint lin_base = 24u, tr_base = 24u + 9u * P, plan_base = 24u + 12u * P;
for (uint base = begin; base < end; base += 32u) {
  uint logical = base + lane;
  int mi = -1;
  uint nzg = 0u;
  if (logical < end) {
    uint n = fixed_indices[logical];
    uint state = states[n];
    if (state & 1u) {
      float mv = moving[n];
      if (!metal::isfinite(mv)) {
        bad++;
      } else if (mv >= static_c[3] && mv <= static_c[4]) {
        row_count++;
        mi = bin_indices[n];
        float frac = fractions[n];
        for (int slot = 0; slot < 4; slot++) {
          float arg = float(slot - 1) - frac;
          tg_w[lane * 4u + uint(slot)] = cubic(arg);
          tg_dw[lane * 4u + uint(slot)] = cubic_derivative(arg);
        }
        bool planned = safe_meta && (state & 2u);
        if (!(planned && (state & 4u))) {
#if USE_DENSE
          float3 pt = float3(float(n % meta[3]), float((n / meta[3]) % meta[4]), float(n / (meta[3] * meta[4])));
#else
          float3 pt = float3(points[3*n], points[3*n+1], points[3*n+2]);
#endif
          float3 grad = float3(gradients[3*n], gradients[3*n+1], gradients[3*n+2]);
          float3 dpt = float3(pt.x - static_c[32], pt.y - static_c[33], pt.z - static_c[34]);
          bool all_finite = true;
          float local_all[3];
          bool computed_local = false;
          for (uint p = 0; p < P; p++) {
            int kind = as_type<int>(control[plan_base + p * 3u]);
            float intensity = 0.0f;
            if (planned && kind == 2) {
              int comp = as_type<int>(control[plan_base + p * 3u + 1u]);
              intensity = grad[comp];
            } else if (planned && kind == 1) {
              int comp = as_type<int>(control[plan_base + p * 3u + 1u]);
              int jcol = as_type<int>(control[plan_base + p * 3u + 2u]);
              float lv = static_c[29 + jcol]
                       + static_c[20 + jcol * 3 + 0] * dpt.x
                       + static_c[20 + jcol * 3 + 1] * dpt.y
                       + static_c[20 + jcol * 3 + 2] * dpt.z;
              intensity = grad[comp] * lv;
            } else if (planned && kind == 3) {
              int jcol = as_type<int>(control[plan_base + p * 3u + 1u]);
              float lv = static_c[29 + jcol]
                       + static_c[20 + jcol * 3 + 0] * dpt.x
                       + static_c[20 + jcol * 3 + 1] * dpt.y
                       + static_c[20 + jcol * 3 + 2] * dpt.z;
              for (int c = 0; c < 3; c++) {
                float sp = as_type<float>(control[lin_base + p * 9u + uint(c) * 3u + uint(jcol)]) * lv;
                intensity = metal::fma(grad[c], sp, intensity);
              }
            } else if (planned && kind == 4) {
              for (int c = 0; c < 3; c++)
                intensity = metal::fma(grad[c], as_type<float>(control[tr_base + p * 3u + uint(c)]), intensity);
            } else {
              if (!computed_local) {
                for (int c = 0; c < 3; c++)
                  local_all[c] = static_c[29 + c]
                               + static_c[20 + c * 3 + 0] * dpt.x
                               + static_c[20 + c * 3 + 1] * dpt.y
                               + static_c[20 + c * 3 + 2] * dpt.z;
                computed_local = true;
              }
              for (int c = 0; c < 3; c++) {
                float sp = as_type<float>(control[tr_base + p * 3u + uint(c)]);
                for (int j = 0; j < 3; j++)
                  sp = metal::fma(as_type<float>(control[lin_base + p * 9u + uint(c) * 3u + uint(j)]), local_all[j], sp);
                intensity = metal::fma(grad[c], sp, intensity);
              }
            }
            if (!metal::isfinite(intensity)) all_finite = false;
            tg_int[lane * P + p] = intensity;
          }
          if (!all_finite) { bad++; mi = -1; }
          else { nzg = 1u; }
        }
      }
    }
  }
  tg_mi[lane] = mi;
  tg_nzg[lane] = nzg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < B) {
    uint batch_len = metal::min(32u, end - base);
    for (uint s = 0u; s < batch_len; s++) {
      int mi_s = tg_mi[s];
      uint slot = uint(int(lane) - (mi_s - 1));
      if (mi_s >= 0 && slot < 4u) {
        acc_j = compensated(acc_j, tg_w[s * 4u + slot]);
        if (tg_nzg[s]) {
          float dws = tg_dw[s * 4u + slot];
          for (uint p = 0; p < P; p++)
            acc_d[p] = compensated(acc_d[p], tg_int[s * P + p] * dws);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lane < B) {
  uint dst = task * B * K + lane * K;
  out0[dst] = acc_j.x;
  for (uint p = 0; p < P; p++) out0[dst + 1u + p] = acc_d[p].x;
}
uint selected = metal::simd_sum(row_count), invalid = metal::simd_sum(bad);
if (lane == 0) {
  out1[task] = selected;
  out2[task] = invalid;
}
