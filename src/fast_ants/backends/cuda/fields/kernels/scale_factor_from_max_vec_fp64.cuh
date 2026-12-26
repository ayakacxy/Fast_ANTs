const double* p = reinterpret_cast<const double*>(params);
double s0 = double(max_vec[0]) / p[0];
double s1 = double(max_vec[1]) / p[1];
double s2 = double(max_vec[2]) / p[2];
double max_norm = sqrt(s0 * s0 + s1 * s1 + s2 * s2);
out0[0] = (max_norm > 0.0) ? float(p[3] / max_norm) : float(p[3]);
