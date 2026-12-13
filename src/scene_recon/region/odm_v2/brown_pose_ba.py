#!/usr/bin/env python3
"""C++17 + OpenMP non-linear Brown-camera pose-only bundle adjustment engine.

Implements exact single-pose and batch parallel OpenMP Levenberg-Marquardt
pose refinement with fixed 3D landmarks and fixed OpenSfM Brown intrinsics:
  - Exact OpenSfM Brown distortion `(focal_x, focal_y, c_x, c_y, k1, k2, k3, p1, p2)`
    in normalized image coordinates with pixel scale `max(width, height)`.
  - Exact analytic `2x6` Jacobians w.r.t. left `se(3)` perturbation
    `xi = [dphi_x, dphi_y, dphi_z, dt_x, dt_y, dt_z]`, where
    `R_new = Exp([dphi]_x) @ R` and `t_new = Exp([dphi]_x) @ t + dt`.
  - Huber or SoftL1 IRLS robust loss inside damped Levenberg-Marquardt.
  - Exact `6x6` posterior covariance `(J^T W J + lambda I)^{-1} * s^2` and exact
    first-order Jacobian propagation into UTM `(easting, northing, altamsl)` and
    `(roll_rad, pitch_rad, yaw_rad)` variances.

Uses the exact same `prebuild_so(cache_dir)` + `.so`-first loading pattern as
`fast_triangulate.py` so compiler-less containers can load a prebuilt `.so`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void exp_so3(const double w[3], double dR[9]) {
    const double wx = w[0], wy = w[1], wz = w[2];
    const double th2 = wx * wx + wy * wy + wz * wz;
    double a, b;
    if (th2 < 1e-12) {
        a = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0;
        b = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0;
    } else {
        const double th = std::sqrt(th2);
        a = std::sin(th) / th;
        b = (1.0 - std::cos(th)) / th2;
    }
    // dR = I + a * [w]_x + b * [w]_x^2
    const double wx2 = wx * wx, wy2 = wy * wy, wz2 = wz * wz;
    const double wxy = wx * wy, wxz = wx * wz, wyz = wy * wz;
    dR[0] = 1.0 - b * (wy2 + wz2);
    dR[1] = -a * wz + b * wxy;
    dR[2] =  a * wy + b * wxz;
    dR[3] =  a * wz + b * wxy;
    dR[4] = 1.0 - b * (wx2 + wz2);
    dR[5] = -a * wx + b * wyz;
    dR[6] = -a * wy + b * wxz;
    dR[7] =  a * wx + b * wyz;
    dR[8] = 1.0 - b * (wx2 + wy2);
}

inline void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        const double a0 = A[3 * r + 0], a1 = A[3 * r + 1], a2 = A[3 * r + 2];
        C[3 * r + 0] = a0 * B[0] + a1 * B[3] + a2 * B[6];
        C[3 * r + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
        C[3 * r + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
}

inline void mat3_vec3(const double A[9], const double v[3], double out[3]) {
    out[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    out[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    out[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

// Re-orthonormalize 3x3 rotation matrix via modified Gram-Schmidt (prevents drift over iters)
inline void orthonormalize3(double R[9]) {
    double r0[3] = {R[0], R[1], R[2]};
    double r1[3] = {R[3], R[4], R[5]};
    const double n0 = std::sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
    if (n0 <= 1e-30) return;
    r0[0] /= n0; r0[1] /= n0; r0[2] /= n0;
    const double d01 = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
    r1[0] -= d01 * r0[0]; r1[1] -= d01 * r0[1]; r1[2] -= d01 * r0[2];
    const double n1 = std::sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
    if (n1 <= 1e-30) return;
    r1[0] /= n1; r1[1] /= n1; r1[2] /= n1;
    const double r2[3] = {
        r0[1] * r1[2] - r0[2] * r1[1],
        r0[2] * r1[0] - r0[0] * r1[2],
        r0[0] * r1[1] - r0[1] * r1[0]
    };
    R[0] = r0[0]; R[1] = r0[1]; R[2] = r0[2];
    R[3] = r1[0]; R[4] = r1[1]; R[5] = r1[2];
    R[6] = r2[0]; R[7] = r2[1]; R[8] = r2[2];
}

// Cholesky solve for 6x6 SPD matrix A * x = b
inline bool solve_spd6(const double A[36], const double b[6], double x[6]) {
    double L[36] = {0};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[6 * i + j];
            for (int k = 0; k < j; ++k) s -= L[6 * i + k] * L[6 * j + k];
            if (i == j) {
                if (!std::isfinite(s) || s <= 1e-30) return false;
                L[6 * i + i] = std::sqrt(s);
            } else {
                L[6 * i + j] = s / L[6 * j + j];
            }
        }
    }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[6 * i + k] * y[k];
        y[i] = s / L[6 * i + i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= L[6 * k + i] * x[k];
        x[i] = s / L[6 * i + i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

// Exact 6x6 matrix inverse via Gauss-Jordan with partial pivoting
inline bool invert_mat6(const double A[36], double Ainv[36]) {
    double M[6][12];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            M[i][j] = A[6 * i + j];
            M[i][6 + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double maxv = std::fabs(M[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            const double v = std::fabs(M[r][col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (!std::isfinite(maxv) || maxv < 1e-30) return false;
        if (piv != col) {
            for (int c = col; c < 12; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double inv_diag = 1.0 / M[col][col];
        for (int c = col; c < 12; ++c) M[col][c] *= inv_diag;
        for (int r = 0; r < 6; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            if (f == 0.0) continue;
            for (int c = col; c < 12; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            const double v = 0.5 * (M[i][6 + j] + M[j][6 + i]);
            if (!std::isfinite(v)) return false;
            Ainv[6 * i + j] = v;
        }
    }
    return true;
}

inline void robust_loss_weight(double r, double delta, int loss_type, double& rho, double& w) {
    if (loss_type == 1) {
        // SoftL1: rho(r) = delta^2 * (sqrt(1 + (r/delta)^2) - 1)
        const double q = r / delta;
        const double s = std::sqrt(1.0 + q * q);
        rho = (delta * delta) * (s - 1.0);
        w = 1.0 / s;
    } else {
        // Huber: rho(r) = 0.5*r^2 if r <= delta else delta*(r - 0.5*delta)
        if (r <= delta) {
            rho = 0.5 * r * r;
            w = 1.0;
        } else {
            rho = delta * (r - 0.5 * delta);
            w = delta / r;
        }
    }
}

// Exact OpenSfM Brown projection + analytic 2x6 pixel Jacobian w.r.t. left se(3) [dphi, dt]
inline void project_brown_and_jac(
    const double Xc[3],
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    double& u_norm, double& v_norm,
    double Ju[6], double Jv[6]
) {
    const double iz = 1.0 / Xc[2];
    const double x = Xc[0] * iz;
    const double y = Xc[1] * iz;
    const double x2 = x * x;
    const double y2 = y * y;
    const double xy = x * y;
    const double r2 = x2 + y2;

    const double rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const double drad = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2);

    const double xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2);
    const double yd = y * rad + 2.0 * p2 * xy + p1 * (r2 + 2.0 * y2);
    u_norm = fx * xd + cx;
    v_norm = fy * yd + cy;

    // d(xd, yd) / d(x, y)
    const double dxd_dx = rad + 2.0 * x2 * drad + 2.0 * p1 * y + 6.0 * p2 * x;
    const double dxd_dy = 2.0 * xy * drad + 2.0 * p1 * x + 2.0 * p2 * y;
    const double dyd_dx = dxd_dy;
    const double dyd_dy = rad + 2.0 * y2 * drad + 2.0 * p2 * x + 6.0 * p1 * y;

    // d(x, y) / d(dphi_x, dphi_y, dphi_z, dt_x, dt_y, dt_z)
    const double dx_dxi[6] = {-xy, 1.0 + x2, -y, iz, 0.0, -x * iz};
    const double dy_dxi[6] = {-(1.0 + y2), xy, x, 0.0, iz, -y * iz};

    const double Fx = fx * scale;
    const double Fy = fy * scale;
    for (int c = 0; c < 6; ++c) {
        Ju[c] = Fx * (dxd_dx * dx_dxi[c] + dxd_dy * dy_dxi[c]);
        Jv[c] = Fy * (dyd_dx * dx_dxi[c] + dyd_dy * dy_dxi[c]);
    }
}

inline void project_brown_only(
    const double Xc[3],
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double& u_norm, double& v_norm
) {
    const double iz = 1.0 / Xc[2];
    const double x = Xc[0] * iz;
    const double y = Xc[1] * iz;
    const double r2 = x * x + y * y;
    const double rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const double xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double yd = y * rad + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y);
    u_norm = fx * xd + cx;
    v_norm = fy * yd + cy;
}

inline void solve_single_pose(
    int n_obs,
    const double* X_world,   // (n_obs, 3)
    const double* uv_norm,   // (n_obs, 2)
    const double* R_in,      // (9,)
    const double* t_in,      // (3,)
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    int max_iters,
    double huber_delta_px,
    int loss_type,
    double inlier_thresh_px,
    double min_depth,
    double lambda_reg,
    double min_sigma_px,
    double* R_out,           // (9,)
    double* t_out,           // (3,)
    double* res_xy_px_out,   // (n_obs, 2)
    uint8_t* inlier_out,     // (n_obs,)
    double* hessian_out,     // (36,)
    double* cov_out,         // (36,)
    double* sigma2_out,
    int32_t* num_inliers_out,
    int32_t* iters_out,
    uint8_t* converged_out
) {
    double R[9], t[3];
    std::memcpy(R, R_in, 9 * sizeof(double));
    std::memcpy(t, t_in, 3 * sizeof(double));

    auto eval_cost_and_normal = [&](
        const double R_cur[9], const double t_cur[3],
        double& total_cost, double H[36], double g[6], int& n_front
    ) {
        total_cost = 0.0;
        n_front = 0;
        std::memset(H, 0, 36 * sizeof(double));
        std::memset(g, 0, 6 * sizeof(double));
        for (int i = 0; i < n_obs; ++i) {
            const double* X = X_world + 3 * i;
            const double Xc[3] = {
                R_cur[0] * X[0] + R_cur[1] * X[1] + R_cur[2] * X[2] + t_cur[0],
                R_cur[3] * X[0] + R_cur[4] * X[1] + R_cur[5] * X[2] + t_cur[1],
                R_cur[6] * X[0] + R_cur[7] * X[1] + R_cur[8] * X[2] + t_cur[2]
            };
            if (Xc[2] <= min_depth) continue;
            ++n_front;
            double u, v, Ju[6], Jv[6];
            project_brown_and_jac(
                Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, scale, u, v, Ju, Jv
            );
            const double eu = (u - uv_norm[2 * i + 0]) * scale;
            const double ev = (v - uv_norm[2 * i + 1]) * scale;
            const double r = std::hypot(eu, ev);
            double rho, w;
            robust_loss_weight(r, huber_delta_px, loss_type, rho, w);
            total_cost += rho;
            for (int a = 0; a < 6; ++a) {
                const double wJua = w * Ju[a];
                const double wJva = w * Jv[a];
                g[a] += wJua * eu + wJva * ev;
                for (int b = a; b < 6; ++b) {
                    H[6 * a + b] += wJua * Ju[b] + wJva * Jv[b];
                }
            }
        }
        for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < a; ++b) {
                H[6 * a + b] = H[6 * b + a];
            }
        }
    };

    auto eval_cost_only = [&](const double R_cur[9], const double t_cur[3], double& total_cost, int& n_front) {
        total_cost = 0.0;
        n_front = 0;
        for (int i = 0; i < n_obs; ++i) {
            const double* X = X_world + 3 * i;
            const double Xc[3] = {
                R_cur[0] * X[0] + R_cur[1] * X[1] + R_cur[2] * X[2] + t_cur[0],
                R_cur[3] * X[0] + R_cur[4] * X[1] + R_cur[5] * X[2] + t_cur[1],
                R_cur[6] * X[0] + R_cur[7] * X[1] + R_cur[8] * X[2] + t_cur[2]
            };
            if (Xc[2] <= min_depth) continue;
            ++n_front;
            double u, v;
            project_brown_only(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u, v);
            const double eu = (u - uv_norm[2 * i + 0]) * scale;
            const double ev = (v - uv_norm[2 * i + 1]) * scale;
            const double r = std::hypot(eu, ev);
            double rho, w;
            robust_loss_weight(r, huber_delta_px, loss_type, rho, w);
            total_cost += rho;
        }
    };

    double cost = 0.0;
    double H[36], g[6];
    int n_front = 0;
    int iters_done = 0;
    uint8_t converged = 0;

    if (max_iters > 0 && n_obs >= 3) {
        eval_cost_and_normal(R, t, cost, H, g, n_front);
        double lam = 1e-3;
        for (int iter = 0; iter < max_iters; ++iter) {
            if (n_front < 3) break;
            double g_inf = 0.0;
            for (int a = 0; a < 6; ++a) g_inf = std::max(g_inf, std::fabs(g[a]));
            if (g_inf < 1e-12) {
                converged = 1;
                break;
            }

            bool accepted = false;
            for (int sub = 0; sub < 8; ++sub) {
                double Hd[36];
                std::memcpy(Hd, H, 36 * sizeof(double));
                for (int a = 0; a < 6; ++a) {
                    const double d = std::max(Hd[6 * a + a], 1e-6);
                    Hd[6 * a + a] += lam * d;
                }
                double neg_g[6];
                for (int a = 0; a < 6; ++a) neg_g[a] = -g[a];
                double dxi[6];
                if (!solve_spd6(Hd, neg_g, dxi)) {
                    lam = std::min(lam * 10.0, 1e12);
                    continue;
                }

                const double step_norm = std::sqrt(
                    dxi[0] * dxi[0] + dxi[1] * dxi[1] + dxi[2] * dxi[2] +
                    dxi[3] * dxi[3] + dxi[4] * dxi[4] + dxi[5] * dxi[5]
                );
                if (step_norm < 1e-10) {
                    converged = 1;
                    accepted = true;
                    break;
                }

                double dR[9], R_cand[9], Rt[3], t_cand[3];
                exp_so3(dxi, dR);
                mat3_mul(dR, R, R_cand);
                orthonormalize3(R_cand);
                mat3_vec3(dR, t, Rt);
                t_cand[0] = Rt[0] + dxi[3];
                t_cand[1] = Rt[1] + dxi[4];
                t_cand[2] = Rt[2] + dxi[5];

                double cand_cost = 0.0;
                int cand_front = 0;
                eval_cost_only(R_cand, t_cand, cand_cost, cand_front);
                if (cand_front >= std::min(n_front, 3) && cand_cost < cost) {
                    const double dec = cost - cand_cost;
                    std::memcpy(R, R_cand, 9 * sizeof(double));
                    std::memcpy(t, t_cand, 3 * sizeof(double));
                    eval_cost_and_normal(R, t, cost, H, g, n_front);
                    lam = std::max(lam / 3.0, 1e-12);
                    accepted = true;
                    ++iters_done;
                    if (dec <= 1e-14 * std::max(1.0, cost)) {
                        converged = 1;
                    }
                    break;
                } else {
                    lam = std::min(lam * 10.0, 1e12);
                }
            }
            if (converged || !accepted) {
                if (!accepted && iters_done > 0) converged = 1;
                break;
            }
        }
        if (iters_done == max_iters) converged = 1;
    } else if (max_iters == 0 && n_obs >= 3) {
        converged = 1;
    }

    // Final evaluation: per-obs residuals, inlier mask (< inlier_thresh_px), exact inlier Hessian & covariance
    double H_inl[36];
    std::memset(H_inl, 0, 36 * sizeof(double));
    int n_inl = 0;
    double weighted_sq_sum = 0.0;

    for (int i = 0; i < n_obs; ++i) {
        inlier_out[i] = 0;
        const double* X = X_world + 3 * i;
        const double Xc[3] = {
            R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0],
            R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1],
            R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2]
        };
        if (Xc[2] <= min_depth) {
            res_xy_px_out[2 * i + 0] = 1e6;
            res_xy_px_out[2 * i + 1] = 1e6;
            continue;
        }
        double u, v, Ju[6], Jv[6];
        project_brown_and_jac(
            Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, scale, u, v, Ju, Jv
        );
        const double eu = (u - uv_norm[2 * i + 0]) * scale;
        const double ev = (v - uv_norm[2 * i + 1]) * scale;
        res_xy_px_out[2 * i + 0] = eu;
        res_xy_px_out[2 * i + 1] = ev;
        const double r = std::hypot(eu, ev);
        if (r < inlier_thresh_px) {
            inlier_out[i] = 1;
            ++n_inl;
            double rho, w;
            robust_loss_weight(r, huber_delta_px, loss_type, rho, w);
            weighted_sq_sum += w * (eu * eu + ev * ev);
            for (int a = 0; a < 6; ++a) {
                const double wJua = w * Ju[a];
                const double wJva = w * Jv[a];
                for (int b = a; b < 6; ++b) {
                    H_inl[6 * a + b] += wJua * Ju[b] + wJva * Jv[b];
                }
            }
        }
    }
    for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < a; ++b) {
            H_inl[6 * a + b] = H_inl[6 * b + a];
        }
    }

    const int dof = std::max(1, 2 * n_inl - 6);
    double s2 = (n_inl > 0) ? (weighted_sq_sum / double(dof)) : 1.0;
    const double min_s2 = min_sigma_px * min_sigma_px;
    if (s2 < min_s2) s2 = min_s2;

    double H_reg[36];
    std::memcpy(H_reg, H_inl, 36 * sizeof(double));
    for (int a = 0; a < 6; ++a) H_reg[6 * a + a] += lambda_reg;

    double Hinv[36];
    if (!invert_mat6(H_reg, Hinv)) {
        std::memset(Hinv, 0, 36 * sizeof(double));
        for (int a = 0; a < 6; ++a) Hinv[6 * a + a] = 1.0 / std::max(lambda_reg, 1e-12);
    }

    std::memcpy(R_out, R, 9 * sizeof(double));
    std::memcpy(t_out, t, 3 * sizeof(double));
    std::memcpy(hessian_out, H_inl, 36 * sizeof(double));
    for (int k = 0; k < 36; ++k) cov_out[k] = Hinv[k] * s2;
    *sigma2_out = s2;
    *num_inliers_out = n_inl;
    *iters_out = iters_done;
    *converged_out = (n_inl >= 3) ? converged : 0;
}

}  // namespace

extern "C" {

void refine_poses_brown_lm_batch_cpp(
    int num_poses,
    const int32_t* pose_offsets,  // (num_poses + 1,)
    const double* X_world,        // (total_obs, 3)
    const double* uv_norm,        // (total_obs, 2)
    const double* R_init,         // (num_poses, 9)
    const double* t_init,         // (num_poses, 3)
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    int max_iters,
    double huber_delta_px,
    int loss_type,                // 0 = Huber, 1 = SoftL1
    double inlier_thresh_px,
    double min_depth,
    double lambda_reg,
    double min_sigma_px,
    int num_threads,
    double* R_out,                // (num_poses, 9)
    double* t_out,                // (num_poses, 3)
    double* res_xy_px_out,        // (total_obs, 2)
    uint8_t* inlier_out,          // (total_obs,)
    double* hessian_out,          // (num_poses, 36)
    double* cov_out,              // (num_poses, 36)
    double* sigma2_out,           // (num_poses,)
    int32_t* num_inliers_out,     // (num_poses,)
    int32_t* iters_out,           // (num_poses,)
    uint8_t* converged_out        // (num_poses,)
) {
    const int n_thr = std::max(1, num_threads);
    #pragma omp parallel for schedule(dynamic, 4) num_threads(n_thr)
    for (int p = 0; p < num_poses; ++p) {
        const int start = pose_offsets[p];
        const int end = pose_offsets[p + 1];
        const int n_obs = end - start;
        solve_single_pose(
            n_obs,
            X_world + 3 * start,
            uv_norm + 2 * start,
            R_init + 9 * p,
            t_init + 3 * p,
            fx, fy, cx, cy, k1, k2, k3, p1, p2, scale,
            max_iters, huber_delta_px, loss_type,
            inlier_thresh_px, min_depth, lambda_reg, min_sigma_px,
            R_out + 9 * p,
            t_out + 3 * p,
            res_xy_px_out + 2 * start,
            inlier_out + start,
            hessian_out + 36 * p,
            cov_out + 36 * p,
            sigma2_out + p,
            num_inliers_out + p,
            iters_out + p,
            converged_out + p
        );
    }
}

void project_brown_points_cpp(
    int n_pts,
    const double* X_world,
    const double* R_w2c,
    const double* t_w2c,
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    double half_w_minus_1,
    double half_h_minus_1,
    int num_threads,
    double* uv_px_out,
    double* depth_out
) {
    const int n_thr = std::max(1, num_threads);
    #pragma omp parallel for schedule(static) num_threads(n_thr)
    for (int i = 0; i < n_pts; ++i) {
        const double* X = X_world + 3 * i;
        const double Xc[3] = {
            R_w2c[0] * X[0] + R_w2c[1] * X[1] + R_w2c[2] * X[2] + t_w2c[0],
            R_w2c[3] * X[0] + R_w2c[4] * X[1] + R_w2c[5] * X[2] + t_w2c[1],
            R_w2c[6] * X[0] + R_w2c[7] * X[1] + R_w2c[8] * X[2] + t_w2c[2]
        };
        depth_out[i] = Xc[2];
        if (Xc[2] <= 1e-9) {
            uv_px_out[2 * i + 0] = -1e9;
            uv_px_out[2 * i + 1] = -1e9;
            continue;
        }
        double u_n, v_n;
        project_brown_only(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u_n, v_n);
        uv_px_out[2 * i + 0] = u_n * scale + half_w_minus_1;
        uv_px_out[2 * i + 1] = v_n * scale + half_h_minus_1;
    }
}

}  // extern "C"
"""

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _so_path(cache_dir: Optional[str] = None) -> str:
    h = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:16]
    d = cache_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"odm_v2_brown_pose_ba_{h}.so")


def prebuild_so(cache_dir: Optional[str] = None) -> Optional[str]:
    """Compile the C++17 OpenMP shared library into `cache_dir` (or `$TMPDIR`) if not cached.

    Matches `fast_triangulate.prebuild_so` so a prebuilt `.so` is loaded first
    without needing `g++` at runtime.
    """
    so_path = _so_path(cache_dir)
    if os.path.exists(so_path):
        return so_path

    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        return None

    target_dir = os.path.dirname(so_path)
    fd_src, src_path = tempfile.mkstemp(prefix="brown_ba_", suffix=".cpp", dir=target_dir)
    tmp_so = f"{so_path}.{os.getpid()}.tmp"
    try:
        with os.fdopen(fd_src, "w", encoding="utf-8") as f:
            f.write(_CPP_SRC)
        cmd = [cxx, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", src_path, "-o", tmp_so]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile brown_pose_ba C++ kernel:\n{res.stderr}")
        os.replace(tmp_so, so_path)
    finally:
        for p in (src_path, tmp_so):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    return so_path


def _get_lib(cache_dir: Optional[str] = None) -> Optional[ctypes.CDLL]:
    """Load (or compile on demand and cache in `$TMPDIR`) the C++ OpenMP library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = prebuild_so(cache_dir=cache_dir)
    if not so_path or not os.path.exists(so_path):
        return None

    try:
        lib = ctypes.CDLL(so_path)
    except OSError:
        return None

    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.refine_poses_brown_lm_batch_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_u8p, c_f64p, c_f64p, c_f64p, c_i32p, c_i32p, c_u8p,
    ]
    lib.refine_poses_brown_lm_batch_cpp.restype = None

    lib.project_brown_points_cpp.argtypes = [
        ctypes.c_int, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_f64p, c_f64p,
    ]
    lib.project_brown_points_cpp.restype = None

    _LIB_CACHE = lib
    return lib


def is_cpp_available() -> bool:
    try:
        return _get_lib() is not None
    except Exception:
        return False


def unpack_brown_camera(
    cam: Mapping[str, Any],
) -> Tuple[float, float, float, float, float, float, float, float, float, int, int, float]:
    """Return `(focal_x, focal_y, c_x, c_y, k1, k2, k3, p1, p2, width, height, scale)`."""
    w = int(cam["width"])
    h = int(cam["height"])
    scale = float(max(w, h))
    return (
        float(cam["focal_x"]),
        float(cam["focal_y"]),
        float(cam["c_x"]),
        float(cam["c_y"]),
        float(cam.get("k1", 0.0)),
        float(cam.get("k2", 0.0)),
        float(cam.get("k3", 0.0)),
        float(cam.get("p1", 0.0)),
        float(cam.get("p2", 0.0)),
        w,
        h,
        scale,
    )


def pixels_to_opensfm_norm(uv_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert pixel coords `(N, 2)` to OpenSfM normalized coords (`(w-1)/2` center)."""
    arr = np.asarray(uv_px, dtype=np.float64).reshape(-1, 2)
    scale = float(max(int(width), int(height)))
    out = np.empty_like(arr)
    out[:, 0] = (arr[:, 0] - (width - 1.0) * 0.5) / scale
    out[:, 1] = (arr[:, 1] - (height - 1.0) * 0.5) / scale
    return out


def opensfm_norm_to_pixels(uv_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert OpenSfM normalized coords `(N, 2)` to pixel coords (`(w-1)/2` center)."""
    arr = np.asarray(uv_norm, dtype=np.float64).reshape(-1, 2)
    scale = float(max(int(width), int(height)))
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] * scale + (width - 1.0) * 0.5
    out[:, 1] = arr[:, 1] * scale + (height - 1.0) * 0.5
    return out


def project_brown_points(
    X_world: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    cam: Mapping[str, Any],
    num_threads: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast OpenMP C++ exact OpenSfM Brown projection -> `(uv_px (N,2), depth (N,))`."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for brown_pose_ba")
    X = np.ascontiguousarray(X_world, dtype=np.float64).reshape(-1, 3)
    R = np.ascontiguousarray(R_w2c, dtype=np.float64).reshape(9)
    t = np.ascontiguousarray(t_w2c, dtype=np.float64).reshape(3)
    n = int(len(X))
    uv_px = np.empty((n, 2), dtype=np.float64)
    depth = np.empty(n, dtype=np.float64)
    if n == 0:
        return uv_px, depth
    fx, fy, cx, cy, k1, k2, k3, p1, p2, w, h, scale = unpack_brown_camera(cam)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.project_brown_points_cpp(
        n,
        X.ctypes.data_as(c_f64p),
        R.ctypes.data_as(c_f64p),
        t.ctypes.data_as(c_f64p),
        fx, fy, cx, cy, k1, k2, k3, p1, p2, scale,
        (w - 1.0) * 0.5, (h - 1.0) * 0.5,
        int(num_threads),
        uv_px.ctypes.data_as(c_f64p),
        depth.ctypes.data_as(c_f64p),
    )
    return uv_px, depth


# ---------------------------------------------------------------------------
# Exact first-order Jacobian: left se(3) [dphi, dt] -> [E, N, Z, roll, pitch, yaw]
# ---------------------------------------------------------------------------
def pose_se3_to_world_euler_jacobian(R_w2c: np.ndarray) -> np.ndarray:
    """Compute exact `6x6` Jacobian `d(E, N, Z, roll, pitch, yaw) / d(dphi, dt)`.

    Under left camera-frame perturbation `R_new = Exp([dphi]_x) R_w2c`,
    `t_new = Exp([dphi]_x) t_w2c + dt`:
      - `C_utm = -R_w2c^T t_w2c + offset` -> `dC/ddphi = 0`, `dC/ddt = -R_c2w`.
      - `R_c2w_new = R_c2w Exp(-[dphi]_x)` -> world-frame infinitesimal rotation
        `dtheta_world = -R_c2w dphi = f * droll + right0 * dpitch + (-up) * dyaw`.
        Inverting `M = [f, right0, -up]` yields `d(roll, pitch, yaw)/ddphi = -M^{-1} R_c2w`.
    Near the nadir/zenith gimbal pole (`horiz < 1e-4`), smoothly clamps `horiz`
    so propagated variances remain strictly finite.
    """
    R_c2w = np.asarray(R_w2c, dtype=np.float64).reshape(3, 3).T
    J = np.zeros((6, 6), dtype=np.float64)

    # Position rows [0..2]: d(E, N, Z) / d(dt) = -R_c2w
    J[0:3, 3:6] = -R_c2w

    # Attitude rows [3..5]: d(roll, pitch, yaw) / d(dphi)
    f = R_c2w[:, 2]
    horiz = math.hypot(float(f[0]), float(f[1]))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if horiz >= 1e-4:
        right0 = np.cross(f, up)
        right0 = right0 / float(np.linalg.norm(right0))
        down0 = np.cross(f, right0)
        down0 = down0 / float(np.linalg.norm(down0))
        # Exact rows of M^{-1} where M = [f, right0, -up]:
        #   row_roll  = (f - f_z * up)^T / horiz^2
        #   row_pitch = right0^T
        #   row_yaw   = down0^T / horiz
        f_horiz = np.array([f[0], f[1], 0.0], dtype=np.float64)
        M_inv = np.vstack([
            f_horiz / (horiz * horiz),
            right0,
            down0 / horiz,
        ])
        J[3:6, 0:3] = -(M_inv @ R_c2w)
    else:
        # Near-nadir / near-zenith fallback: map camera-axis rotations cleanly
        # to finite pitch/yaw/roll perturbations without gimbal-pole blowup.
        # At nadir: dphi_z rotates around vertical (heading), dphi_x/y tilt f.
        sgn = -1.0 if f[2] < 0.0 else 1.0
        J[3, 0:3] = np.array([0.0, 0.0, 0.0])  # roll fixed at pole
        J[4, 0:3] = np.array([1.0, 0.0, 0.0])  # pitch tilt
        J[5, 0:3] = np.array([0.0, 0.0, sgn])  # heading around optical axis

    return J


def propagate_se3_cov_to_gt_variances(
    R_w2c: np.ndarray,
    cov_se3: np.ndarray,
    *,
    min_pos_var: float = 1e-10,
    min_rot_var: float = 1e-12,
) -> Tuple[float, float, float, float, float, float]:
    """Propagate `6x6` se(3) covariance via `J_euler @ cov_se3 @ J_euler.T`.

    Returns `(cov_E, cov_N, cov_Z, cov_roll, cov_pitch, cov_yaw)`.
    """
    J = pose_se3_to_world_euler_jacobian(R_w2c)
    cov_gt = J @ np.asarray(cov_se3, dtype=np.float64).reshape(6, 6) @ J.T
    diag = np.diag(cov_gt)
    return (
        max(float(diag[0]), min_pos_var) if math.isfinite(float(diag[0])) else min_pos_var,
        max(float(diag[1]), min_pos_var) if math.isfinite(float(diag[1])) else min_pos_var,
        max(float(diag[2]), min_pos_var) if math.isfinite(float(diag[2])) else min_pos_var,
        max(float(diag[3]), min_rot_var) if math.isfinite(float(diag[3])) else min_rot_var,
        max(float(diag[4]), min_rot_var) if math.isfinite(float(diag[4])) else min_rot_var,
        max(float(diag[5]), min_rot_var) if math.isfinite(float(diag[5])) else min_rot_var,
    )


def refine_poses_brown_lm_batch(
    pose_offsets: np.ndarray,
    X_world: np.ndarray,
    uv_obs: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    cam: Mapping[str, Any],
    *,
    obs_in_pixels: bool = True,
    max_iters: int = 25,
    huber_delta_px: float = 1.5,
    loss: str = "huber",
    inlier_thresh_px: float = 2.0,
    min_depth: float = 0.5,
    lambda_reg: float = 1e-9,
    min_sigma_px: float = 0.0,
    num_threads: int = 16,
) -> dict[str, np.ndarray]:
    """Batch parallel OpenMP Brown pose-only LM BA for `M` poses."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for brown_pose_ba")

    fx, fy, cx, cy, k1, k2, k3, p1, p2, w, h, scale = unpack_brown_camera(cam)
    offsets = np.ascontiguousarray(pose_offsets, dtype=np.int32).reshape(-1)
    M = int(len(offsets) - 1)
    X = np.ascontiguousarray(X_world, dtype=np.float64).reshape(-1, 3)
    uv_n = (
        pixels_to_opensfm_norm(uv_obs, w, h)
        if obs_in_pixels
        else np.ascontiguousarray(uv_obs, dtype=np.float64).reshape(-1, 2)
    )
    uv_n = np.ascontiguousarray(uv_n, dtype=np.float64)
    Ri = np.ascontiguousarray(R_init, dtype=np.float64).reshape(M, 3, 3)
    ti = np.ascontiguousarray(t_init, dtype=np.float64).reshape(M, 3)
    total_obs = int(len(X))

    R_out = np.empty((M, 3, 3), dtype=np.float64)
    t_out = np.empty((M, 3), dtype=np.float64)
    res_xy_px = np.empty((total_obs, 2), dtype=np.float64)
    inlier_mask = np.zeros(total_obs, dtype=np.uint8)
    hessian_se3 = np.empty((M, 6, 6), dtype=np.float64)
    cov_se3 = np.empty((M, 6, 6), dtype=np.float64)
    sigma2_px = np.empty(M, dtype=np.float64)
    num_inliers = np.empty(M, dtype=np.int32)
    iters = np.empty(M, dtype=np.int32)
    converged = np.empty(M, dtype=np.uint8)

    if M == 0:
        return {
            "R_w2c": R_out,
            "t_w2c": t_out,
            "residuals_xy_px": res_xy_px,
            "residuals_px": np.empty(0, dtype=np.float64),
            "inlier_mask": inlier_mask.astype(bool),
            "hessian_se3": hessian_se3,
            "cov_se3": cov_se3,
            "sigma2_px": sigma2_px,
            "num_inliers": num_inliers,
            "iterations": iters,
            "converged": converged.astype(bool),
        }

    loss_type = 1 if loss.lower() in ("softl1", "soft_l1", "soft_l_one") else 0
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.refine_poses_brown_lm_batch_cpp(
        M,
        offsets.ctypes.data_as(c_i32p),
        X.ctypes.data_as(c_f64p),
        uv_n.ctypes.data_as(c_f64p),
        Ri.ctypes.data_as(c_f64p),
        ti.ctypes.data_as(c_f64p),
        fx, fy, cx, cy, k1, k2, k3, p1, p2, scale,
        int(max_iters), float(huber_delta_px), int(loss_type),
        float(inlier_thresh_px), float(min_depth), float(lambda_reg), float(min_sigma_px),
        int(num_threads),
        R_out.ctypes.data_as(c_f64p),
        t_out.ctypes.data_as(c_f64p),
        res_xy_px.ctypes.data_as(c_f64p),
        inlier_mask.ctypes.data_as(c_u8p),
        hessian_se3.ctypes.data_as(c_f64p),
        cov_se3.ctypes.data_as(c_f64p),
        sigma2_px.ctypes.data_as(c_f64p),
        num_inliers.ctypes.data_as(c_i32p),
        iters.ctypes.data_as(c_i32p),
        converged.ctypes.data_as(c_u8p),
    )

    res_px = np.hypot(res_xy_px[:, 0], res_xy_px[:, 1])
    return {
        "R_w2c": R_out,
        "t_w2c": t_out,
        "residuals_xy_px": res_xy_px,
        "residuals_px": res_px,
        "inlier_mask": inlier_mask.astype(bool),
        "hessian_se3": hessian_se3,
        "cov_se3": cov_se3,
        "sigma2_px": sigma2_px,
        "num_inliers": num_inliers,
        "iterations": iters,
        "converged": converged.astype(bool),
    }


def refine_pose_brown_lm(
    X_world: np.ndarray,
    uv_obs: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    cam: Mapping[str, Any],
    *,
    obs_in_pixels: bool = True,
    max_iters: int = 25,
    huber_delta_px: float = 1.5,
    loss: str = "huber",
    inlier_thresh_px: float = 2.0,
    min_depth: float = 0.5,
    lambda_reg: float = 1e-9,
    min_sigma_px: float = 0.0,
) -> dict[str, Any]:
    """Single-pose non-linear Brown-camera LM BA with exact posterior covariance."""
    X = np.ascontiguousarray(X_world, dtype=np.float64).reshape(-1, 3)
    offsets = np.array([0, len(X)], dtype=np.int32)
    res = refine_poses_brown_lm_batch(
        offsets,
        X,
        uv_obs,
        np.asarray(R_init, dtype=np.float64).reshape(1, 3, 3),
        np.asarray(t_init, dtype=np.float64).reshape(1, 3),
        cam,
        obs_in_pixels=obs_in_pixels,
        max_iters=max_iters,
        huber_delta_px=huber_delta_px,
        loss=loss,
        inlier_thresh_px=inlier_thresh_px,
        min_depth=min_depth,
        lambda_reg=lambda_reg,
        min_sigma_px=min_sigma_px,
        num_threads=1,
    )
    R_w2c = res["R_w2c"][0]
    t_w2c = res["t_w2c"][0]
    inliers = res["inlier_mask"]
    res_px = res["residuals_px"]
    inl_res = res_px[inliers] if np.any(inliers) else res_px
    reproj_med = float(np.median(inl_res)) if len(inl_res) > 0 else float("nan")
    reproj_p90 = float(np.percentile(inl_res, 90)) if len(inl_res) > 0 else float("nan")
    reproj_rms = float(np.sqrt(np.mean(inl_res**2))) if len(inl_res) > 0 else float("nan")
    cov_se3 = res["cov_se3"][0]
    cov_gt = propagate_se3_cov_to_gt_variances(R_w2c, cov_se3)
    return {
        "R_w2c": R_w2c,
        "t_w2c": t_w2c,
        "residuals_xy_px": res["residuals_xy_px"],
        "residuals_px": res_px,
        "inlier_mask": inliers,
        "num_inliers": int(res["num_inliers"][0]),
        "reproj_med_px": reproj_med,
        "reproj_p90_px": reproj_p90,
        "reproj_rms_px": reproj_rms,
        "hessian_se3": res["hessian_se3"][0],
        "cov_se3": cov_se3,
        "cov_gt_variances": cov_gt,
        "sigma2_px": float(res["sigma2_px"][0]),
        "iterations": int(res["iterations"][0]),
        "converged": bool(res["converged"][0]),
    }
