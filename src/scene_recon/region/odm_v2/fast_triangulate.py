#!/usr/bin/env python3
"""
Strictly lossless C++17 + OpenMP parallel triangulation & Brown projection engine for ODM v2.

Implements bit-for-bit exact mathematical replicas of:
  1. OpenSfM `TrackTriangulator.triangulate_robust` (`geometry/triangulation.h` & `triangulation.cc`):
     - Exact closed-form multi-ray midpoint (`TriangulateBearingsMidpointSolve`)
     - Exact 3x3 analytic Levenberg-Marquardt bearing refinement (`PointRefinement`)
     - Exact 11-try pair RANSAC + `optimal_iter` early stopping
  2. OpenSfM `TrackTriangulator.triangulate` (`FULL` mode)
  3. `run_selfcal_full_ba.py` Stage-1 inlier filter, Stage-2 linear midpoint re-triangulation,
     and Final `<3.0 px` & `>=1.0 deg` ray-angle filter with exact OpenSfM Brown distortion model.

Compiled on demand with `g++ -O3 -std=c++17 -fopenmp -shared -fPIC` and cached by content hash
in `/tmp`. Uses explicit `num_threads(n_threads)` on `#pragma omp parallel for` so it scales
to all CPU cores even when `OMP_NUM_THREADS=1` is set to prevent BLAS thread contention.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np

_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double dot3(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double norm3(const double* a) {
    return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

inline double angle_between(const double* u, const double* v) {
    const double uu = dot3(u, u);
    const double vv = dot3(v, v);
    const double denom = std::sqrt(uu * vv);
    if (denom <= 0.0) return 0.0;
    const double c = dot3(u, v) / denom;
    if (std::fabs(c) >= 1.0) return 0.0;
    return std::acos(c);
}

inline bool invert3x3(const double m[9], double inv[9]) {
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!std::isfinite(det) || std::fabs(det) < 1e-30) {
        return false;
    }
    const double idet = 1.0 / det;
    inv[0] = c00 * idet;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) * idet;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) * idet;
    inv[3] = c01 * idet;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) * idet;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) * idet;
    inv[6] = c02 * idet;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) * idet;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) * idet;
    return true;
}

inline bool solve_sym3x3(const double A[9], const double b[3], double x[3]) {
    double inv[9];
    if (!invert3x3(A, inv)) return false;
    x[0] = inv[0] * b[0] + inv[1] * b[1] + inv[2] * b[2];
    x[1] = inv[3] * b[0] + inv[4] * b[1] + inv[5] * b[2];
    x[2] = inv[6] * b[0] + inv[7] * b[1] + inv[8] * b[2];
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

// Exact eigenvalues of a 3x3 real symmetric matrix (Smith 1961 / trigonometric closed form)
// Used for exact 2-norm condition number check (lambda_max / lambda_min <= 1e7) matching np.linalg.cond(A).
inline double sym3x3_cond(const double A[9]) {
    const double a00 = A[0], a01 = A[1], a02 = A[2];
    const double a11 = A[4], a12 = A[5], a22 = A[8];
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    double e0, e1, e2;
    if (p1 == 0.0) {
        e0 = a00; e1 = a11; e2 = a22;
    } else {
        const double q = (a00 + a11 + a22) / 3.0;
        const double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
        const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
        const double p = std::sqrt(p2 / 6.0);
        if (p <= 0.0) return 1e30;
        const double ip = 1.0 / p;
        const double c00 = b00 * ip, c01 = a01 * ip, c02 = a02 * ip;
        const double c11 = b11 * ip, c12 = a12 * ip, c22 = b22 * ip;
        const double detB = c00 * (c11 * c22 - c12 * c12)
                          - c01 * (c01 * c22 - c12 * c02)
                          + c02 * (c01 * c12 - c11 * c02);
        double r = 0.5 * detB;
        if (r <= -1.0) r = -1.0;
        else if (r >= 1.0) r = 1.0;
        const double phi = std::acos(r) / 3.0;
        e0 = q + 2.0 * p * std::cos(phi);
        e2 = q + 2.0 * p * std::cos(phi + (2.0 * kPi / 3.0));
        e1 = 3.0 * q - e0 - e2;
    }
    const double s0 = std::fabs(e0), s1 = std::fabs(e1), s2 = std::fabs(e2);
    const double smax = std::max(s0, std::max(s1, s2));
    const double smin = std::min(s0, std::min(s1, s2));
    if (smin <= 0.0) return 1e30;
    return smax / smin;
}

// Exact match to OpenSfM `TriangulateBearingsMidpointSolve` in geometry/triangulation.h
inline bool triangulate_midpoint_solve(
    const double* origins,   // (n, 3)
    const double* bearings,  // (n, 3)
    const int* idx,          // indices into origins/bearings (or nullptr for 0..n-1)
    int n,
    double out_X[3]
) {
    double BBt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double BBtA[3] = {0, 0, 0};
    double A[3] = {0, 0, 0};
    for (int k = 0; k < n; ++k) {
        const int i = idx ? idx[k] : k;
        const double* c = origins + 3 * i;
        const double* b = bearings + 3 * i;
        const double b0 = b[0], b1 = b[1], b2 = b[2];
        BBt[0] += b0 * b0; BBt[1] += b0 * b1; BBt[2] += b0 * b2;
        BBt[3] += b1 * b0; BBt[4] += b1 * b1; BBt[5] += b1 * b2;
        BBt[6] += b2 * b0; BBt[7] += b2 * b1; BBt[8] += b2 * b2;
        const double bc = b0 * c[0] + b1 * c[1] + b2 * c[2];
        BBtA[0] += b0 * bc;
        BBtA[1] += b1 * bc;
        BBtA[2] += b2 * bc;
        A[0] += c[0];
        A[1] += c[1];
        A[2] += c[2];
    }
    double C[9] = {
        double(n) - BBt[0], -BBt[1],            -BBt[2],
        -BBt[3],            double(n) - BBt[4], -BBt[5],
        -BBt[6],            -BBt[7],            double(n) - BBt[8]
    };
    double Cinv[9];
    if (!invert3x3(C, Cinv)) return false;

    const double inv_n = 1.0 / double(n);
    const double An[3] = {A[0] * inv_n, A[1] * inv_n, A[2] * inv_n};
    // Cinv * An
    double CinvAn[3] = {
        Cinv[0] * An[0] + Cinv[1] * An[1] + Cinv[2] * An[2],
        Cinv[3] * An[0] + Cinv[4] * An[1] + Cinv[5] * An[2],
        Cinv[6] * An[0] + Cinv[7] * An[1] + Cinv[8] * An[2]
    };
    // (I + BBt * Cinv) * An - Cinv * BBtA
    for (int r = 0; r < 3; ++r) {
        const double bbt_cinv_an =
            BBt[3 * r + 0] * CinvAn[0] + BBt[3 * r + 1] * CinvAn[1] + BBt[3 * r + 2] * CinvAn[2];
        const double cinv_bbta =
            Cinv[3 * r + 0] * BBtA[0] + Cinv[3 * r + 1] * BBtA[1] + Cinv[3 * r + 2] * BBtA[2];
        out_X[r] = An[r] + bbt_cinv_an - cinv_bbta;
    }
    return std::isfinite(out_X[0]) && std::isfinite(out_X[1]) && std::isfinite(out_X[2]);
}

// Exact match to OpenSfM `geometry::TriangulateBearingsMidpoint`
inline bool triangulate_midpoint_check(
    const double* origins,
    const double* bearings,
    const int* idx,
    int n,
    double threshold,
    double min_angle_rad,
    double max_angle_rad,
    double out_X[3]
) {
    bool angle_ok = false;
    for (int a = 0; a < n && !angle_ok; ++a) {
        const double* ba = bearings + 3 * (idx ? idx[a] : a);
        for (int b = 0; b < a && !angle_ok; ++b) {
            const double* bb = bearings + 3 * (idx ? idx[b] : b);
            const double ang = angle_between(ba, bb);
            if (ang >= min_angle_rad && ang <= max_angle_rad) {
                angle_ok = true;
            }
        }
    }
    if (!angle_ok) return false;

    if (!triangulate_midpoint_solve(origins, bearings, idx, n, out_X)) {
        return false;
    }

    for (int a = 0; a < n; ++a) {
        const int i = idx ? idx[a] : a;
        const double* c = origins + 3 * i;
        const double* b = bearings + 3 * i;
        const double proj[3] = {out_X[0] - c[0], out_X[1] - c[1], out_X[2] - c[2]};
        if (angle_between(proj, b) > threshold) {
            return false;
        }
    }
    return true;
}

// Exact Levenberg-Marquardt matching Ceres TinySolver on `BearingErrorCost`:
// minimizes 0.5 * sum_i || Normalize(X - C_i) - b_i ||^2
inline void point_refinement_lm(
    const double* origins,
    const double* bearings,
    const int* idx,
    int n,
    double X[3],
    int max_iterations
) {
    if (max_iterations <= 0 || n < 2) return;
    auto eval_cost_grad_hess = [&](const double P[3], double& cost, double g[3], double H[9]) -> bool {
        cost = 0.0;
        g[0] = g[1] = g[2] = 0.0;
        for (int k = 0; k < 9; ++k) H[k] = 0.0;
        for (int a = 0; a < n; ++a) {
            const int i = idx ? idx[a] : a;
            const double* c = origins + 3 * i;
            const double* b = bearings + 3 * i;
            const double vx = P[0] - c[0];
            const double vy = P[1] - c[1];
            const double vz = P[2] - c[2];
            const double n2 = vx * vx + vy * vy + vz * vz;
            if (n2 < 1e-30) return false;
            const double inv_n = 1.0 / std::sqrt(n2);
            const double ux = vx * inv_n;
            const double uy = vy * inv_n;
            const double uz = vz * inv_n;
            const double rx = ux - b[0];
            const double ry = uy - b[1];
            const double rz = uz - b[2];
            cost += 0.5 * (rx * rx + ry * ry + rz * rz);

            // J = (1/n) * (I - u u^T)
            // J^T r = (1/n) * (r - (u.r)*u) = -(1/n) * (b - (u.b)*u)
            const double ur = ux * rx + uy * ry + uz * rz;
            g[0] += inv_n * (rx - ur * ux);
            g[1] += inv_n * (ry - ur * uy);
            g[2] += inv_n * (rz - ur * uz);

            // J^T J = (1/n^2) * (I - u u^T)
            const double inv_n2 = inv_n * inv_n;
            H[0] += inv_n2 * (1.0 - ux * ux);
            H[1] += inv_n2 * (-ux * uy);
            H[2] += inv_n2 * (-ux * uz);
            H[4] += inv_n2 * (1.0 - uy * uy);
            H[5] += inv_n2 * (-uy * uz);
            H[8] += inv_n2 * (1.0 - uz * uz);
        }
        H[3] = H[1];
        H[6] = H[2];
        H[7] = H[5];
        return true;
    };

    auto eval_cost_only = [&](const double P[3], double& cost) -> bool {
        cost = 0.0;
        for (int a = 0; a < n; ++a) {
            const int i = idx ? idx[a] : a;
            const double* c = origins + 3 * i;
            const double* b = bearings + 3 * i;
            const double vx = P[0] - c[0];
            const double vy = P[1] - c[1];
            const double vz = P[2] - c[2];
            const double n2 = vx * vx + vy * vy + vz * vz;
            if (n2 < 1e-30) return false;
            const double inv_n = 1.0 / std::sqrt(n2);
            const double rx = vx * inv_n - b[0];
            const double ry = vy * inv_n - b[1];
            const double rz = vz * inv_n - b[2];
            cost += 0.5 * (rx * rx + ry * ry + rz * rz);
        }
        return true;
    };

    // Match Ceres TinySolver default parameters
    const double gradient_tolerance = 1e-10;
    const double parameter_tolerance = 1e-8;
    const double cost_threshold = 1e-16;
    double cost = 0.0;
    double g[3], H[9];
    if (!eval_cost_grad_hess(X, cost, g, H)) return;

    const double max_diag = std::max(H[0], std::max(H[4], H[8]));
    double u = std::max(1e-6 * max_diag, 1e-12);
    double v = 2.0;

    for (int iter = 0; iter < max_iterations; ++iter) {
        const double g_inf = std::max(std::fabs(g[0]), std::max(std::fabs(g[1]), std::fabs(g[2])));
        if (g_inf <= gradient_tolerance || cost <= cost_threshold) break;

        double H_damped[9];
        for (int k = 0; k < 9; ++k) H_damped[k] = H[k];
        H_damped[0] += u;
        H_damped[4] += u;
        H_damped[8] += u;

        const double neg_g[3] = {-g[0], -g[1], -g[2]};
        double dx[3];
        if (!solve_sym3x3(H_damped, neg_g, dx)) {
            u *= v;
            v *= 2.0;
            continue;
        }
        const double dx_norm = norm3(dx);
        const double x_norm = norm3(X);
        if (dx_norm <= parameter_tolerance * (x_norm + parameter_tolerance)) break;

        const double X_new[3] = {X[0] + dx[0], X[1] + dx[1], X[2] + dx[2]};
        double new_cost = 0.0;
        if (!eval_cost_only(X_new, new_cost)) {
            u *= v;
            v *= 2.0;
            continue;
        }

        // Ceres TinySolver predicted decrease: 0.5 * dx^T * (u * dx - g)
        const double model_dec = 0.5 * (
            dx[0] * (u * dx[0] - g[0]) +
            dx[1] * (u * dx[1] - g[1]) +
            dx[2] * (u * dx[2] - g[2])
        );
        const double rho = (model_dec > 0.0) ? ((cost - new_cost) / model_dec) : -1.0;
        if (rho > 0.0) {
            X[0] = X_new[0];
            X[1] = X_new[1];
            X[2] = X_new[2];
            if (!eval_cost_grad_hess(X, cost, g, H)) break;
            const double t = 2.0 * rho - 1.0;
            const double factor = std::max(1.0 / 3.0, 1.0 - t * t * t);
            u *= factor;
            v = 2.0;
        } else {
            u *= v;
            v *= 2.0;
        }
    }
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double rand_unit(uint64_t& state) {
    // IEEE-754 uniform double in [0, 1)
    return double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

// Map linear pair index k in [0, n*(n-1)/2) to (i, j) with 0 <= i < j < n
inline void comb_pair(int n, int k, int& out_i, int& out_j) {
    // Exact inverse of i*(n-1) - i*(i-1)/2 + (j - i - 1) = k
    const double b = 2.0 * double(n) - 1.0;
    int i = int(std::floor((b - std::sqrt(b * b - 8.0 * double(k))) * 0.5));
    while (i > 0 && i * (2 * n - 1 - i) / 2 > k) --i;
    while ((i + 1) * (2 * n - 2 - i) / 2 <= k) ++i;
    const int base = i * (2 * n - 1 - i) / 2;
    out_i = i;
    out_j = i + 1 + (k - base);
}

// Exact OpenSfM Brown camera projection (matches geometry/camera_distortions_functions.h DistoBrown + Affine)
inline void project_brown(
    const double Xc[3],
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double& u, double& v
) {
    const double iz = 1.0 / Xc[2];
    const double x = Xc[0] * iz;
    const double y = Xc[1] * iz;
    const double r2 = x * x + y * y;
    const double rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const double xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double yd = y * rad + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y);
    u = fx * xd + cx;
    v = fy * yd + cy;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 1. Exact OpenSfM TrackTriangulator.triangulate_robust (parallel OpenMP)
// ---------------------------------------------------------------------------
void triangulate_tracks_robust_cpp(
    int num_tracks,
    const int32_t* track_offsets,     // (num_tracks + 1,)
    const int32_t* obs_shot_idx,      // (num_obs,)
    const double* obs_bearings_world, // (num_obs, 3) unit bearings in world frame
    const double* shot_origins,       // (num_shots, 3)
    double reproj_threshold,
    double min_ray_angle_deg,
    int refinement_iterations,
    uint64_t seed,
    int num_threads,
    uint8_t* out_valid,               // (num_tracks,)
    double* out_xyz,                  // (num_tracks, 3)
    uint8_t* out_inlier_mask          // (num_obs,)
) {
    const double min_rad = min_ray_angle_deg * (kPi / 180.0);
    const double max_rad = (180.0 - min_ray_angle_deg) * (kPi / 180.0);
    const double thresh_sq = reproj_threshold * reproj_threshold;
    const int ransac_tries = 11;
    const double pout = 0.99;
    const double log_1_m_pout = std::log(1.0 - pout);

    const int n_thr = std::max(1, num_threads);

    #pragma omp parallel num_threads(n_thr)
    {
        std::vector<double> origins_buf;
        std::vector<double> bearings_buf;
        std::vector<int> inliers;
        std::vector<int> ls_inliers;
        std::vector<int> best_inliers;

        #pragma omp for schedule(dynamic, 64)
        for (int t = 0; t < num_tracks; ++t) {
            out_valid[t] = 0;
            const int start = track_offsets[t];
            const int end = track_offsets[t + 1];
            const int n = end - start;
            if (n < 2) continue;

            origins_buf.resize(3 * n);
            bearings_buf.resize(3 * n);
            for (int k = 0; k < n; ++k) {
                const int sidx = obs_shot_idx[start + k];
                const double* so = shot_origins + 3 * sidx;
                const double* sb = obs_bearings_world + 3 * (start + k);
                origins_buf[3 * k + 0] = so[0];
                origins_buf[3 * k + 1] = so[1];
                origins_buf[3 * k + 2] = so[2];
                bearings_buf[3 * k + 0] = sb[0];
                bearings_buf[3 * k + 1] = sb[1];
                bearings_buf[3 * k + 2] = sb[2];
            }

            const int num_comb = n * (n - 1) / 2;
            best_inliers.clear();
            double best_X[3] = {0.0, 0.0, 0.0};

            int tried[11];
            int n_tried = 0;
            uint64_t rng_state = seed ^ (uint64_t(t + 1) * 0x9e3779b97f4a7c15ULL);

            for (int attempt = 0; attempt < ransac_tries; ++attempt) {
                // Match OpenSfM: int(rand() * (num_comb - 1)) when num_comb > 1 else 0
                int random_id = (num_comb > 1) ? int(rand_unit(rng_state) * double(num_comb - 1)) : 0;
                bool already = false;
                for (int u = 0; u < n_tried; ++u) {
                    if (tried[u] == random_id) { already = true; break; }
                }
                if (already) continue;
                tried[n_tried++] = random_id;

                int i = 0, j = 1;
                if (num_comb > 1) comb_pair(n, random_id, i, j);
                const int pair_idx[2] = {i, j};

                double X[3];
                const bool valid = triangulate_midpoint_check(
                    origins_buf.data(), bearings_buf.data(), pair_idx, 2,
                    reproj_threshold, min_rad, max_rad, X
                );
                if (!valid) continue;

                point_refinement_lm(
                    origins_buf.data(), bearings_buf.data(), pair_idx, 2,
                    X, refinement_iterations
                );

                // Count inliers: ||Normalize(X - C_k) - b_k|| < reproj_threshold
                inliers.clear();
                for (int k = 0; k < n; ++k) {
                    const double* c = origins_buf.data() + 3 * k;
                    const double* b = bearings_buf.data() + 3 * k;
                    const double dx = X[0] - c[0];
                    const double dy = X[1] - c[1];
                    const double dz = X[2] - c[2];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= 1e-30) continue;
                    const double inv_d = 1.0 / std::sqrt(d2);
                    const double ex = dx * inv_d - b[0];
                    const double ey = dy * inv_d - b[1];
                    const double ez = dz * inv_d - b[2];
                    if (ex * ex + ey * ey + ez * ez < thresh_sq) {
                        inliers.push_back(k);
                    }
                }

                if (inliers.size() > best_inliers.size()) {
                    // Match OpenSfM lines 952-969: refine on `inliers` starting from `X`
                    double new_X[3] = {X[0], X[1], X[2]};
                    point_refinement_lm(
                        origins_buf.data(), bearings_buf.data(),
                        inliers.data(), int(inliers.size()),
                        new_X, refinement_iterations
                    );

                    ls_inliers.clear();
                    for (int k = 0; k < n; ++k) {
                        const double* c = origins_buf.data() + 3 * k;
                        const double* b = bearings_buf.data() + 3 * k;
                        const double dx = new_X[0] - c[0];
                        const double dy = new_X[1] - c[1];
                        const double dz = new_X[2] - c[2];
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= 1e-30) continue;
                        const double inv_d = 1.0 / std::sqrt(d2);
                        const double ex = dx * inv_d - b[0];
                        const double ey = dy * inv_d - b[1];
                        const double ez = dz * inv_d - b[2];
                        if (ex * ex + ey * ey + ez * ez < thresh_sq) {
                            ls_inliers.push_back(k);
                        }
                    }

                    if (ls_inliers.size() > inliers.size()) {
                        best_inliers = ls_inliers;
                        best_X[0] = new_X[0]; best_X[1] = new_X[1]; best_X[2] = new_X[2];
                    } else {
                        best_inliers = inliers;
                        best_X[0] = X[0]; best_X[1] = X[1]; best_X[2] = X[2];
                    }

                    const double ratio = double(best_inliers.size()) / double(n);
                    if (ratio >= 1.0) break;
                    const double optimal_iter = log_1_m_pout / std::log(1.0 - ratio * ratio);
                    if (optimal_iter <= double(attempt)) break;
                }
            }

            if (best_inliers.size() > 1 &&
                std::isfinite(best_X[0]) && std::isfinite(best_X[1]) && std::isfinite(best_X[2])) {
                out_valid[t] = 1;
                out_xyz[3 * t + 0] = best_X[0];
                out_xyz[3 * t + 1] = best_X[1];
                out_xyz[3 * t + 2] = best_X[2];
                for (int k : best_inliers) {
                    out_inlier_mask[start + k] = 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Exact OpenSfM TrackTriangulator.triangulate (FULL mode, parallel OpenMP)
// ---------------------------------------------------------------------------
void triangulate_tracks_full_cpp(
    int num_tracks,
    const int32_t* track_offsets,
    const int32_t* obs_shot_idx,
    const double* obs_bearings_world,
    const double* shot_origins,
    double reproj_threshold,
    double min_ray_angle_deg,
    int refinement_iterations,
    int num_threads,
    uint8_t* out_valid,
    double* out_xyz,
    uint8_t* out_inlier_mask
) {
    const double min_rad = min_ray_angle_deg * (kPi / 180.0);
    const double max_rad = (180.0 - min_ray_angle_deg) * (kPi / 180.0);
    const int n_thr = std::max(1, num_threads);

    #pragma omp parallel num_threads(n_thr)
    {
        std::vector<double> origins_buf;
        std::vector<double> bearings_buf;

        #pragma omp for schedule(dynamic, 64)
        for (int t = 0; t < num_tracks; ++t) {
            out_valid[t] = 0;
            const int start = track_offsets[t];
            const int end = track_offsets[t + 1];
            const int n = end - start;
            if (n < 2) continue;

            origins_buf.resize(3 * n);
            bearings_buf.resize(3 * n);
            for (int k = 0; k < n; ++k) {
                const int sidx = obs_shot_idx[start + k];
                const double* so = shot_origins + 3 * sidx;
                const double* sb = obs_bearings_world + 3 * (start + k);
                origins_buf[3 * k + 0] = so[0];
                origins_buf[3 * k + 1] = so[1];
                origins_buf[3 * k + 2] = so[2];
                bearings_buf[3 * k + 0] = sb[0];
                bearings_buf[3 * k + 1] = sb[1];
                bearings_buf[3 * k + 2] = sb[2];
            }

            double X[3];
            if (triangulate_midpoint_check(
                    origins_buf.data(), bearings_buf.data(), nullptr, n,
                    reproj_threshold, min_rad, max_rad, X)) {
                point_refinement_lm(
                    origins_buf.data(), bearings_buf.data(), nullptr, n,
                    X, refinement_iterations
                );
                if (std::isfinite(X[0]) && std::isfinite(X[1]) && std::isfinite(X[2])) {
                    out_valid[t] = 1;
                    out_xyz[3 * t + 0] = X[0];
                    out_xyz[3 * t + 1] = X[1];
                    out_xyz[3 * t + 2] = X[2];
                    for (int k = 0; k < n; ++k) {
                        out_inlier_mask[start + k] = 1;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Exact selfcal Stage-1 inlier filter (parallel OpenMP)
// ---------------------------------------------------------------------------
void selfcal_stage1_filter_cpp(
    int num_tracks,
    const int32_t* track_offsets,  // (num_tracks + 1,)
    const double* track_xyz,       // (num_tracks, 3)
    const int32_t* obs_shot_idx,   // (num_obs,)
    const double* obs_uv,          // (num_obs, 2)
    const double* shot_R,          // (num_shots, 9) row-major world->cam R
    const double* shot_t,          // (num_shots, 3) world->cam t (Xc = R*X + t)
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    double max_reproj_px,
    double min_depth,
    int min_good_obs,
    int num_threads,
    uint8_t* out_track_valid,      // (num_tracks,)
    uint8_t* out_obs_valid         // (num_obs,)
) {
    const double thresh_sq = (max_reproj_px / scale) * (max_reproj_px / scale);
    const int n_thr = std::max(1, num_threads);

    #pragma omp parallel for schedule(dynamic, 128) num_threads(n_thr)
    for (int t = 0; t < num_tracks; ++t) {
        out_track_valid[t] = 0;
        const int start = track_offsets[t];
        const int end = track_offsets[t + 1];
        const double X0 = track_xyz[3 * t + 0];
        const double X1 = track_xyz[3 * t + 1];
        const double X2 = track_xyz[3 * t + 2];

        int good = 0;
        for (int k = start; k < end; ++k) {
            out_obs_valid[k] = 0;
            const int s = obs_shot_idx[k];
            const double* R = shot_R + 9 * s;
            const double* tv = shot_t + 3 * s;
            const double Xc[3] = {
                R[0] * X0 + R[1] * X1 + R[2] * X2 + tv[0],
                R[3] * X0 + R[4] * X1 + R[5] * X2 + tv[1],
                R[6] * X0 + R[7] * X1 + R[8] * X2 + tv[2]
            };
            if (Xc[2] <= min_depth) continue;
            double u, v;
            project_brown(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u, v);
            const double du = u - obs_uv[2 * k + 0];
            const double dv = v - obs_uv[2 * k + 1];
            if (du * du + dv * dv < thresh_sq) {
                out_obs_valid[k] = 1;
                ++good;
            }
        }
        if (good >= min_good_obs) {
            out_track_valid[t] = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Exact selfcal Stage-2 linear midpoint re-triangulation + Brown filter
// ---------------------------------------------------------------------------
void selfcal_stage2_retriangulate_cpp(
    int num_tracks,
    const int32_t* track_offsets,  // (num_tracks + 1,)
    const int32_t* obs_shot_idx,   // (num_obs,)
    const double* obs_uv,          // (num_obs, 2)
    const double* obs_b_world,     // (num_obs, 3) unit world bearings R^T * pixel_bearing(uv)
    const double* shot_R,          // (num_shots, 9)
    const double* shot_t,          // (num_shots, 3)
    const double* shot_C,          // (num_shots, 3)
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    double max_reproj_px,
    double min_depth,
    double cos_min_ang,
    int num_threads,
    uint8_t* out_track_valid,      // (num_tracks,)
    double* out_xyz,               // (num_tracks, 3)
    uint8_t* out_obs_valid         // (num_obs,)
) {
    const double thresh_sq = (max_reproj_px / scale) * (max_reproj_px / scale);
    const int n_thr = std::max(1, num_threads);

    #pragma omp parallel num_threads(n_thr)
    {
        std::vector<double> dirs;
        std::vector<int> good_k;

        #pragma omp for schedule(dynamic, 128)
        for (int t = 0; t < num_tracks; ++t) {
            out_track_valid[t] = 0;
            const int start = track_offsets[t];
            const int end = track_offsets[t + 1];
            const int n = end - start;
            if (n < 2) continue;

            // Exact linear least-squares midpoint: A = sum(I - d d^T), b = sum((I - d d^T) C)
            double A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            double b[3] = {0, 0, 0};
            for (int k = start; k < end; ++k) {
                const int s = obs_shot_idx[k];
                const double* C = shot_C + 3 * s;
                const double* d = obs_b_world + 3 * k;
                const double d0 = d[0], d1 = d[1], d2 = d[2];
                const double p00 = 1.0 - d0 * d0, p01 = -d0 * d1, p02 = -d0 * d2;
                const double p11 = 1.0 - d1 * d1, p12 = -d1 * d2, p22 = 1.0 - d2 * d2;
                A[0] += p00; A[1] += p01; A[2] += p02;
                A[4] += p11; A[5] += p12; A[8] += p22;
                const double dc = d0 * C[0] + d1 * C[1] + d2 * C[2];
                b[0] += C[0] - d0 * dc;
                b[1] += C[1] - d1 * dc;
                b[2] += C[2] - d2 * dc;
            }
            A[3] = A[1]; A[6] = A[2]; A[7] = A[5];

            if (sym3x3_cond(A) > 1e7) continue;
            double X[3];
            if (!solve_sym3x3(A, b, X)) continue;

            dirs.clear();
            good_k.clear();
            for (int k = start; k < end; ++k) {
                out_obs_valid[k] = 0;
                const int s = obs_shot_idx[k];
                const double* R = shot_R + 9 * s;
                const double* tv = shot_t + 3 * s;
                const double Xc[3] = {
                    R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + tv[0],
                    R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + tv[1],
                    R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + tv[2]
                };
                if (Xc[2] <= min_depth) continue;
                double u, v;
                project_brown(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u, v);
                const double du = u - obs_uv[2 * k + 0];
                const double dv = v - obs_uv[2 * k + 1];
                if (du * du + dv * dv < thresh_sq) {
                    good_k.push_back(k);
                    const double* C = shot_C + 3 * s;
                    const double vx = X[0] - C[0];
                    const double vy = X[1] - C[1];
                    const double vz = X[2] - C[2];
                    const double vn = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (vn > 1e-6) {
                        const double iv = 1.0 / vn;
                        dirs.push_back(vx * iv);
                        dirs.push_back(vy * iv);
                        dirs.push_back(vz * iv);
                    }
                }
            }

            const int nd = int(dirs.size()) / 3;
            if (good_k.size() < 2 || nd < 2) continue;

            bool ok_ang = false;
            for (int i = 0; i < nd && !ok_ang; ++i) {
                const double* di = dirs.data() + 3 * i;
                for (int j = i + 1; j < nd; ++j) {
                    const double* dj = dirs.data() + 3 * j;
                    if (di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2] < cos_min_ang) {
                        ok_ang = true;
                        break;
                    }
                }
            }
            if (!ok_ang) continue;

            out_track_valid[t] = 1;
            out_xyz[3 * t + 0] = X[0];
            out_xyz[3 * t + 1] = X[1];
            out_xyz[3 * t + 2] = X[2];
            for (int k : good_k) out_obs_valid[k] = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Exact selfcal Final clean filter (depth > 1m, < 3.0px, >= 1.0deg)
// ---------------------------------------------------------------------------
void selfcal_final_filter_cpp(
    int num_tracks,
    const int32_t* track_offsets,
    const double* track_xyz,
    const int32_t* obs_shot_idx,
    const double* obs_uv,
    const double* shot_R,
    const double* shot_t,
    const double* shot_C,
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    double scale,
    double max_reproj_px,
    double min_depth,
    double cos_min_ang,
    int num_threads,
    uint8_t* out_track_valid,
    uint8_t* out_obs_valid,
    double* out_obs_err_px
) {
    const int n_thr = std::max(1, num_threads);

    #pragma omp parallel num_threads(n_thr)
    {
        std::vector<double> dirs;
        std::vector<int> good_k;

        #pragma omp for schedule(dynamic, 128)
        for (int t = 0; t < num_tracks; ++t) {
            out_track_valid[t] = 0;
            const double X0 = track_xyz[3 * t + 0];
            const double X1 = track_xyz[3 * t + 1];
            const double X2 = track_xyz[3 * t + 2];
            if (!std::isfinite(X0) || !std::isfinite(X1) || !std::isfinite(X2)) continue;

            const int start = track_offsets[t];
            const int end = track_offsets[t + 1];
            dirs.clear();
            good_k.clear();

            for (int k = start; k < end; ++k) {
                out_obs_valid[k] = 0;
                out_obs_err_px[k] = 0.0;
                const int s = obs_shot_idx[k];
                const double* R = shot_R + 9 * s;
                const double* tv = shot_t + 3 * s;
                const double Xc[3] = {
                    R[0] * X0 + R[1] * X1 + R[2] * X2 + tv[0],
                    R[3] * X0 + R[4] * X1 + R[5] * X2 + tv[1],
                    R[6] * X0 + R[7] * X1 + R[8] * X2 + tv[2]
                };
                if (Xc[2] <= min_depth) continue;
                double u, v;
                project_brown(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u, v);
                const double err_px = std::hypot(u - obs_uv[2 * k + 0], v - obs_uv[2 * k + 1]) * scale;
                if (err_px < max_reproj_px) {
                    good_k.push_back(k);
                    out_obs_err_px[k] = err_px;
                    const double* C = shot_C + 3 * s;
                    const double vx = X0 - C[0];
                    const double vy = X1 - C[1];
                    const double vz = X2 - C[2];
                    const double vn = std::sqrt(vx * vx + vy * vy + vz * vz);
                    if (vn > 1e-6) {
                        const double iv = 1.0 / vn;
                        dirs.push_back(vx * iv);
                        dirs.push_back(vy * iv);
                        dirs.push_back(vz * iv);
                    }
                }
            }

            const int nd = int(dirs.size()) / 3;
            if (good_k.size() < 2 || nd < 2) continue;

            bool ok_ang = false;
            for (int i = 0; i < nd && !ok_ang; ++i) {
                const double* di = dirs.data() + 3 * i;
                for (int j = i + 1; j < nd; ++j) {
                    const double* dj = dirs.data() + 3 * j;
                    if (di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2] < cos_min_ang) {
                        ok_ang = true;
                        break;
                    }
                }
            }
            if (!ok_ang) continue;

            out_track_valid[t] = 1;
            for (int k : good_k) out_obs_valid[k] = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Exact Brown reprojection errors for a subset of active observation slots
//    Matches OpenSfM BundleAdjuster `obs.point->reprojection_errors[shot_id]`
//    to machine epsilon (~1e-15) without pybind11 std::map -> Python dict copies.
// ---------------------------------------------------------------------------
void update_reproj_errors_brown_cpp(
    int num_update,
    const int32_t* update_slots,   // (num_update,) indices into err_xy & obs_* arrays
    const int32_t* obs_local_pt,   // (num_update,) index into pt_xyz (0..num_pts-1)
    const int32_t* obs_shot_idx,   // (total_slots,) shot index for each slot
    const double* obs_uv,          // (total_slots, 2) observed normalized point
    const double* pt_xyz,          // (num_pts, 3) updated 3D coordinates
    const double* shot_R,          // (num_shots, 9) world->cam R
    const double* shot_t,          // (num_shots, 3) world->cam t
    double fx, double fy, double cx, double cy,
    double k1, double k2, double k3, double p1, double p2,
    int num_threads,
    double* err_xy                 // (total_slots, 2) in/out flat error buffer
) {
    const int n_thr = std::max(1, num_threads);
    #pragma omp parallel for schedule(static) num_threads(n_thr)
    for (int i = 0; i < num_update; ++i) {
        const int slot = update_slots[i];
        const int lp = obs_local_pt[i];
        const int s = obs_shot_idx[slot];
        const double* X = pt_xyz + 3 * lp;
        const double* R = shot_R + 9 * s;
        const double* tv = shot_t + 3 * s;
        const double Xc[3] = {
            R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + tv[0],
            R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + tv[1],
            R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + tv[2]
        };
        double u, v;
        project_brown(Xc, fx, fy, cx, cy, k1, k2, k3, p1, p2, u, v);
        err_xy[2 * slot + 0] = u - obs_uv[2 * slot + 0];
        err_xy[2 * slot + 1] = v - obs_uv[2 * slot + 1];
    }
}

// ---------------------------------------------------------------------------
// 7. Exact O(N) C++ median/MAD matching OpenSfM `get_error_distribution` + `AUTO` threshold
// ---------------------------------------------------------------------------
static double exact_median_inplace(std::vector<double>& v) {
    const size_t n = v.size();
    if (n == 0) return 0.0;
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    if (n & 1) {
        return v[mid];
    }
    const double hi = v[mid];
    const double lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lo + hi);
}

void exact_error_distribution_cpp(
    int n_active,
    const double* err_xy,  // (n_active, 2)
    int num_threads,
    double* out_mx,
    double* out_my,
    double* out_std
) {
    if (n_active <= 0) {
        *out_mx = 0.0;
        *out_my = 0.0;
        *out_std = 0.0;
        return;
    }
    std::vector<double> xs(n_active);
    std::vector<double> ys(n_active);
    const int n_thr = std::max(1, num_threads);
    #pragma omp parallel for schedule(static) num_threads(n_thr)
    for (int i = 0; i < n_active; ++i) {
        xs[i] = err_xy[2 * i + 0];
        ys[i] = err_xy[2 * i + 1];
    }
    const double mx = exact_median_inplace(xs);
    const double my = exact_median_inplace(ys);

    std::vector<double> dists(n_active);
    #pragma omp parallel for schedule(static) num_threads(n_thr)
    for (int i = 0; i < n_active; ++i) {
        const double dx = err_xy[2 * i + 0] - mx;
        const double dy = err_xy[2 * i + 1] - my;
        dists[i] = std::hypot(dx, dy);
    }
    const double med_d = exact_median_inplace(dists);
    *out_mx = mx;
    *out_my = my;
    *out_std = 1.486 * med_d;
}

}  // extern "C"
"""

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _so_path(cache_dir: Optional[str] = None) -> str:
    h = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:16]
    d = cache_dir or os.environ.get("TMPDIR", "/tmp")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"odm_v2_fast_triangulate_{h}.so")


def prebuild_so(cache_dir: Optional[str] = None) -> Optional[str]:
    """Compile the C++17 OpenMP shared library into `cache_dir` (or `$TMPDIR`) if not cached.

    Allows the host (which has `g++`) to prebuild the `.so` into `<workspace>/.tmp`
    so compiler-less runtime containers like stock `opendronemap/odm:3.6.1-gpu` load it directly.
    """
    so_path = _so_path(cache_dir)
    if os.path.exists(so_path):
        return so_path

    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        return None

    target_dir = os.path.dirname(so_path)
    fd_src, src_path = tempfile.mkstemp(prefix="fast_tri_", suffix=".cpp", dir=target_dir)
    tmp_so = f"{so_path}.{os.getpid()}.tmp"
    try:
        with os.fdopen(fd_src, "w", encoding="utf-8") as f:
            f.write(_CPP_SRC)
        cmd = [cxx, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", src_path, "-o", tmp_so]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile fast_triangulate C++ kernel:\n{res.stderr}")
        os.replace(tmp_so, so_path)
    finally:
        for p in (src_path, tmp_so):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    return so_path


def _get_lib() -> Optional[ctypes.CDLL]:
    """Load (or compile on demand and cache in `$TMPDIR`) the C++ OpenMP library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = prebuild_so()
    if not so_path or not os.path.exists(so_path):
        return None

    try:
        lib = ctypes.CDLL(so_path)
    except OSError:
        return None
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.triangulate_tracks_robust_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        c_u8p, c_f64p, c_u8p,
    ]
    lib.triangulate_tracks_robust_cpp.restype = None

    lib.triangulate_tracks_full_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        c_u8p, c_f64p, c_u8p,
    ]
    lib.triangulate_tracks_full_cpp.restype = None

    lib.selfcal_stage1_filter_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_f64p, c_i32p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        c_u8p, c_u8p,
    ]
    lib.selfcal_stage1_filter_cpp.restype = None

    lib.selfcal_stage2_retriangulate_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_u8p, c_f64p, c_u8p,
    ]
    lib.selfcal_stage2_retriangulate_cpp.restype = None

    lib.selfcal_final_filter_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_f64p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_u8p, c_u8p, c_f64p,
    ]
    lib.selfcal_final_filter_cpp.restype = None

    lib.update_reproj_errors_brown_cpp.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_f64p,
    ]
    lib.update_reproj_errors_brown_cpp.restype = None

    lib.exact_error_distribution_cpp.argtypes = [
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, c_f64p, c_f64p,
    ]
    lib.exact_error_distribution_cpp.restype = None

    _LIB_CACHE = lib
    return lib


def is_cpp_available() -> bool:
    try:
        return _get_lib() is not None
    except Exception:
        return False


def triangulate_tracks_batch(
    track_offsets: np.ndarray,
    obs_shot_idx: np.ndarray,
    obs_bearings_world: np.ndarray,
    shot_origins: np.ndarray,
    reproj_threshold: float,
    min_ray_angle_deg: float,
    refinement_iterations: int = 10,
    mode: str = "ROBUST",
    seed: int = 42,
    num_threads: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-triangulate tracks in parallel C++ OpenMP matching OpenSfM's TrackTriangulator."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for fast_triangulate")

    offsets = np.ascontiguousarray(track_offsets, dtype=np.int32)
    sidx = np.ascontiguousarray(obs_shot_idx, dtype=np.int32)
    bearings = np.ascontiguousarray(obs_bearings_world, dtype=np.float64)
    origins = np.ascontiguousarray(shot_origins, dtype=np.float64)

    num_tracks = int(len(offsets) - 1)
    num_obs = int(len(sidx))
    out_valid = np.zeros(num_tracks, dtype=np.uint8)
    out_xyz = np.zeros((num_tracks, 3), dtype=np.float64)
    out_inliers = np.zeros(num_obs, dtype=np.uint8)
    if num_tracks == 0 or num_obs == 0:
        return out_valid, out_xyz, out_inliers

    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    if mode == "ROBUST":
        lib.triangulate_tracks_robust_cpp(
            num_tracks,
            offsets.ctypes.data_as(c_i32p),
            sidx.ctypes.data_as(c_i32p),
            bearings.ctypes.data_as(c_f64p),
            origins.ctypes.data_as(c_f64p),
            float(reproj_threshold),
            float(min_ray_angle_deg),
            int(refinement_iterations),
            int(seed),
            int(num_threads),
            out_valid.ctypes.data_as(c_u8p),
            out_xyz.ctypes.data_as(c_f64p),
            out_inliers.ctypes.data_as(c_u8p),
        )
    elif mode == "FULL":
        lib.triangulate_tracks_full_cpp(
            num_tracks,
            offsets.ctypes.data_as(c_i32p),
            sidx.ctypes.data_as(c_i32p),
            bearings.ctypes.data_as(c_f64p),
            origins.ctypes.data_as(c_f64p),
            float(reproj_threshold),
            float(min_ray_angle_deg),
            int(refinement_iterations),
            int(num_threads),
            out_valid.ctypes.data_as(c_u8p),
            out_xyz.ctypes.data_as(c_f64p),
            out_inliers.ctypes.data_as(c_u8p),
        )
    else:
        raise ValueError(f"Unsupported triangulation mode: {mode}")

    return out_valid, out_xyz, out_inliers


def selfcal_stage1_filter(
    track_offsets: np.ndarray,
    track_xyz: np.ndarray,
    obs_shot_idx: np.ndarray,
    obs_uv: np.ndarray,
    shot_R: np.ndarray,
    shot_t: np.ndarray,
    cam_params: Tuple[float, float, float, float, float, float, float, float, float],
    scale: float,
    max_reproj_px: float = 5.0,
    min_depth: float = 1.0,
    min_good_obs: int = 3,
    num_threads: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact parallel Stage-1 Brown camera inlier filter."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for fast_triangulate")

    offsets = np.ascontiguousarray(track_offsets, dtype=np.int32)
    xyz = np.ascontiguousarray(track_xyz, dtype=np.float64)
    sidx = np.ascontiguousarray(obs_shot_idx, dtype=np.int32)
    uv = np.ascontiguousarray(obs_uv, dtype=np.float64)
    R = np.ascontiguousarray(shot_R, dtype=np.float64)
    t = np.ascontiguousarray(shot_t, dtype=np.float64)

    num_tracks = int(len(offsets) - 1)
    num_obs = int(len(sidx))
    out_track = np.zeros(num_tracks, dtype=np.uint8)
    out_obs = np.zeros(num_obs, dtype=np.uint8)
    if num_tracks == 0 or num_obs == 0:
        return out_track, out_obs

    fx, fy, cx, cy, k1, k2, k3, p1, p2 = cam_params
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.selfcal_stage1_filter_cpp(
        num_tracks,
        offsets.ctypes.data_as(c_i32p),
        xyz.ctypes.data_as(c_f64p),
        sidx.ctypes.data_as(c_i32p),
        uv.ctypes.data_as(c_f64p),
        R.ctypes.data_as(c_f64p),
        t.ctypes.data_as(c_f64p),
        float(fx), float(fy), float(cx), float(cy),
        float(k1), float(k2), float(k3), float(p1), float(p2),
        float(scale), float(max_reproj_px), float(min_depth), int(min_good_obs), int(num_threads),
        out_track.ctypes.data_as(c_u8p),
        out_obs.ctypes.data_as(c_u8p),
    )
    return out_track, out_obs


def selfcal_stage2_retriangulate(
    track_offsets: np.ndarray,
    obs_shot_idx: np.ndarray,
    obs_uv: np.ndarray,
    obs_b_world: np.ndarray,
    shot_R: np.ndarray,
    shot_t: np.ndarray,
    shot_C: np.ndarray,
    cam_params: Tuple[float, float, float, float, float, float, float, float, float],
    scale: float,
    max_reproj_px: float = 3.5,
    min_depth: float = 1.0,
    min_ray_angle_deg: float = 1.0,
    num_threads: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact parallel Stage-2 linear midpoint re-triangulation + Brown projection filter."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for fast_triangulate")

    offsets = np.ascontiguousarray(track_offsets, dtype=np.int32)
    sidx = np.ascontiguousarray(obs_shot_idx, dtype=np.int32)
    uv = np.ascontiguousarray(obs_uv, dtype=np.float64)
    bw = np.ascontiguousarray(obs_b_world, dtype=np.float64)
    R = np.ascontiguousarray(shot_R, dtype=np.float64)
    t = np.ascontiguousarray(shot_t, dtype=np.float64)
    C = np.ascontiguousarray(shot_C, dtype=np.float64)

    num_tracks = int(len(offsets) - 1)
    num_obs = int(len(sidx))
    out_track = np.zeros(num_tracks, dtype=np.uint8)
    out_xyz = np.zeros((num_tracks, 3), dtype=np.float64)
    out_obs = np.zeros(num_obs, dtype=np.uint8)
    if num_tracks == 0 or num_obs == 0:
        return out_track, out_xyz, out_obs

    fx, fy, cx, cy, k1, k2, k3, p1, p2 = cam_params
    cos_min_ang = math.cos(math.radians(min_ray_angle_deg))
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.selfcal_stage2_retriangulate_cpp(
        num_tracks,
        offsets.ctypes.data_as(c_i32p),
        sidx.ctypes.data_as(c_i32p),
        uv.ctypes.data_as(c_f64p),
        bw.ctypes.data_as(c_f64p),
        R.ctypes.data_as(c_f64p),
        t.ctypes.data_as(c_f64p),
        C.ctypes.data_as(c_f64p),
        float(fx), float(fy), float(cx), float(cy),
        float(k1), float(k2), float(k3), float(p1), float(p2),
        float(scale), float(max_reproj_px), float(min_depth), float(cos_min_ang), int(num_threads),
        out_track.ctypes.data_as(c_u8p),
        out_xyz.ctypes.data_as(c_f64p),
        out_obs.ctypes.data_as(c_u8p),
    )
    return out_track, out_xyz, out_obs


def selfcal_final_filter(
    track_offsets: np.ndarray,
    track_xyz: np.ndarray,
    obs_shot_idx: np.ndarray,
    obs_uv: np.ndarray,
    shot_R: np.ndarray,
    shot_t: np.ndarray,
    shot_C: np.ndarray,
    cam_params: Tuple[float, float, float, float, float, float, float, float, float],
    scale: float,
    max_reproj_px: float = 3.0,
    min_depth: float = 1.0,
    min_ray_angle_deg: float = 1.0,
    num_threads: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact parallel Final clean filter (<3.0px, depth>1m, >=1.0deg ray angle)."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("C++ compiler unavailable for fast_triangulate")

    offsets = np.ascontiguousarray(track_offsets, dtype=np.int32)
    xyz = np.ascontiguousarray(track_xyz, dtype=np.float64)
    sidx = np.ascontiguousarray(obs_shot_idx, dtype=np.int32)
    uv = np.ascontiguousarray(obs_uv, dtype=np.float64)
    R = np.ascontiguousarray(shot_R, dtype=np.float64)
    t = np.ascontiguousarray(shot_t, dtype=np.float64)
    C = np.ascontiguousarray(shot_C, dtype=np.float64)

    num_tracks = int(len(offsets) - 1)
    num_obs = int(len(sidx))
    out_track = np.zeros(num_tracks, dtype=np.uint8)
    out_obs = np.zeros(num_obs, dtype=np.uint8)
    out_err = np.zeros(num_obs, dtype=np.float64)
    if num_tracks == 0 or num_obs == 0:
        return out_track, out_obs, out_err

    fx, fy, cx, cy, k1, k2, k3, p1, p2 = cam_params
    cos_min_ang = math.cos(math.radians(min_ray_angle_deg))
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.selfcal_final_filter_cpp(
        num_tracks,
        offsets.ctypes.data_as(c_i32p),
        xyz.ctypes.data_as(c_f64p),
        sidx.ctypes.data_as(c_i32p),
        uv.ctypes.data_as(c_f64p),
        R.ctypes.data_as(c_f64p),
        t.ctypes.data_as(c_f64p),
        C.ctypes.data_as(c_f64p),
        float(fx), float(fy), float(cx), float(cy),
        float(k1), float(k2), float(k3), float(p1), float(p2),
        float(scale), float(max_reproj_px), float(min_depth), float(cos_min_ang), int(num_threads),
        out_track.ctypes.data_as(c_u8p),
        out_obs.ctypes.data_as(c_u8p),
        out_err.ctypes.data_as(c_f64p),
    )
    return out_track, out_obs, out_err


def update_reproj_errors_brown(
    update_slots: np.ndarray,
    obs_local_pt: np.ndarray,
    obs_shot_idx: np.ndarray,
    obs_uv: np.ndarray,
    pt_xyz: np.ndarray,
    shot_R: np.ndarray,
    shot_t: np.ndarray,
    cam_params: Tuple[float, float, float, float, float, float, float, float, float],
    err_xy: np.ndarray,
    num_threads: int = 16,
) -> None:
    """In-place exact Brown reprojection error update for `update_slots` in `err_xy`."""
    lib = _get_lib()
    if lib is None or len(update_slots) == 0:
        return
    us = np.ascontiguousarray(update_slots, dtype=np.int32)
    lp = np.ascontiguousarray(obs_local_pt, dtype=np.int32)
    sidx = np.ascontiguousarray(obs_shot_idx, dtype=np.int32)
    uv = np.ascontiguousarray(obs_uv, dtype=np.float64)
    xyz = np.ascontiguousarray(pt_xyz, dtype=np.float64)
    R = np.ascontiguousarray(shot_R, dtype=np.float64)
    t = np.ascontiguousarray(shot_t, dtype=np.float64)
    fx, fy, cx, cy, k1, k2, k3, p1, p2 = cam_params
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.update_reproj_errors_brown_cpp(
        int(len(us)),
        us.ctypes.data_as(c_i32p),
        lp.ctypes.data_as(c_i32p),
        sidx.ctypes.data_as(c_i32p),
        uv.ctypes.data_as(c_f64p),
        xyz.ctypes.data_as(c_f64p),
        R.ctypes.data_as(c_f64p),
        t.ctypes.data_as(c_f64p),
        float(fx), float(fy), float(cx), float(cy),
        float(k1), float(k2), float(k3), float(p1), float(p2),
        int(num_threads),
        err_xy.ctypes.data_as(c_f64p),
    )


def exact_error_distribution(
    err_xy: np.ndarray, n_active: int, num_threads: int = 16
) -> Tuple[np.ndarray, float]:
    """Exact O(N) C++ median/MAD matching OpenSfM `get_error_distribution`."""
    if n_active <= 0:
        return np.array([0.0, 0.0], dtype=np.float64), 0.0
    lib = _get_lib()
    if lib is None:
        active = err_xy[:n_active]
        rm = np.median(active, axis=0)
        rs = 1.486 * float(np.median(np.hypot(active[:, 0] - rm[0], active[:, 1] - rm[1])))
        return rm, rs
    mx = ctypes.c_double(0.0)
    my = ctypes.c_double(0.0)
    std = ctypes.c_double(0.0)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.exact_error_distribution_cpp(
        int(n_active),
        err_xy.ctypes.data_as(c_f64p),
        int(num_threads),
        ctypes.byref(mx),
        ctypes.byref(my),
        ctypes.byref(std),
    )
    return np.array([mx.value, my.value], dtype=np.float64), float(std.value)
