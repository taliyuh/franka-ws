// Modal damping for a Cartesian impedance (the double diagonalisation, Albu-Schaeffer / Ott): every coupled mode of
// Lambda xdd + D xd + K x = 0 at damping ratio zeta, with D = 2 zeta (Lambda # K), the matrix geometric mean:
//   Lambda # K = K^1/2 (K^1/2 W K^1/2)^-1/2 K^1/2,  W = Lambda^-1.
// One axis: 2 zeta sqrt(K Lambda), as the diagonal law; with coupling (the task inertia at a tip far below the wrist)
// it does not inflate the wrist's damping by the arm's mass the way 2 zeta sqrt(K_i Lambda_ii) does (robot 2026-12-21:
// ~30 Nms/rad on joint 6, peg_search.cpp Options::spiral_gains).
#pragma once

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

using ModalMatrix6d = Eigen::Matrix<double, 6, 6>;
using ModalVector6d = Eigen::Matrix<double, 6, 1>;

inline ModalMatrix6d modalDamping(const ModalMatrix6d& lambda, const ModalVector6d& k, double zeta) {
  const ModalMatrix6d lambda_sym = 0.5 * (lambda + lambda.transpose());
  const ModalMatrix6d w = lambda_sym.ldlt().solve(ModalMatrix6d::Identity());
  const ModalVector6d ks = k.cwiseMax(0.0).cwiseSqrt();
  ModalMatrix6d a = ks.asDiagonal() * w * ks.asDiagonal();
  a = 0.5 * (a + a.transpose());
  const Eigen::SelfAdjointEigenSolver<ModalMatrix6d> eig(a);
  const ModalVector6d inv_sqrt = eig.eigenvalues().cwiseMax(1e-9).cwiseSqrt().cwiseInverse();
  const ModalMatrix6d a_inv_sqrt = eig.eigenvectors() * inv_sqrt.asDiagonal() * eig.eigenvectors().transpose();
  ModalMatrix6d d = 2.0 * zeta * ks.asDiagonal() * a_inv_sqrt * ks.asDiagonal();
  return 0.5 * (d + d.transpose());
}
