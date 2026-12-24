// modal_damping.h against its definition: no robot.
#include <cstdio>
#include <cstdlib>

#include "modal_damping.h"

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
  failures += ok ? 0 : 1;
}

int main() {
  // 1. Decoupled: the diagonal law exactly.
  ModalMatrix6d lam = ModalVector6d(3.0, 3.2, 2.5, 0.3, 0.25, 0.05).asDiagonal();
  ModalVector6d k(3000, 3000, 1000, 200, 200, 5);
  ModalMatrix6d d = modalDamping(lam, k, 0.7);
  ModalMatrix6d d_diag = (2.0 * 0.7 * (k.cwiseProduct(lam.diagonal())).array().sqrt()).matrix().asDiagonal();
  check((d - d_diag).norm() < 1e-9 * d_diag.norm(), "decoupled inertia: equals 2 zeta sqrt(K_i Lambda_ii)");

  // 2. Coupled (the tip 0.25 m below the wrist: x and ry share the wrist's inertia): every mode at zeta, D symmetric
  // positive definite. The modes: Lambda^-1 K v = w^2 v; D's modal damping v^T D v / (2 w v^T Lambda v) = zeta.
  const double m = 3.0, inertia = 0.05, l = 0.25;
  lam.setIdentity();
  lam(0, 0) = m; lam(0, 4) = lam(4, 0) = -m * l; lam(4, 4) = inertia + m * l * l;
  lam(1, 1) = m; lam(1, 3) = lam(3, 1) = m * l; lam(3, 3) = inertia + m * l * l;
  lam(2, 2) = 2.5; lam(5, 5) = 0.05;
  d = modalDamping(lam, k, 0.7);
  const Eigen::SelfAdjointEigenSolver<ModalMatrix6d> spd(d);
  check((d - d.transpose()).norm() < 1e-9 && spd.eigenvalues().minCoeff() > 0.0, "coupled: D symmetric positive definite");
  const Eigen::GeneralizedSelfAdjointEigenSolver<ModalMatrix6d> modes(ModalMatrix6d(k.asDiagonal()), lam);
  double worst = 0.0;
  for (int i = 0; i < 6; ++i) {
    const ModalVector6d v = modes.eigenvectors().col(i);
    const double w = std::sqrt(modes.eigenvalues()(i));
    const double zeta = v.dot(d * v) / (2.0 * w * v.dot(lam * v));
    worst = std::max(worst, std::abs(zeta - 0.7));
  }
  std::printf("  worst modal zeta error %.2e\n", worst);
  check(worst < 1e-6, "coupled: every mode at zeta 0.7");

  // 3. The wrist pitch (joint 6) through J6 = (L, 0, 0, 0, 1, 0) at the tip: the diagonal law's damping on it vs the modal
  // law's, at the search gains the robot rang with (3000 / 200, zeta 1) and the spiral's new ones (1500 / 80, zeta 0.7).
  ModalVector6d j6 = ModalVector6d::Zero();
  j6(0) = l; j6(4) = 1.0;
  ModalVector6d k_new(1500, 1500, 1000, 80, 80, 5);
  ModalMatrix6d diag_old = (2.0 * 1.0 * (k.cwiseProduct(lam.diagonal())).array().sqrt()).matrix().asDiagonal();
  const double dq6_old = j6.dot(diag_old * j6), dq6_new = j6.dot(modalDamping(lam, k_new, 0.7) * j6);
  std::printf("  joint 6 damping: diagonal law at 3000/200, zeta 1: %.1f Nms/rad; modal at 1500/80, zeta 0.7: %.1f\n",
              dq6_old, dq6_new);
  check(dq6_new < 0.4 * dq6_old, "joint 6 damping cut to under 0.4 x");
  // The tilt search keeps its stiffness (3000 3000 2000 / 200 200 30: the path policies' tuning) and changes the damping
  // alone (--modal-damping 0.7).
  const ModalVector6d k_tilt = (ModalVector6d() << 3000, 3000, 2000, 200, 200, 30).finished();
  const double dq6_tilt = j6.dot(modalDamping(lam, k_tilt, 0.7) * j6);
  std::printf("  the tilt search, modal at 3000/200, zeta 0.7: %.1f Nms/rad (zeta 1: %.1f)\n", dq6_tilt,
              j6.dot(modalDamping(lam, k_tilt, 1.0) * j6));
  check(dq6_tilt < 0.4 * dq6_old, "joint 6 damping at the tilt search's stiffness cut to under 0.4 x");

  // 4. A zero stiffness axis gives no damping there and no NaN.
  ModalVector6d k0 = k;
  k0(5) = 0.0;
  d = modalDamping(lam, k0, 0.7);
  check(d.allFinite() && std::abs(d(5, 5)) < 1e-6, "zero stiffness axis: finite, no damping");

  std::printf(failures ? "FAILED\n" : "all passed\n");
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
