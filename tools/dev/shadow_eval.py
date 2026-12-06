"""Summarise shadow_diag.txt from the shadow-walk diagnostic (src/shadow_walks.cpp).

Usage: python shadow_eval.py shadow_diag.txt [E_lo E_hi]
"""
import sys
import numpy as np

path = sys.argv[1]
rows = [list(map(float, l.split())) for l in open(path)]
E0 = np.array([r[0] for r in rows])
cat = np.array([int(r[1]) for r in rows])
K, nc = int(rows[0][2]), int(rows[0][3])
per = 1 + 2 * nc + 3 + 2 + 3
real = np.array([r[4:4 + nc] for r in rows])
off = np.zeros(K)
sh = np.zeros((len(rows), K, nc)); dr = np.zeros_like(sh)
ms = np.zeros((len(rows), K, 3)); rx = np.zeros((len(rows), K)); nx = np.zeros_like(rx)
lost = np.zeros_like(rx); unf = np.zeros_like(rx); noisy = np.zeros_like(rx)
for i, r in enumerate(rows):
    for k in range(K):
        b = 4 + nc + k * per
        off[k] = r[b]
        sh[i, k] = r[b + 1:b + 1 + nc]
        dr[i, k] = r[b + 1 + nc:b + 1 + 2 * nc]
        ms[i, k] = r[b + 1 + 2 * nc:b + 4 + 2 * nc]
        rx[i, k], nx[i, k], lost[i, k], unf[i, k], noisy[i, k] = r[b + 4 + 2 * nc:b + 9 + 2 * nc]

sel = slice(None)
if len(sys.argv) > 2:
    lo, hi = map(float, sys.argv[2:4])
    m = (E0 >= lo) & (E0 < hi)
    E0, real, sh, dr, ms, rx, nx, lost, unf, noisy = (a[m] for a in (E0, real, sh, dr, ms, rx, nx, lost, unf, noisy))
N = len(E0)
print(f"roots {N}, E0 {E0.min():.3g}-{E0.max():.3g} eV, cells {nc}")
cells = [j for j in range(nc) if real[:, j].sum() + dr[:, :, j].sum() > 0]
print("crossing cells (index):", cells, " real crossing mean", real.sum(1).mean().round(4))


def mse(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


print("\nTotal weight crossing E_c (all cells): shadow vs direct")
print(f"{'off':>6} {'shadow':>16} {'direct':>16} {'z':>6} {'var_s/var_d':>11} {'E[rho^2]':>9} "
      f"{'lost':>8} {'unfoll':>8} {'noisy/rt':>8}")
for k in range(K):
    s = sh[:, k].sum(1); d = dr[:, k].sum(1)
    ms_, es = mse(s); md, ed = mse(d)
    z = (ms_ - md) / np.hypot(es, ed)
    print(f"{off[k]:6.3f} {ms_:8.4f}±{es:6.4f} {md:8.4f}±{ed:6.4f} {z:6.2f} "
          f"{s.var() / d.var():11.3f} {np.mean(s**2):9.3f} {lost[:, k].mean():8.4f} "
          f"{unf[:, k].mean():8.4f} {noisy[:, k].mean():8.3f}")

print("\nBy cell (shadow / direct means)")
for j in cells:
    print(f" cell {j}: " + "  ".join(
        f"{off[k]:+.3f}: {sh[:, k, j].mean():.4f}/{dr[:, k, j].mean():.4f}" for k in range(K)))

print("\nPrimary shadow weight when the real primary first falls below 1 MeV, 100 keV, 1 keV, and at the shadow's crossing")
print(f"{'off':>6} {'mile':>6} {'n':>6} {'zero%':>6} {'mean':>7} {'E[r^2]':>8} {'med':>7} {'sd ln':>6}")
labels = ["1MeV", "100keV", "1keV"]
for k in range(K):
    for m in range(4):
        v = ms[:, k, m] if m < 3 else rx[:, k]
        v = v[v >= 0]
        if len(v) == 0:
            continue
        nz = v[v > 0]
        lab = labels[m] if m < 3 else "E_c"
        sd = np.log(nz).std() if len(nz) > 1 else np.nan
        med = np.median(nz) if len(nz) else np.nan
        print(f"{off[k]:6.3f} {lab:>6} {len(v):6d} {100 * (1 - len(nz) / len(v)):6.1f} "
              f"{v.mean():7.3f} {np.mean(v**2):8.3f} {med:7.3f} {sd:6.2f}")

print("\nln rho spread at the shadow's crossing against the real walk's collisions")
for k in range(K):
    v = rx[:, k]; n = nx[:, k]
    ok = v > 0
    out = []
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 80), (80, 10**6)]:
        m = ok & (n >= lo) & (n < hi)
        if m.sum() > 5:
            out.append(f"[{lo},{hi}) n={m.sum()} sd={np.log(v[m]).std():.2f}")
    print(f" {off[k]:+.3f}: " + "; ".join(out))

# Milestone estimand: weight of the primary falling below 1 MeV / 100 keV / 1 keV
tail = np.array([r[4 + nc + K * per:] for r in rows])
if len(sys.argv) > 2:
    tail = tail[m]
reach_real = tail[:, :3]
reach_dir = tail[:, 3:3 + 3 * K].reshape(-1, K, 3)
t_sh, t_dir = tail[:, -2], tail[:, -1]
c_real = t_sh.sum() / N            # one real walk carrying K shadows
c_dir = t_dir.sum() / (N * K)      # one direct walk
c_marg = max(c_real - c_dir, 1e-30) / K   # extra cost of one shadow
print(f"\nCost per root: direct walk {1e3 * c_dir:.3f} ms, real walk with {K} shadows "
      f"{1e3 * c_real:.3f} ms -> marginal cost of a shadow {c_marg / c_dir:.2f} direct walks")
print("\nPrimary falling below each milestone: shadow vs direct, variance ratio and "
      "figure-of-merit gain (direct var x cost / shadow var x marginal cost)")
print(f"{'off':>6} " + " ".join(f"{l:>34}" for l in labels + ['E_c (all, total)']))
for k in range(K):
    out = []
    for j in range(4):
        if j < 3:
            s = np.where(ms[:, k, j] < 0, 0.0, ms[:, k, j]); d = reach_dir[:, k, j]
        else:
            s = sh[:, k].sum(1); d = dr[:, k].sum(1)
        z = (s.mean() - d.mean()) / np.hypot(s.std() / np.sqrt(N), d.std() / np.sqrt(N))
        vr = s.var() / d.var()
        out.append(f"{s.mean():.3f}/{d.mean():.3f} z{z:+5.1f} v{vr:6.2f} G{c_dir / (vr * c_marg):6.2f}")
    print(f"{off[k]:6.3f} " + " ".join(f"{o:>34}" for o in out))

print("\nDifferences D(E e^off) - D(E): correlated (shadow - real, same walk) vs independent "
      "(two direct walks); variance ratio and figure-of-merit gain")
print(f"{'off':>6} " + " ".join(f"{l:>40}" for l in labels + ['E_c (all, total)']))
for k in range(K):
    out = []
    for j in range(4):
        if j < 3:
            s = np.where(ms[:, k, j] < 0, 0.0, ms[:, k, j]) * (reach_real[:, j] > 0)
            r = reach_real[:, j]; d = reach_dir[:, k, j]
        else:
            s = sh[:, k].sum(1); r = real.sum(1); d = dr[:, k].sum(1)
        dc = s - r
        v_ind = d.var() + r.var()
        vr = dc.var() / v_ind
        # correlated: one walk (the real one) plus one shadow; independent: two walks
        g = (v_ind * 2 * c_dir) / (dc.var() * (c_dir + c_marg))
        out.append(f"{dc.mean():+.4f}±{dc.std() / np.sqrt(N):.4f} vs {d.mean() - r.mean():+.4f} "
                   f"v{vr:5.2f} G{g:5.1f}")
    print(f"{off[k]:6.3f} " + " ".join(f"{o:>40}" for o in out))
