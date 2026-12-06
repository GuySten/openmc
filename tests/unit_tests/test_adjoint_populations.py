import h5py
import numpy as np
import pytest

import openmc
from openmc.adjoint_populations import (
    CLASS_FISSION, CLASS_DELAYED, CLASS_PHOTONEUTRON, CLASS_FISSION_BRANCH,
    CLASS_DELAYED_BRANCH)


def test_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 7, 'photoneutrons': True,
             'perturbed_importance': True}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value


def test_settings_checks():
    s = openmc.Settings()
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 0}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'photoneutrons': True}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3, 'depth': 3}
    with pytest.raises(TypeError):
        s.adjoint_populations = {'n_generation': 3, 'photoneutrons': 1}


def _write(path, weight, weight_t0, photoneutrons=True, perturbed=True):
    n_batches, n_class, n_tag, n_depth = weight.shape
    with h5py.File(path, 'w') as f:
        g = f.create_group('adjoint_populations')
        g['n_generation'] = n_depth - 1
        g['n_batches'] = n_batches
        g['n_class'] = n_class
        g['n_tag'] = n_tag
        g['photoneutrons'] = int(photoneutrons)
        g['perturbed_importance'] = int(perturbed)
        g['weight'] = weight.ravel()
        g['weight_t0'] = weight_t0.ravel()
        g['site_weight'] = np.ones(n_class)
        g['n_roots_last_generation'] = np.zeros(n_class, dtype=np.int64)
        g['raw_weight_last_generation'] = np.zeros(n_class)
        g['n_histories'] = 0


def _read(path, keff):
    with h5py.File(path, 'r') as f:
        return openmc.AdjointPopulations(f['adjoint_populations'], keff)


def test_estimators(run_in_tmpdir):
    """Every estimator against its formula, on exact (noiseless) sums"""
    L, k = 3, 1.2
    w = np.zeros((4, 5, 9, L + 1))
    wt = np.zeros_like(w)
    # Fission roots: prompt, and groups 1 and 2
    w[:, CLASS_FISSION, 0, :] = 100.0
    w[:, CLASS_FISSION, 1, :] = 0.2
    w[:, CLASS_FISSION, 2, :] = 0.4
    wt[:, CLASS_FISSION, 0, 1:] = 100.0 * 2e-8
    # Delayed roots
    w[:, CLASS_DELAYED, 1, :] = 0.25
    w[:, CLASS_DELAYED, 2, :] = 0.45
    # Photoneutrons: prompt, and group 2 from photofission
    w[:, CLASS_PHOTONEUTRON, 0, :] = 0.05
    w[:, CLASS_PHOTONEUTRON, 2, :] = 0.01
    wt[:, CLASS_PHOTONEUTRON, 0, 1:] = 0.05 * 5e-8
    # Photoneutron branches of the fission- and delayed-root trees
    w[:, CLASS_FISSION_BRANCH, 0, 1:] = 0.3
    wt[:, CLASS_FISSION_BRANCH, 0, 1:] = 0.3 * 4e-8
    w[:, CLASS_DELAYED_BRANCH, 1, 1:] = 0.002
    w[:, CLASS_DELAYED_BRANCH, 2, 1:] = 0.003
    _write('ap.h5', w, wt)
    ap = _read('ap.h5', k)

    I_F, T_F = 100.6, 2e-6
    I_P, T_P = 0.06, 0.05 * 5e-8
    B_F, BT_F = 0.3, 0.3 * 4e-8
    assert ap.n_delayed_groups == 2
    assert ap.beta_eff().n == pytest.approx(0.70 / I_F)
    assert ap.beta_eff(2).n == pytest.approx(0.45 / I_F)
    assert ap.beta_eff(forced=False).n == pytest.approx(0.6 / I_F)
    assert ap.generation_time().n == pytest.approx(T_F / (k * I_F))
    assert ap.generation_time().s == pytest.approx(0.0)

    drho = I_P / I_F
    kp = k / (1 - k * drho)
    assert ap.photoneutron_reactivity().n == pytest.approx(drho)
    assert ap.keff_with_photoneutrons().n == pytest.approx(kp)
    assert 1 / k - 1 / ap.keff_with_photoneutrons().n == pytest.approx(drho)
    g = 1 + (L - 1) * k * drho
    den = (I_F + B_F) / g + k * I_P
    assert ap.beta_eff_with_photoneutrons().n == \
        pytest.approx(((0.70 + 0.005) / g + k * 0.01) / den)
    assert ap.delta_beta_eff(1).n == \
        pytest.approx((0.25 + 0.002) / g / den - 0.25 / I_F)
    lam_p = ((T_F + BT_F) / g + k * T_P) / (kp * den)
    assert ap.generation_time_with_photoneutrons().n == pytest.approx(lam_p)
    assert ap.delta_generation_time().n == \
        pytest.approx(lam_p - T_F / (k * I_F))
    assert len(ap.depth_curve('beta_eff', group=1)) == L

    with pytest.raises(ValueError):
        ap.beta_eff(depth=0)
    with pytest.raises(ValueError):
        ap.beta_eff(group=9)

    # Without perturbed importance, the changes are refused
    _write('ap2.h5', w, wt, perturbed=False)
    ap2 = _read('ap2.h5', k)
    assert ap2.photoneutron_reactivity().n == pytest.approx(drho)
    with pytest.raises(ValueError):
        ap2.delta_beta_eff()
    with pytest.raises(ValueError):
        ap2.delta_generation_time()


def test_uncertainty_matches_delta_method(run_in_tmpdir):
    """The reported sigma of a ratio is the delta-method sigma"""
    rng = np.random.default_rng(1)
    n = 200
    w = np.zeros((n, 5, 9, 2))
    num = 0.7 + 0.05 * rng.standard_normal(n)
    den = 100.0 + 2.0 * rng.standard_normal(n) + 10.0 * (num - 0.7)
    w[:, CLASS_DELAYED, 1, 1] = num
    w[:, CLASS_FISSION, 0, 1] = den
    _write('ap.h5', w, np.zeros_like(w), photoneutrons=False)
    ap = _read('ap.h5', 1.0)

    r = num.mean() / den.mean()
    z = (num - num.mean()) / den.mean() - r * (den - den.mean()) / den.mean()
    b = ap.beta_eff()
    assert b.n == pytest.approx(r)
    assert b.s == pytest.approx(z.std(ddof=1) / np.sqrt(n), rel=1e-4)
    with pytest.raises(ValueError):
        ap.photoneutron_reactivity()


def test_energy_group_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_energy_bins': [2.2246e6, 3.0e6, 2.0e7],
             'photoneutron_energy_variable': 'photoneutron'}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value


def test_energy_group_settings_checks():
    s = openmc.Settings()
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_energy_bins': [3.0e6]}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_energy_bins': [3.0e6, 3.0e6]}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_energy_variable': 'gamma'}


def test_energy_group_estimators(run_in_tmpdir):
    """Grouped photoneutron sums: their reactivity contributions add up to
    the ungrouped one, and each group's importance per weight is its own
    growth over the fission roots'."""
    L, k, n_b = 2, 1.0, 5
    rng = np.random.default_rng(1)
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = [100.0, 90.0, 80.0]
    # Two groups of photoneutron roots, growing differently with depth
    ew = np.zeros((n_b, 2, L + 1))
    ew[:, 0] = [1.0, 0.5, 0.25]
    ew[:, 1] = [2.0, 2.0, 2.0]
    ew *= rng.uniform(0.9, 1.1, size=(n_b, 1, 1))
    w[:, CLASS_PHOTONEUTRON, 0] = ew.sum(axis=1)
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['photoneutron_energy_bins'] = [2.2246e6, 3.0e6, 2.0e7]
        g['photoneutron_energy_variable'] = 'photon_birth'
        g['photoneutron_energy_weight'] = ew.ravel()
    ap = _read('ap.h5', k)
    assert ap.photoneutron_energy_variable == 'photon_birth'
    by_e = ap.photoneutron_reactivity_by_energy(depth=2)
    total = ap.photoneutron_reactivity(depth=2)
    assert sum(x.n for x in by_e) == pytest.approx(total.n)
    imp = ap.photoneutron_importance_by_energy(depth=2)
    fis = 80.0 / 100.0
    assert imp[0].n == pytest.approx((0.25 / 1.0) / fis, rel=1e-9)
    assert imp[1].n == pytest.approx(1.0 / fis, rel=1e-9)


def test_energy_group_estimators_need_the_tally(run_in_tmpdir):
    w = np.ones((3, 5, 9, 3))
    _write('ap.h5', w, np.zeros_like(w))
    ap = _read('ap.h5', 1.0)
    with pytest.raises(ValueError):
        ap.photoneutron_reactivity_by_energy()


def test_fission_nuclide_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_energy_bins': [2.2246e6, 3.0e6, 2.0e7],
             'photoneutron_fission_nuclides': ['U235', 'U238']}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value


def test_fission_nuclide_settings_checks():
    s = openmc.Settings()
    with pytest.raises(TypeError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_fission_nuclides': 'U235'}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_fission_nuclides': []}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_fission_nuclides':
                                 ['U235', 'U235']}


def test_fission_nuclide_estimators(run_in_tmpdir):
    """Photoneutron sums by fissioning nuclide and energy group: they add up
    to the energy-group sums and to the ungrouped reactivity, and each bin's
    importance is its own growth over the fission roots'."""
    L, k, n_b = 2, 1.0, 5
    rng = np.random.default_rng(2)
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = [100.0, 90.0, 80.0]
    # [batch, nuclide bin (U235, U238, other), energy group, depth]
    nw = np.zeros((n_b, 3, 2, L + 1))
    nw[:, 0, 0] = [1.0, 0.5, 0.25]
    nw[:, 0, 1] = [2.0, 2.0, 2.0]
    nw[:, 1, 0] = [0.5, 0.4, 0.3]
    nw[:, 1, 1] = [0.2, 0.1, 0.05]
    nw *= rng.uniform(0.9, 1.1, size=(n_b, 1, 1, 1))
    ew = nw.sum(axis=1)
    w[:, CLASS_PHOTONEUTRON, 0] = ew.sum(axis=1)
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['photoneutron_energy_bins'] = [2.2246e6, 3.0e6, 2.0e7]
        g['photoneutron_energy_variable'] = 'photon_birth'
        g['photoneutron_energy_weight'] = ew.ravel()
        g['photoneutron_fission_nuclides'] = 'U235 U238 other'
        g['photoneutron_nuclide_weight'] = nw.ravel()
    ap = _read('ap.h5', k)
    assert ap.photoneutron_fission_nuclides == ['U235', 'U238', 'other']
    by_n = ap.photoneutron_reactivity_by_nuclide(depth=2)
    by_e = ap.photoneutron_reactivity_by_energy(depth=2)
    for e in range(2):
        assert sum(by_n[j][e].n for j in by_n) == pytest.approx(by_e[e].n)
    total = ap.photoneutron_reactivity(depth=2)
    assert sum(x.n for row in by_n.values() for x in row) == \
        pytest.approx(total.n)
    imp = ap.photoneutron_importance_by_nuclide(depth=2)
    fis = 80.0 / 100.0
    assert imp['U238'][0].n == pytest.approx((0.3 / 0.5) / fis, rel=1e-9)
    assert np.isnan(imp['other'][0].n)


def test_fission_nuclide_estimators_need_the_tally(run_in_tmpdir):
    w = np.ones((3, 5, 9, 3))
    _write('ap.h5', w, np.zeros_like(w))
    ap = _read('ap.h5', 1.0)
    with pytest.raises(ValueError):
        ap.photoneutron_reactivity_by_nuclide()


def test_probe_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    lines = list(openmc.probe_line_energies(2.2246e6, 12.6e6, 7))
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_fission_nuclides': ['U235', 'U238'],
             'photoneutron_probe_energies': lines,
             'photoneutron_probe_fraction': 0.5}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value


def test_probe_settings_checks():
    s = openmc.Settings()
    for bad in ([], [3.0e6, 2.5e6], [0.0, 3.0e6], [3.0e6, 3.0e6]):
        with pytest.raises(ValueError):
            s.adjoint_populations = {'n_generation': 3,
                                     'photoneutron_probe_energies': bad}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_probe_fraction': 0.0}


def test_probe_line_energies():
    e = openmc.probe_line_energies(2.2246e6, 12.6e6, 11, first=1.0e3)
    assert e[0] == pytest.approx(2.2246e6 + 1.0e3)
    assert e[-1] == pytest.approx(12.6e6)
    # Evenly spaced in photoneutron lethargy
    du = np.diff(np.log(e - 2.2246e6))
    assert np.allclose(du, du[0])



def test_probe_line_energies_from_nuclide():
    """A nuclide name gives the threshold from its photonuclear data."""
    try:
        threshold = openmc.photoneutron_threshold('H2')
    except (ValueError, KeyError, OSError, TypeError):
        pytest.skip('No H2 photonuclear data in the cross section library.')
    assert threshold == pytest.approx(2.2246e6, rel=1.0e-3)
    e = openmc.probe_line_energies('H2', 12.6e6, 5)
    assert e[0] == pytest.approx(threshold + 1.0e3)
    assert e[-1] == pytest.approx(12.6e6)

def _resonant_target():
    """A target with a smooth production cross section and a narrow
    resonance, on a grid that resolves it."""
    thr = 1.6647e6
    e = np.unique(np.concatenate([
        np.linspace(thr, 12.6e6, 400),
        2.431e6 + np.linspace(-5e3, 5e3, 201)]))
    smooth = 1e-3 * np.clip(e - thr, 0.0, None) / 1e6
    res = 0.08 / (1.0 + ((e - 2.431e6) / 390.0) ** 2)
    sigma = np.where(e > thr, smooth + res, 0.0)
    removal = 0.08 * (e / 2e6) ** -0.5 + sigma
    return openmc.PhotoneutronTarget(e, sigma, removal)


def _smooth_parts(target, E):
    """Direct and scattered importance whose smooth factors A, B are linear
    in photoneutron lethargy, so the rebuilding is exact."""
    u = np.log(E - target.threshold)
    a = 2.0 + 0.1 * u
    b = 1e-4 * (u - np.log(1e3)) + 1e-6
    s, r = target.sigma_at(E), target.sigma_removal_at(E)
    return s * a / r, b / r


def test_probe_importance_rebuilds_resonance():
    """The direct part follows the resonance, the scattered part does not:
    rebuilt from lines that miss the resonance, the importance matches the
    true function at the resonance, and the refined table interpolates it
    within the tolerance."""
    t = _resonant_target()
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, 30)
    d, s = _smooth_parts(t, lines)
    n_b = 4
    imp = openmc.ProbeImportance(lines, np.tile(d, (n_b, 1)),
                                 np.tile(s, (n_b, 1)), np.ones(n_b), t,
                                 rtol=0.01)
    E = np.concatenate([np.linspace(lines[0], lines[-1], 3000),
                        2.431e6 + np.linspace(-2e3, 2e3, 101)])
    dt, st = _smooth_parts(t, E)
    assert np.allclose(imp.rebuilt(E), dt + st, rtol=1e-9)
    assert imp.interpolation_error(n_points=20) < 0.01
    assert imp.interpolation_error(energies=E) < 0.01
    # The resonance peak is in the refined grid's reach
    peak = imp(np.array([2.431e6]))[0]
    assert peak == pytest.approx((dt + st)[np.argmin(abs(E - 2.431e6))],
                                 rel=0.01)
    # Folding lines and a continuum uses the rebuilt function
    y = np.array([1e-3, 2e-3])
    el = np.array([2.4308e6, 5.0e6])
    dl, sl = _smooth_parts(t, el)
    assert imp.fold(el, y).n == pytest.approx((y * (dl + sl)).sum(), rel=1e-9)
    ce = np.linspace(3.0e6, 4.0e6, 11)
    cp = np.full_like(ce, 1e-9)
    x = np.unique(np.concatenate([ce, t.energy[(t.energy >= 3e6) &
                                               (t.energy <= 4e6)]]))
    dx, sx = _smooth_parts(t, x)
    ref = np.trapezoid(1e-9 * (dx + sx), x)
    assert imp.fold(continuum=(ce, cp)).n == pytest.approx(ref, rel=1e-9)


def test_probe_importance_statistics():
    """Batch statistics of the table and of a fold are the ratio of batch
    means with a delta-method sigma, like every other estimator."""
    t = _resonant_target()
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, 10)
    d, s = _smooth_parts(t, lines)
    rng = np.random.default_rng(4)
    f = rng.uniform(0.9, 1.1, 6)
    noise = rng.uniform(0.8, 1.2, (6, 1))
    imp = openmc.ProbeImportance(lines, d * noise, s * noise, f, t)
    k = 3
    ref = openmc.adjoint_populations._ratio((d[k] + s[k]) * noise[:, 0], f)
    got = imp.fold([lines[k]], [1.0])
    assert got.n == pytest.approx(ref.n, rel=1e-12)
    assert got.s == pytest.approx(ref.s, rel=1e-9)


def test_probe_estimators(run_in_tmpdir):
    L, n_b, K = 2, 3, 4
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = [100.0, 90.0, 80.0]
    pw = np.zeros((n_b, 2, K, 2, L + 1))
    pw[:, 0, :, 0, 0] = 2.0
    pw[:, 0, :, 1, 0] = 1.0
    pw[:, 0, :, 0, 2] = 0.5
    pw[:, 0, :, 1, 2] = 0.25
    pf = np.zeros((n_b, 2))
    pf[:, 0] = 40.0
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = np.linspace(2.3e6, 5e6, K)
        g['probe_fission_nuclides'] = 'U235 other'
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = pf.ravel()
    ap = _read('ap.h5', 1.0)
    assert ap.probe_fission_nuclides == ['U235', 'other']
    d, s = ap.probe_photoneutron_yield('U235')
    assert d[0].n == pytest.approx(2.0 / 40.0)
    assert s[3].n == pytest.approx(1.0 / 40.0)
    d, s = ap.probe_reactivity('U235', depth=2)
    assert d[1].n == pytest.approx(0.5 / 80.0)
    assert s[1].n == pytest.approx(0.25 / 80.0)
    with pytest.raises(ValueError):
        ap.probe_reactivity()          # two bins: one must be named
    w2 = np.ones((3, 5, 9, 3))
    _write('ap2.h5', w2, np.zeros_like(w2))
    with pytest.raises(ValueError):
        _read('ap2.h5', 1.0).probe_reactivity()


def test_probe_importance_empty_bin():
    """A nuclide bin no probe reached rebuilds to zero, with no error."""
    t = _resonant_target()
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, 10)
    z = np.zeros((3, lines.size))
    imp = openmc.ProbeImportance(lines, z, z, np.ones(3), t)
    assert not imp.mean.any()
    assert imp.interpolation_error() == 0.0
    assert imp.fold([3.0e6], [1.0]).n == 0.0


def test_probe_labels_and_rays(run_in_tmpdir):
    """Three probe labels, with rays: direct = rays + coherent-only probes,
    scattered = energy-changed probes; the depth-0 yield rescales the rays by
    their own fission weight."""
    L, n_b, K, M = 2, 3, 4, 5
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = [100.0, 90.0, 80.0]
    pw = np.zeros((n_b, 1, K, 3, L + 1))
    pw[:, 0, :, 1, :] = 0.1          # coherent only
    pw[:, 0, :, 2, :] = 0.3          # energy-changed
    rw = np.zeros((n_b, 1, K, L + 1))
    rw[:, 0, :, :] = 2.0
    pf = np.full((n_b, 1), 40.0)
    rf = np.full((n_b, 1), 20.0)
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = np.linspace(2.3e6, 5e6, K)
        g['probe_fission_nuclides'] = 'all'
        g['probe_n_labels'] = 3
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = pf.ravel()
        g['ray_neutron_energies'] = np.geomspace(1e3, 6e6, M)
        g['ray_weight'] = rw.ravel()
        g['ray_comb_weight'] = np.zeros((n_b, 1, M, L + 1)).ravel()
        g['ray_fission_weight'] = rf.ravel()
    ap = _read('ap.h5', 1.0)
    assert ap.probe_n_labels == 3
    d, s = ap.probe_reactivity(depth=2)
    assert d[0].n == pytest.approx((2.0 + 0.1) / 80.0)
    assert s[0].n == pytest.approx(0.3 / 80.0)
    d, s = ap.probe_photoneutron_yield()
    # rays per their own fission weight, coherent probes per the probes'
    assert d[0].n == pytest.approx(2.0 / 20.0 + 0.1 / 40.0)
    assert s[0].n == pytest.approx(0.3 / 40.0)


def test_ray_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_probe_energies': [2.3e6, 3e6, 5e6],
             'photoneutron_ray_neutron_energies': [1e3, 1e5, 6e6],
             'photoneutron_ray_fraction': 0.5,
             'photoneutron_ray_allocation': 'fission'}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_ray_neutron_energies': [1e3]}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_ray_fraction': -1.0}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_ray_allocation': 'rank'}


def test_probe_importances_per_nuclide(run_in_tmpdir):
    """With rays and labels, every nuclide bin's table is linearly
    interpolable within the tolerance, including at a narrow resonance."""
    t = _resonant_target()
    K, M, L, n_b = 30, 6, 2, 4
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, K)
    d, sc = _smooth_parts(t, lines)
    rng = np.random.default_rng(7)
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = 100.0
    pw = np.zeros((n_b, 2, K, 3, L + 1))
    rw = np.zeros((n_b, 2, K, L + 1))
    noise = rng.uniform(0.9, 1.1, (n_b, K))
    for j, scale in enumerate((1.0, 0.3)):
        rw[:, j, :, L] = 100.0 * scale * d * noise
        pw[:, j, :, 2, L] = 100.0 * scale * sc * noise
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = lines
        g['probe_fission_nuclides'] = 'U235 other'
        g['probe_n_labels'] = 3
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = np.ones((n_b, 2)).ravel()
        g['ray_neutron_energies'] = np.geomspace(1e3, 6e6, M)
        g['ray_weight'] = rw.ravel()
        g['ray_comb_weight'] = np.zeros((n_b, 2, M, L + 1)).ravel()
        g['ray_fission_weight'] = np.ones((n_b, 2)).ravel()
    ap = _read('ap.h5', 1.0)
    tables = ap.probe_importances(t, depth=L, rtol=0.01)
    assert set(tables) == {'U235', 'other'}
    E = 2.431e6 + np.linspace(-3e3, 3e3, 301)
    for name, imp in tables.items():
        assert imp.interpolation_error(n_points=20, energies=E) < 0.01
        assert np.all(np.diff(imp.energy) > 0)
        assert imp.mean.shape == imp.energy.shape == imp.std_dev.shape
    # the U235 bin is 1/0.3 of the other at every energy
    x = np.linspace(lines[0], lines[-1], 50)
    assert np.allclose(tables['other'](x) * (1 / 0.3), tables['U235'](x),
                       rtol=0.03, atol=1e-12)


def test_export_photon_importance(run_in_tmpdir):
    """The exported tables are those of probe_importances, their per-batch
    numerators give them back over I_F, and the fission fractions are the
    bins' shares of the probes' fission weight."""
    t = _resonant_target()
    K, L, n_b = 20, 2, 4
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, K)
    d, sc = _smooth_parts(t, lines)
    rng = np.random.default_rng(3)
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = rng.uniform(90.0, 110.0, n_b)[:, None]
    w[:, CLASS_DELAYED, 1:7] = rng.uniform(0.05, 0.2, (n_b, 6, L + 1))
    wt = np.zeros_like(w)
    wt[:, CLASS_FISSION, 0] = rng.uniform(4e-3, 6e-3, (n_b, L + 1))
    pw = np.zeros((n_b, 2, K, 2, L + 1))
    for j, scale in enumerate((1.0, 0.3)):
        noise = rng.uniform(0.9, 1.1, (n_b, K))
        pw[:, j, :, 0, L] = 100.0 * scale * d * noise
        pw[:, j, :, 1, L] = 100.0 * scale * sc * noise
    pf = np.column_stack([np.full(n_b, 30.0), np.full(n_b, 10.0)])
    _write('ap.h5', w, wt)
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = lines
        g['probe_fission_nuclides'] = 'U235 other'
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = pf.ravel()
    from uncertainties import ufloat
    _read('ap.h5', ufloat(1.02, 0.003)).export_photon_importance(
        'imp.h5', t, depth=L, rtol=0.01)
    with h5py.File('imp.h5', 'r') as f:
        assert f.attrs['keff'] == pytest.approx(1.02)
        assert f.attrs['keff_std_dev'] == pytest.approx(0.003)
    ap = _read('ap.h5', 1.02)
    ap.export_photon_importance('imp.h5', t, depth=L, rtol=0.01)
    tables = ap.probe_importances(t, depth=L, rtol=0.01)
    with h5py.File('imp.h5', 'r') as f:
        assert f.attrs['filetype'] == b'photon_importance'
        assert list(f.attrs['version']) == [1, 1]
        assert [n.decode() for n in f.attrs['nuclides']] == ['U235', 'other']
        assert f.attrs['depth'] == L
        assert f.attrs['keff'] == pytest.approx(1.02)
        assert 'keff_std_dev' not in f.attrs
        assert f.attrs['threshold'] == pytest.approx(t.threshold)
        i_f = f['fission_importance'][()]
        assert np.allclose(i_f, w[:, CLASS_FISSION].sum(axis=1)[:, L])
        i_d = f['delayed_importance'][()]
        assert i_d.shape == (n_b, 8)
        assert i_d.sum(axis=1).mean() / i_f.mean() == \
            pytest.approx(ap.beta_eff(depth=L).n)
        t_f = f['fission_lifetime'][()]
        assert t_f.mean() / (1.02 * i_f.mean()) == \
            pytest.approx(ap.generation_time(depth=L).n)
        for name, frac in (('U235', 0.75), ('other', 0.25)):
            g = f[f'nuclides/{name}']
            imp = tables[name]
            assert np.allclose(g['energy'][()], imp.energy)
            assert np.allclose(g['importance'][()], imp.mean)
            assert np.allclose(g['std_dev'][()], imp.std_dev)
            num = g['batch_numerator'][()]
            assert num.shape == (n_b, imp.energy.size)
            assert np.allclose(num.mean(axis=0) / i_f.mean(), imp.mean)
            assert g.attrs['fission_fraction'] == pytest.approx(frac)
            assert np.allclose(g['fission_weight'][()],
                               pf[:, 0 if name == 'U235' else 1])


def test_budget_and_trigger_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_probe_energies': [2.3e6, 3e6, 5e6],
             'root_fraction': 0.3,
             'photoneutron_probe_root_fraction': 0.2,
             'photoneutron_ray_root_fraction': 2.0,
             'photoneutron_probe_trigger': 0.01,
             'photoneutron_probe_trigger_floor': 0.1}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value
    for key, bad in (('root_fraction', 0.0),
                     ('photoneutron_ray_root_fraction', -1.0),
                     ('photoneutron_probe_trigger', 0.0),
                     ('photoneutron_probe_trigger_floor', 1.5)):
        with pytest.raises(ValueError):
            s.adjoint_populations = {'n_generation': 3, key: bad}


def test_probe_relative_error(run_in_tmpdir):
    """The trigger's quantity: each line's standard deviation over
    max(importance, floor * peak), with rays and all labels, per unit I_F."""
    L, n_b, K = 2, 4, 3
    w = np.zeros((n_b, 5, 9, L + 1))
    i_f = np.array([100.0, 110.0, 90.0, 100.0])
    w[:, CLASS_FISSION, 0, L] = i_f
    pw = np.zeros((n_b, 2, K, 3, L + 1))
    rw = np.zeros((n_b, 2, K, L + 1))
    x = np.array([[10.0, 1.0, 0.01], [12.0, 1.2, 0.02],
                  [8.0, 0.9, 0.00], [10.0, 0.9, 0.01]])
    rw[:, 0, :, L] = 0.5 * x
    pw[:, 0, :, 1, L] = 0.2 * x
    pw[:, 0, :, 2, L] = 0.3 * x
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = np.array([2.3e6, 3e6, 5e6])
        g['probe_fission_nuclides'] = 'U235 other'
        g['probe_n_labels'] = 3
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = np.ones((n_b, 2)).ravel()
        g['ray_neutron_energies'] = np.geomspace(1e3, 6e6, 3)
        g['ray_weight'] = rw.ravel()
        g['ray_comb_weight'] = np.zeros((n_b, 2, 3, L + 1)).ravel()
        g['ray_fission_weight'] = np.ones((n_b, 2)).ravel()
        g['probe_trigger'] = [0.01, 0.1]
    ap = _read('ap.h5', 1.0)
    assert ap.probe_trigger == (0.01, 0.1)
    err = ap.probe_relative_error('U235', floor=0.1)
    r = x.mean(axis=0) / i_f.mean()
    z = (x - np.outer(i_f, r)) / i_f.mean()
    s = z.std(axis=0, ddof=1) / np.sqrt(n_b)
    ref = np.maximum(r, 0.1 * r.max())
    assert np.allclose(err, s / ref)
    # the smallest line is held to a tenth of the peak, not its own value
    assert err[2] < s[2] / r[2]
    # an empty bin cannot meet a trigger
    assert np.all(np.isinf(ap.probe_relative_error('other')))


def test_ray_grid_settings_roundtrip(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_probe_energies': [2.3e6, 3e6, 5e6],
             'photoneutron_ray_comb_points': 6,
             'photoneutron_ray_refinement': 4}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_ray_comb_points': 1}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 3,
                                 'photoneutron_ray_refinement': 0}


def test_ray_lines_as_a_separate_part():
    """Rays on the probe lines given as a part of their own rebuild the same
    function as when they are added to the probes' direct part."""
    t = _resonant_target()
    K, n_b = 12, 3
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, K)
    d, sc = _smooth_parts(t, lines)
    rng = np.random.default_rng(3)
    ray = d[None, :] * rng.uniform(0.9, 1.1, (n_b, K))
    coh = 0.05 * d[None, :] * rng.uniform(0.9, 1.1, (n_b, K))
    scat = sc[None, :] * rng.uniform(0.9, 1.1, (n_b, K))
    f = np.array([1.0, 1.1, 0.9])
    one = openmc.ProbeImportance(lines, ray + coh, scat, f, t)
    two = openmc.ProbeImportance(lines, coh, scat, f, t, ray_lines=lines,
                                 ray_direct=ray)
    E = np.linspace(lines[0], lines[-1], 400)
    assert np.allclose(one.rebuilt(E), two.rebuilt(E), rtol=1e-12)
    assert one.fold([3e6, 7e6], [0.5, 0.2]).s == pytest.approx(
        two.fold([3e6, 7e6], [0.5, 0.2]).s, rel=1e-10)


def test_refined_ray_lines(run_in_tmpdir):
    """With the ray lines refined, the probe lines are every r-th ray line;
    the trigger's quantity is taken at every ray line, the probes' collided
    part interpolated per batch."""
    L, n_b, K, r, M = 2, 4, 3, 2, 3
    lines = np.array([2.3e6, 3e6, 5e6])
    rlines = np.array([2.3e6, 2.65e6, 3e6, 4e6, 5e6])
    w = np.zeros((n_b, 5, 9, L + 1))
    i_f = np.array([100.0, 110.0, 90.0, 100.0])
    w[:, CLASS_FISSION, 0, L] = i_f
    w[:, CLASS_FISSION, 0, 0] = 50.0
    rng = np.random.default_rng(5)
    pw = np.zeros((n_b, 2, K, 3, L + 1))
    pw[:, 0, :, 1, L] = rng.uniform(0.1, 0.2, (n_b, K))
    pw[:, 0, :, 2, L] = rng.uniform(1.0, 2.0, (n_b, K))
    rw = np.zeros((n_b, 2, rlines.size, L + 1))
    rw[:, 0, :, L] = rng.uniform(5.0, 6.0, (n_b, rlines.size))
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = lines
        g['probe_fission_nuclides'] = 'U235 other'
        g['probe_n_labels'] = 3
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = np.ones((n_b, 2)).ravel()
        g['ray_neutron_energies'] = np.geomspace(1e3, 6e6, M)
        g['ray_photon_energies'] = rlines
        g['ray_refinement'] = r
        g['ray_weight'] = rw.ravel()
        g['ray_comb_weight'] = np.ones((n_b, 2, M, L + 1)).ravel()
        g['ray_fission_weight'] = np.ones((n_b, 2)).ravel()
    ap = _read('ap.h5', 1.0)
    assert ap.ray_refinement == r and ap.ray_weight.shape[2] == rlines.size
    d, s = ap.probe_reactivity('U235', depth=L)
    assert d[1].n == pytest.approx(
        (rw[:, 0, 2, L].mean() + pw[:, 0, 1, 1, L].mean()) / i_f.mean())
    # trigger quantity at ray line 3 (between probe lines 1 and 2)
    c = pw[:, 0, :, 1, L] + pw[:, 0, :, 2, L]
    x = rw[:, 0, :, L] + np.column_stack(
        [c[:, 0], 0.5 * (c[:, 0] + c[:, 1]), c[:, 1], 0.5 * (c[:, 1] + c[:, 2]),
         c[:, 2]])
    rr = x.mean(0) / i_f.mean()
    z = (x - np.outer(i_f, rr)) / i_f.mean()
    sd = z.std(0, ddof=1) / np.sqrt(n_b)
    err = ap.probe_relative_error('U235', floor=0.1)
    assert np.allclose(err, sd / np.maximum(rr, 0.1 * rr.max()))
    # the comb importance: the trees' depth-L over depth-0 weight, per the
    # fission roots' (here 1 against I_F(L)/I_F(0))
    comb = ap.ray_comb_importance(depth=L)
    assert len(comb) == M
    assert comb[0].n == pytest.approx(50.0 / i_f.mean())


def test_fold_batches():
    """fold() is the mean of fold_batches() over the fission importance's,
    so a resample of the batches can be folded from the per-batch values."""
    t = _resonant_target()
    K, n_b = 12, 5
    lines = openmc.probe_line_energies(t.threshold, 12.6e6, K)
    d, sc = _smooth_parts(t, lines)
    rng = np.random.default_rng(11)
    f = rng.uniform(0.9, 1.1, n_b)
    imp = openmc.ProbeImportance(lines, d[None, :] * rng.uniform(0.9, 1.1, (n_b, K)),
                                 sc[None, :] * rng.uniform(0.9, 1.1, (n_b, K)), f, t)
    grid = np.linspace(t.threshold + 1.0, 12e6, 500)
    src = ([3e6, 7e6], [0.5, 0.2], (grid, np.full(grid.size, 1e-7)))
    num = imp.fold_batches(*src)
    assert num.shape == (n_b,)
    assert imp.fold(*src).n == pytest.approx(num.mean() / f.mean(), rel=1e-12)
    idx = np.array([0, 0, 3, 4, 2])
    sub = openmc.ProbeImportance(lines, imp._parts[0][4][idx], imp._parts[1][4][idx],
                                 f[idx], t)
    assert sub.fold(*src).n == pytest.approx(num[idx].mean() / f[idx].mean(), rel=1e-12)


def test_photoneutron_target_settings(run_in_tmpdir):
    s = openmc.Settings()
    value = {'n_generation': 5, 'photoneutrons': True,
             'photoneutron_targets': ['Be9', 'H2'],
             'photoneutron_probe_energies': [2.3e6, 3e6, 5e6]}
    s.adjoint_populations = value
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == value
    for bad in ([], 'Be9', ['Be9', 'Be9']):
        with pytest.raises((TypeError, ValueError)):
            s.adjoint_populations = {'n_generation': 3,
                                     'photoneutron_targets': bad}


def test_probe_reaction_settings(run_in_tmpdir):
    """Probed reactions are stored as labels, written as NUCLIDE:MT and read
    back as labels."""
    s = openmc.Settings()
    s.adjoint_populations = {
        'n_generation': 5, 'photoneutrons': True,
        'photoneutron_probe_energies': [2.3e6, 3e6, 5e6],
        'photoneutron_probe_reactions': ['Al27(n,gamma)', ('O16', 103),
                                         'Al27 (n,a)', 'Cd116:102']}
    labels = ['Al27(n,gamma)', 'O16(n,p)', 'Al27(n,a)', 'Cd116(n,gamma)']
    assert s.adjoint_populations['photoneutron_probe_reactions'] == labels
    s.export_to_xml()
    text = open('settings.xml').read()
    assert ('<photoneutron_probe_reactions>Al27:102 O16:103 Al27:107 '
            'Cd116:102</photoneutron_probe_reactions>') in text
    assert openmc.Settings.from_xml().adjoint_populations[
        'photoneutron_probe_reactions'] == labels
    assert openmc.probe_reaction('Al27(n,gamma)') == ('Al27', 102)
    assert openmc.probe_reaction(('Be9', '(n,2n)')) == ('Be9', 16)
    assert openmc.probe_reaction_label('Al27', 98) == 'Al27(MT=98)'
    # every label reads back, MTs without a '(n,x)' name included
    # ('heating' is MT 301), and so it reaches the XML
    import numpy as np
    for mt in (5, 98, 102, 301):
        label = openmc.probe_reaction_label('Al27', mt)
        assert openmc.probe_reaction(label) == ('Al27', mt)
    assert openmc.probe_reaction_label('Al27', 301) == 'Al27(MT=301)'
    assert openmc.probe_reaction(('Al27', np.int64(102))) == ('Al27', 102)
    s.adjoint_populations = {
        'n_generation': 3, 'photoneutron_probe_energies': [2.3e6, 3e6],
        'photoneutron_probe_reactions': [('Al27', 301), 'Al27:5']}
    s.export_to_xml()
    assert ('<photoneutron_probe_reactions>Al27:301 Al27:5'
            '</photoneutron_probe_reactions>') in open('settings.xml').read()
    for bad in ([], 'Al27(n,gamma)', ['Al27(n,gamma)', 'Al27:102'],
                ['Al27(n,foo)'], [('Al27',)], ['Al27']):
        with pytest.raises((TypeError, ValueError)):
            s.adjoint_populations = {'n_generation': 3,
                                     'photoneutron_probe_reactions': bad}


def test_probe_line_energies_several_thresholds():
    """One comb per threshold, merged: each target keeps lines spaced evenly
    in its own photoneutron lethargy."""
    thr = [1.6647e6, 2.2246e6]
    e = openmc.probe_line_energies(thr, 12.6e6, 9)
    assert np.all(np.diff(e) > 0)
    for t in thr:
        for c in openmc.probe_line_energies(t, 12.6e6, 9):
            assert np.isclose(e, c, rtol=1e-9).any()
    # the two combs share their top line
    assert e.size == 17


def _deuteron_target():
    """A smooth target with a higher threshold, like the deuteron."""
    thr = 2.2246e6
    e = np.unique(np.concatenate([np.linspace(1.0e6, 12.6e6, 300), [thr]]))
    sigma = np.where(e > thr,
                     2e-4 * np.sqrt(np.clip(e - thr, 0.0, None) / 1e6), 0.0)
    removal = 0.1 * (e / 2e6) ** -0.5 + sigma
    return openmc.PhotoneutronTarget(e, sigma, removal)


def _target_parts(target, E):
    """_smooth_parts above the target's threshold, zero below it."""
    d, s = np.zeros_like(E), np.zeros_like(E)
    above = E > target.threshold
    d[above], s[above] = _smooth_parts(target, E[above])
    return d, s


def test_probe_importance_two_targets():
    """Two photoneutron targets, each rebuilt with its own cross sections on
    the lines above its own threshold: the importance is their sum, exact
    for smooth factors; below the higher threshold only the lower target
    adds to it."""
    be, deut = _resonant_target(), _deuteron_target()
    targets = {'Be9': be, 'H2': deut}
    lines = openmc.probe_line_energies([be.threshold, deut.threshold],
                                       12.6e6, 30)
    n_b = 3
    direct, scattered = {}, {}
    for key, t in targets.items():
        d, s = _target_parts(t, lines)
        direct[key], scattered[key] = np.tile(d, (n_b, 1)), np.tile(s, (n_b, 1))
    imp = openmc.ProbeImportance(lines, direct, scattered, np.ones(n_b),
                                 targets, rtol=0.01)
    assert imp.target is be and imp.threshold == be.threshold
    E = np.concatenate([np.linspace(lines[0], lines[-1], 3000),
                        2.431e6 + np.linspace(-2e3, 2e3, 101)])
    # Exact between each target's lines (below its first line its scattered
    # part is a ramp to its threshold)
    first_d = lines[lines > deut.threshold][0]
    E = E[(E <= deut.threshold) | (E >= first_d)]
    ref = sum(np.add(*_target_parts(t, E)) for t in targets.values())
    assert np.allclose(imp.rebuilt(E), ref, rtol=1e-9)
    low = E <= deut.threshold
    assert np.allclose(imp.rebuilt(E[low]), np.add(*_target_parts(be, E[low])),
                       rtol=1e-9)
    assert imp.interpolation_error(n_points=20, energies=E) < 0.01
    # Every target needs two lines above its threshold
    few = lines[lines < deut.threshold + 1.2e3]     # one line above H2's
    with pytest.raises(ValueError, match='H2'):
        openmc.ProbeImportance(
            few, {k: v[:, :few.size] for k, v in direct.items()},
            {k: v[:, :few.size] for k, v in scattered.items()},
            np.ones(n_b), targets)


def test_probe_importance_by_target(run_in_tmpdir):
    """A file tallied by photoneutron target: probe_weight and ray_weight are
    the sums over the targets, a dict of targets rebuilds each with its own
    cross sections, a single target their sum, and the 'other' bin may be
    left out with a warning."""
    be, deut = _resonant_target(), _deuteron_target()
    lines = openmc.probe_line_energies([be.threshold, deut.threshold],
                                       12.6e6, 12)
    K, M, L, n_b, T = lines.size, 4, 2, 3, 3
    w = np.zeros((n_b, 5, 9, L + 1))
    w[:, CLASS_FISSION, 0] = 100.0
    pw = np.zeros((n_b, 1, K, T, 3, L + 1))
    rw = np.zeros((n_b, 1, K, T, L + 1))
    for t, target in enumerate((be, deut)):
        d, s = _target_parts(target, lines)
        rw[:, 0, :, t, L] = 100.0 * d
        pw[:, 0, :, t, 2, L] = 100.0 * s
    pw[:, 0, :, 2, 2, L] = 1e-3          # a little 'other'
    _write('ap.h5', w, np.zeros_like(w))
    with h5py.File('ap.h5', 'a') as f:
        g = f['adjoint_populations']
        g['probe_energies'] = lines
        g['probe_fission_nuclides'] = 'all'
        g['probe_targets'] = 'Be9 H2 other'
        g['probe_n_labels'] = 3
        g['probe_weight'] = pw.ravel()
        g['probe_fission_weight'] = np.ones((n_b, 1)).ravel()
        g['ray_neutron_energies'] = np.geomspace(1e3, 6e6, M)
        g['ray_weight'] = rw.ravel()
        g['ray_comb_weight'] = np.zeros((n_b, 1, M, L + 1)).ravel()
        g['ray_fission_weight'] = np.ones((n_b, 1)).ravel()
    ap = _read('ap.h5', 1.0)
    assert ap.probe_targets == ['Be9', 'H2', 'other']
    assert np.allclose(ap.probe_weight, pw.sum(axis=3))
    assert np.allclose(ap.ray_weight, rw.sum(axis=3))
    with pytest.warns(UserWarning, match="'other'"):
        imp = ap.probe_importance({'Be9': be, 'H2': deut}, depth=L)
    E = np.linspace(lines[0], lines[-1], 500)
    first_d = lines[lines > deut.threshold][0]
    E = E[(E <= deut.threshold) | (E >= first_d)]
    ref = sum(np.add(*_target_parts(t, E)) for t in (be, deut))
    assert np.allclose(imp.rebuilt(E), ref, rtol=1e-9)
    # A single target takes the sum of the bins
    single = ap.probe_importance(be, depth=L)
    assert single.target is be
    with pytest.raises(ValueError, match='No medium'):
        ap.probe_importance({'Be9': be}, depth=L)
    with pytest.raises(ValueError, match='No photoneutron target bin'):
        ap.probe_importance({'Be9': be, 'H2': deut, 'C13': be}, depth=L)
