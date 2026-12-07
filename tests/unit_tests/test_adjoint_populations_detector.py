"""Detector trees of the adjoint side populations: depth-0 trees grown from
the roots, scoring detector tallies binned by AdjointRootFilter."""

import json
import shutil

import h5py
import numpy as np
import openmc
import pytest
from uncertainties import ufloat

from tests.regression_tests import config


def run_kwargs(**kwargs):
    if config['mpi']:
        kwargs['mpi_args'] = [config['mpiexec'], '-n', config['mpi_np']]
    return kwargs


def detector_model(photoneutrons=False):
    """A U235 sphere in a water (or heavy-water) reflector, whose outer shell
    is the detector. Returns the model, the detector tally and the analog
    tally of the same detector."""
    openmc.reset_auto_ids()
    model = openmc.Model()
    fuel = openmc.Material()
    fuel.add_nuclide('U235', 1.0)
    fuel.set_density('g/cm3', 18.0)
    water = openmc.Material()
    water.add_nuclide('H2' if photoneutrons else 'H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.set_density('g/cm3', 1.1 if photoneutrons else 1.0)
    model.materials = openmc.Materials([fuel, water])

    r_det = 14.0 if photoneutrons else 10.0
    core = openmc.Sphere(r=6.0)
    inner = openmc.Sphere(r=r_det)
    outer = openmc.Sphere(r=r_det + 2.0, boundary_type='vacuum')
    detector = openmc.Cell(fill=water, region=+inner & -outer)
    model.geometry = openmc.Geometry([
        openmc.Cell(fill=fuel, region=-core),
        openmc.Cell(fill=water, region=+core & -inner),
        detector,
    ])

    model.settings.particles = 2000
    model.settings.batches = 25 if not photoneutrons else 12
    model.settings.inactive = 5 if not photoneutrons else 2
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point())

    # Origins binned in the two halves of the core
    mesh = openmc.RegularMesh()
    mesh.lower_left = (-6.0, -6.0, -6.0)
    mesh.upper_right = (6.0, 6.0, 6.0)
    mesh.dimension = (2, 1, 1)
    det = openmc.Tally(name='detector')
    det.filters = [openmc.CellFilter([detector]),
                   openmc.AdjointRootFilter(None if photoneutrons else mesh)]
    det.scores = ['flux']
    analog = openmc.Tally(name='analog')
    analog.filters = [openmc.CellFilter([detector])]
    analog.scores = ['flux']
    model.tallies = [det, analog]

    adjoint_populations = {'n_generation': 1, 'root_fraction': 0.5,
                           'detector_tallies': [det]}
    if photoneutrons:
        model.settings.photon_transport = True
        model.settings.photonuclear_physics = True
        adjoint_populations.update({
            'photoneutrons': True,
            'photoneutron_probe_energies': [2.4e6, 2.8e6, 3.2e6],
            'photoneutron_ray_comb_points': 3,
            'photoneutron_ray_probe_check': True,
            'photoneutron_probe_fraction': 20.0,
            'photoneutron_probe_root_fraction': 1.0,
            'photoneutron_ray_root_fraction': 1.0,
        })
        model.tallies = [det]
    model.settings.adjoint_populations = adjoint_populations
    return model, det, analog


def test_settings_roundtrip(run_in_tmpdir):
    tally = openmc.Tally(tally_id=7)
    s = openmc.Settings()
    s.adjoint_populations = {'n_generation': 2,
                             'detector_tallies': [tally, 9],
                             'photoneutron_ray_detector_comb_points': 20,
                             'photoneutron_ray_detector_trees': 4,
                             'photoneutron_ray_comb_check': False}
    assert s.adjoint_populations['detector_tallies'] == [7, 9]
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations == \
        s.adjoint_populations

    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 2, 'detector_tallies': []}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'photoneutron_ray_detector_comb_points': 1}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'photoneutron_ray_detector_trees': 0}
    with pytest.raises(ValueError):
        s.adjoint_populations = {'n_generation': 2,
                                 'detector_tallies': [3, 3]}


def test_detector_tallies_edited_in_place(run_in_tmpdir):
    # the guide's pattern: the getter's dict edited in place, past the
    # setter, holds a Tally; the XML must name its ID
    tally = openmc.Tally(tally_id=12)
    s = openmc.Settings()
    s.adjoint_populations = {'n_generation': 2}
    pops = s.adjoint_populations
    pops['detector_tallies'] = [tally]
    s.export_to_xml()
    assert openmc.Settings.from_xml().adjoint_populations[
        'detector_tallies'] == [12]
    pops['detector_tallies'] = [tally, 12]
    with pytest.raises(ValueError, match='each once'):
        s.export_to_xml()


def test_filter_roundtrip(run_in_tmpdir):
    mesh = openmc.RegularMesh(mesh_id=4)
    mesh.lower_left = (-1.0, -1.0, -1.0)
    mesh.upper_right = (1.0, 1.0, 1.0)
    mesh.dimension = (2, 2, 1)
    with_mesh = openmc.Tally(tally_id=1)
    with_mesh.filters = [openmc.AdjointRootFilter(mesh, filter_id=11)]
    with_mesh.scores = ['flux']
    without = openmc.Tally(tally_id=2)
    without.filters = [openmc.AdjointRootFilter(filter_id=12)]
    without.scores = ['flux']
    openmc.Tallies([with_mesh, without]).export_to_xml()

    tallies = openmc.Tallies.from_xml()
    f1, f2 = tallies[0].filters[0], tallies[1].filters[0]
    assert isinstance(f1, openmc.AdjointRootFilter)
    assert f1.mesh.id == 4 and f1.bins == [4]
    assert f2.mesh is None and f2.bins == []
    with pytest.raises(ValueError):
        f1.num_bins


def test_detector_trees_match_analog(run_in_tmpdir):
    """Each neutron history of the driver ends at fission, so its tally of
    the detector is the non-multiplying response to one generation's fission
    neutrons. The detector trees' responses per unit source, prompt and per
    delayed group, folded with the generation's source weights, must
    estimate the same."""
    model, det, analog = detector_model()
    sp_path = model.run(**run_kwargs())

    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='detector')
        a = sp.get_tally(name='analog')
        pops = sp.adjoint_populations
        n_cat = pops.detector_categories[3]
        assert tally.filters[1].num_bins == 2 * n_cat
        g = tally.mean.reshape(n_cat, 2)
        sg = tally.std_dev.reshape(n_cat, 2)
        source = pops.detector_source.mean(axis=0)
        assert pops.n_detector_histories > 0

    # Prompt and the six U235 delayed groups respond; nothing else has a
    # source
    assert np.all(g[:7] > 0.0)
    assert np.all(source[:7] > 0.0)
    assert np.all(g[7:] == 0.0) and np.all(source[7:] == 0.0)

    n = model.settings.particles
    folded = (g * source).sum() / n
    sigma = np.hypot(np.sqrt(((sg * source) ** 2).sum()) / n,
                     a.std_dev.ravel()[0])
    assert abs(folded - a.mean.ravel()[0]) < 4.0 * sigma


@pytest.mark.parametrize('detector_comb', [
    {},
    {'photoneutron_ray_detector_comb_points': 6,
     'photoneutron_ray_detector_trees': 3},
    {'photoneutron_ray_detector_trees': 2},
])
def test_ray_trees_match_probe_trees(detector_comb, run_in_tmpdir):
    """With the ray check on, the probes' uncollided photoneutrons grow
    detector trees as well; per line, their response must agree with the
    rays', whose shared trees are spread over the lines by their factors,
    also when the detector trees have a comb of their own or several trees
    per ray root."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations.update(detector_comb)
    sp_path = model.run(**run_kwargs())

    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='detector')
        m = tally.mean.ravel()
        sd = tally.std_dev.ravel()
        pops = sp.adjoint_populations
        off_pn, off_probe, off_ray, n_cat = pops.detector_categories
        runtime = sp.runtime
        comb = pops.ray_neutron_energies
        det_comb = pops.ray_detector_neutron_energies
        n_trees = pops.ray_detector_trees

    # The two-comb checks of the importance and the reading: one entry per
    # ray line with photoneutrons, a finite difference and sigma
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        response = pops.detector_response(sp.get_tally(name='detector'))
        checks = [pops.comb_check(), response.comb_check()]
        lines = pops.ray_photon_energies
    for check in checks:
        assert len(check['energy']) > 0
        assert set(check['energy']) <= set(lines)
        assert all(np.isfinite(d.n) and d.s > 0 for d in check['difference'])
        for d, e in zip(check['difference'], check['error']):
            assert e.n == pytest.approx(d.n / 3.0)
        # a line's comb error is tolerated up to its Monte Carlo error
        assert np.all(check['mc'] > 0.0)
        np.testing.assert_array_equal(check['tolerance'],
                                      np.fmax(0.01, check['mc']))
        for v, x, a in zip(check['verdict'], check['error'],
                           check['tolerance']):
            assert v != 'FAIL' or abs(x.n) > a

    # The exports carry each bin's comb error, interpolated from its check's
    # ray lines onto the table's grid
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        response = pops.detector_response(sp.get_tally(name='detector'))
        response.export_photon_importance('comb_det.h5', model.materials[1])
        pops.export_photon_importance('comb_imp.h5', model.materials[1])
        for path, source in (('comb_imp.h5', pops), ('comb_det.h5', response)):
            with h5py.File(path, 'r') as f:
                assert len(f['nuclides']) > 0
                for name, g in f['nuclides'].items():
                    check = source.comb_check(nuclide=name)
                    err = np.array([e.n for e in check['error']])
                    ok = np.isfinite(err)
                    np.testing.assert_allclose(
                        g['comb_error'][()],
                        np.interp(g['energy'][()], check['energy'][ok],
                                  err[ok]))
                    err_sd = np.array([e.s for e in check['error']])
                    ok &= np.isfinite(err_sd)
                    np.testing.assert_allclose(
                        g['comb_error_std_dev'][()],
                        np.interp(g['energy'][()], check['energy'][ok],
                                  err_sd[ok]))

    points = detector_comb.get('photoneutron_ray_detector_comb_points')
    assert n_trees == detector_comb.get('photoneutron_ray_detector_trees', 1)
    if points:
        # with the comb check, rounded up to an odd number
        assert len(det_comb) == points + (points % 2 == 0)
    elif n_trees > 1:
        np.testing.assert_array_equal(det_comb, comb)
    else:
        assert det_comb is None

    # Each part of the side populations is timed, within their total
    parts = ['shadow trees', 'probe lines', 'ray lines', 'detector trees']
    assert all(runtime[p] > 0.0 for p in parts)
    assert sum(runtime[p] for p in parts) <= runtime['adjoint side populations']
    assert tally.filters[1].num_bins == n_cat
    for k in range(3):
        probe = off_probe + 3 * k
        ray = off_ray + k
        assert m[ray] > 0.0 and m[probe] > 0.0
        assert abs(m[probe] - m[ray]) < 4.0 * np.hypot(sd[probe], sd[ray])


def test_restart(run_in_tmpdir):
    """A restarted run continues the detector tallies and source sums."""
    model, det, _ = detector_model()
    model.settings.batches = 10
    model.settings.statepoint = {'batches': [8, 10]}
    model.run(threads=1, **run_kwargs())
    shutil.move('statepoint.10.h5', 'uninterrupted.h5')
    model.run(restart_file='statepoint.08.h5', threads=1, **run_kwargs())

    results = []
    for path in ('uninterrupted.h5', 'statepoint.10.h5'):
        with openmc.StatePoint(path) as sp:
            pops = sp.adjoint_populations
            results.append((sp.get_tally(name='detector').mean,
                            pops.detector_source,
                            pops.detector_batch_values[det.id]))
    for before, after in zip(*results):
        np.testing.assert_array_equal(before, after)


def test_filter_needs_detector_tally(run_in_tmpdir):
    model, det, _ = detector_model()
    model.settings.adjoint_populations = {'n_generation': 1}
    with pytest.raises(RuntimeError, match='not a detector tally'):
        model.run()


def test_detector_tally_needs_filter(run_in_tmpdir):
    model, det, _ = detector_model()
    det.filters = det.filters[:1]
    with pytest.raises(RuntimeError, match='needs an adjoint root filter'):
        model.run()


def test_detector_tallies_share_mesh(run_in_tmpdir):
    model, det, analog = detector_model()
    other = openmc.Tally(name='other')
    other.filters = [openmc.AdjointRootFilter()]
    other.scores = ['flux']
    model.tallies.append(other)
    model.settings.adjoint_populations = {
        **model.settings.adjoint_populations,
        'detector_tallies': [det, other]}
    with pytest.raises(RuntimeError, match='same mesh'):
        model.run()


def radial_weight_windows(radius, n, decay):
    """Weight windows on a cube of n^3 elements whose lower bounds fall as
    exp(-r / decay): importance grows towards the detector shell."""
    mesh = openmc.RegularMesh()
    mesh.lower_left = (-radius,) * 3
    mesh.upper_right = (radius,) * 3
    mesh.dimension = (n,) * 3
    half = radius / n
    c = np.linspace(-radius + half, radius - half, n)
    x, y, z = np.meshgrid(c, c, c, indexing='ij')
    r = np.minimum(np.sqrt(x**2 + y**2 + z**2), radius - half)
    lower = (0.5 * np.exp(-r / decay)).transpose(2, 1, 0).ravel()
    return openmc.WeightWindows(mesh, lower_ww_bounds=lower,
                                upper_bound_ratio=5.0,
                                energy_bounds=[0.0, 2.0e7],
                                particle_type='neutron')


def test_weight_windows_act_in_detector_trees_only(run_in_tmpdir):
    """Weight windows act only in the detector trees: the driver and the
    kinetics trees, and every result they make, are the same to the bit with
    and without them, while the detector trees are split and stay
    unbiased."""
    results = {}
    for weight_windows_on in (False, True):
        model, det, analog = detector_model()
        if weight_windows_on:
            model.settings.weight_windows = radial_weight_windows(12.0, 6, 6.0)
            model.settings.weight_windows_on = True
        sp_path = model.run(threads=1, **run_kwargs())
        with openmc.StatePoint(sp_path) as sp:
            tally = sp.get_tally(name='detector')
            pops = sp.adjoint_populations
            n_cat = pops.detector_categories[3]
            results[weight_windows_on] = dict(
                keff=sp.keff.nominal_value,
                analog=sp.get_tally(name='analog').mean.copy(),
                analog_sd=sp.get_tally(name='analog').std_dev.copy(),
                weight=pops.weight.copy(),
                source=pops.detector_source.copy(),
                g=tally.mean.reshape(n_cat, 2).copy(),
                sg=tally.std_dev.reshape(n_cat, 2).copy(),
                histories=pops.n_detector_histories,
            )

    off, on = results[False], results[True]
    assert on['keff'] == off['keff']
    np.testing.assert_array_equal(on['analog'], off['analog'])
    np.testing.assert_array_equal(on['weight'], off['weight'])
    np.testing.assert_array_equal(on['source'], off['source'])
    assert on['histories'] > off['histories']

    n = 2000
    s = on['source'].mean(axis=0)
    folded = (on['g'] * s).sum() / n
    sigma = np.hypot(np.sqrt(((on['sg'] * s) ** 2).sum()) / n,
                     on['analog_sd'].ravel()[0])
    assert abs(folded - on['analog'].ravel()[0]) < 4.0 * sigma


def test_weight_windows_need_detector_tallies(run_in_tmpdir):
    model, det, analog = detector_model()
    model.tallies = [analog]
    model.settings.adjoint_populations = {'n_generation': 1}
    model.settings.weight_windows = radial_weight_windows(12.0, 6, 6.0)
    model.settings.weight_windows_on = True
    with pytest.raises(RuntimeError, match='needs\\s+.detector_tallies'):
        model.run()


@pytest.mark.parametrize('generations', [1, 2])
def test_detector_response_signal(generations, run_in_tmpdir):
    """The per-batch record of a detector tally gives back its means, and
    the steady-state signal by category, summed, estimates the analog
    tally, also with several generations per batch."""
    model, det, analog = detector_model()
    model.settings.generations_per_batch = generations
    sp_path = model.run(**run_kwargs())

    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='detector')
        a = sp.get_tally(name='analog')
        response = sp.adjoint_populations.detector_response(tally, 'flux')
        n_cat = sp.adjoint_populations.detector_categories[3]
        mean = tally.mean.reshape(n_cat, 2)

    np.testing.assert_allclose(response.values.mean(axis=0), mean,
                               rtol=1e-10, atol=1e-14)
    assert response.prompt[0].n == pytest.approx(mean[0, 0], rel=1e-10)
    assert response.delayed(2)[1].n == pytest.approx(mean[2, 1], rel=1e-10)

    signal = response.signal()
    assert set(signal) == {'prompt', 'total'} | {f'delayed {g}'
                                                 for g in range(1, 7)}
    assert signal['prompt'].n > 0.9 * signal['total'].n
    total = signal['total']
    sigma = np.hypot(total.s, a.std_dev.ravel()[0])
    assert abs(total.n - a.mean.ravel()[0]) < 4.0 * sigma


def test_photon_importance_at_lines(run_in_tmpdir):
    """The detector response rebuilt between the lines equals, at a ray
    line, the rays' uncollided part plus the probes' collided parts there,
    and its fold keeps batch statistics."""
    model, det, _ = detector_model(photoneutrons=True)
    sp_path = model.run(**run_kwargs())
    heavy_water = model.materials[1]

    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        tally = sp.get_tally(name='detector')
        response = pops.detector_response(tally)
        off_pn, off_probe, off_ray, n_cat = pops.detector_categories

    importance = response.photon_importance(heavy_water)
    for k, e in enumerate(pops.probe_energies):
        expected = (response.values[:, off_ray + k, 0] +
                    response.values[:, off_probe + 3 * k + 1, 0] +
                    response.values[:, off_probe + 3 * k + 2, 0]).mean()
        folded = importance.fold([e], [1.0])
        assert folded.n == pytest.approx(expected, rel=1e-9)
        assert folded.s > 0.0

    # The export: per bin, the origin-mixed response on its grid, which
    # sums over the bins to the direct response per photon at a fission
    response.export_photon_importance('direct.h5', heavy_water)
    with h5py.File('direct.h5', 'r') as f:
        assert f.attrs['filetype'] == b'photon_importance'
        assert f.attrs['source'] == b'detector_response'
        names = [n.decode() for n in f.attrs['nuclides']]
        np.testing.assert_array_equal(f['fission_importance'][()],
                                      np.ones(response.n_batches))
        np.testing.assert_allclose(f['fission_reading'][()],
                                   response._fission_reading_batches())
        assert f.attrs['fission_neutrons_per_fission'] == pytest.approx(
            pops.fission_neutrons_per_fission)
        tables = {n: (f[f'nuclides/{n}/energy'][()],
                      f[f'nuclides/{n}/batch_numerator'][()],
                      f[f'nuclides/{n}/importance'][()],
                      f[f'nuclides/{n}/fission_weight'][()],
                      f[f'nuclides/{n}/'].attrs['fission_fraction'])
                  for n in names}
    w = response.fission_weights()
    for j, n in enumerate(pops.probe_fission_nuclides):
        if n not in tables:
            assert not w[j].any()
            continue
        energy, num, mean, fw, frac = tables[n]
        assert frac == pytest.approx(w[j].sum())
        np.testing.assert_allclose(num.mean(axis=0), mean)
        np.testing.assert_array_equal(fw, pops.probe_fission_weight[:, j])
        # at its grid points, the response to one photon of a bin's
        # fission, mixed over the origins
        for i in range(0, energy.size, max(1, energy.size // 5)):
            exact = sum(
                w[j, o] * response.photon_importance(
                    heavy_water, nuclide=n, origin=o).fold_batches(
                        [energy[i]], [1.0])
                for o in range(response.n_origins) if w[j, o] > 0.0)
            np.testing.assert_allclose(num[:, i], exact, rtol=1e-9)
    # with one bin, the tables are the direct response per photon
    if len(names) == 1:
        energy = tables[names[0]][0][::5]
        _, exact = openmc.adjoint_populations._detector_direct_batches(
            response, heavy_water, energy, None)
        np.testing.assert_allclose(
            tables[names[0]][1][:, ::5], exact.T, rtol=1e-9)


def test_restart_with_rays(run_in_tmpdir):
    """A restarted run with ray probes, a detector comb and several
    detector trees per ray root continues the tallies and the sums."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations.update({
        'photoneutron_ray_detector_comb_points': 6,
        'photoneutron_ray_detector_trees': 2})
    model.settings.batches = 6
    model.settings.statepoint = {'batches': [4, 6]}
    model.run(threads=1, **run_kwargs())
    shutil.move('statepoint.6.h5', 'uninterrupted.h5')
    model.run(restart_file='statepoint.4.h5', threads=1, **run_kwargs())

    results = []
    for path in ('uninterrupted.h5', 'statepoint.6.h5'):
        with openmc.StatePoint(path) as sp:
            pops = sp.adjoint_populations
            results.append((sp.get_tally(name='detector').mean,
                            pops.detector_source,
                            pops.detector_batch_values[det.id],
                            pops.ray_detector_neutron_energies))
    for before, after in zip(*results):
        np.testing.assert_array_equal(before, after)

    # the other comb-check setting is named, not a size mismatch
    model.settings.adjoint_populations['photoneutron_ray_comb_check'] = False
    with pytest.raises(RuntimeError, match='photoneutron_ray_comb_check on'):
        model.run(restart_file='statepoint.4.h5', threads=1, **run_kwargs())


def test_detector_response_bins(run_in_tmpdir):
    """Selecting bins of a detector tally's other filters: the parts of a
    split filter add up to the whole, and a mask selects like indices."""
    model, det, analog = detector_model()
    det.filters.insert(1, openmc.EnergyFilter([0.0, 0.625, 20.0e6]))
    analog.filters.append(openmc.EnergyFilter([0.0, 0.625, 20.0e6]))
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='detector')
        plain = sp.get_tally(name='analog')
        pops = sp.adjoint_populations
        assert pops.keff_std_dev == pytest.approx(sp.keff.s)

        # every energy bin, labeled, and its ordinary-tally reading
        each = list(pops.detector_responses(tally))
        assert [r.labels for r in each] == [
            {'EnergyFilter': [0.0, 0.625]},
            {'EnergyFilter': [0.625, 20.0e6]}]
        np.testing.assert_allclose(sum(r.values for r in each),
                                   pops.detector_response(tally).values)
        for i, r in enumerate(each):
            reading = r.fission_reading(plain)
            assert reading.n == pytest.approx(plain.mean.ravel()[i])
            assert reading.s == pytest.approx(plain.std_dev.ravel()[i])
        whole = pops.detector_response(tally).fission_reading(plain)
        assert whole.n == pytest.approx(plain.mean.sum())
        # bins scored by the same histories: the sd is the upper bound
        assert whole.s == pytest.approx(plain.std_dev.sum())
        with pytest.raises(ValueError, match='no score'):
            each[0].fission_reading(plain, score='absorption')
        with pytest.raises(ValueError, match='no nuclide'):
            each[0].fission_reading(plain, nuclide='U235')
        # by index, and for a response built without its score and nuclide
        # the tally's only ones
        assert each[0].fission_reading(plain, score=0, nuclide=0).n == \
            pytest.approx(each[0].fission_reading(plain).n)
        bare = openmc.DetectorResponse(each[0].values, pops,
                                       selection=each[0].selection)
        assert bare.fission_reading(plain).n == pytest.approx(
            each[0].fission_reading(plain).n)
        # a flag is no index; and a response that does not know its score
        # is told to give one when the tally has several
        with pytest.raises(TypeError, match='not True'):
            each[0].fission_reading(plain, score=True)
        import types
        several = types.SimpleNamespace(id=99, scores=['fission', 'absorption'],
                                        nuclides=['total'])
        with pytest.raises(ValueError, match='several scores .* give score='):
            bare.fission_reading(several)
        plain.filters = [plain.filters[0],
                         openmc.EnergyFilter([0.0, 1.0, 20.0e6])]
        with pytest.raises(ValueError):
            each[0].fission_reading(plain)

        whole = pops.detector_response(tally).values
        thermal = pops.detector_response(
            tally, bins={openmc.EnergyFilter: 0}).values
        fast = pops.detector_response(
            tally, bins={tally.filters[1].id: [1]}).values
        masked = pops.detector_response(
            tally, bins={tally.filters[1]: np.array([True, False])}).values
        assert np.allclose(thermal + fast, whole)
        assert np.array_equal(masked, thermal)
        assert thermal.sum() > 0.0 and fast.sum() > 0.0
        with pytest.raises(ValueError):
            pops.detector_response(tally, bins={openmc.AdjointRootFilter: 0})
        with pytest.raises(ValueError):
            pops.detector_response(tally, bins={openmc.MeshFilter: 0})


def test_shared_root_filters_export_silently(run_in_tmpdir):
    """Equal filters of different tallies are merged on export without an ID
    warning."""
    import warnings
    tallies = []
    for name in ('a', 'b'):
        t = openmc.Tally(name=name)
        t.filters = [openmc.AdjointRootFilter()]
        t.scores = ['flux']
        tallies.append(t)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        openmc.Tallies(tallies).export_to_xml()
    assert tallies[0].filters[0].id == tallies[1].filters[0].id


def test_detector_weight_windows(run_in_tmpdir):
    """FW-CADIS weight windows for the detector trees from one call: the
    model is left as it was, the windows fall towards the detector, and the
    detector trees played in them stay unbiased."""
    model, det, analog = detector_model()
    mesh = openmc.RegularMesh()
    mesh.lower_left = (-12.0,) * 3
    mesh.upper_right = (12.0,) * 3
    mesh.dimension = (6, 6, 6)
    wws = model.detector_weight_windows(
        mesh, groups=[0.0, 0.625, 2.0e7],
        mgxs_kwargs={'particles': 500, 'batches': 20, 'inactive': 10},
        particles=200, batches=20, inactive=10, cwd='rr', **run_kwargs())

    assert model.settings.run_mode == 'eigenvalue'
    assert model.settings.energy_mode != 'multi-group'
    assert model.settings.create_fission_neutrons is not False
    assert not model.settings.weight_windows
    assert len(wws) == 1 and wws[0].particle_type == 'neutron'
    lower = wws[0].lower_ww_bounds[..., 0]
    # Windows are set wherever the mesh element lies in the geometry
    c = np.linspace(-10.0, 10.0, 6)
    x, y, z = np.meshgrid(c, c, c, indexing='ij')
    inside = x**2 + y**2 + z**2 < 10.0**2
    assert np.all(lower[inside] > 0.0)
    # Lowest at the detector shell, highest in the core
    assert lower[0, 3, 3] < lower[2, 3, 3] and lower[5, 3, 3] < lower[3, 3, 3]

    model.settings.weight_windows = wws
    model.settings.weight_windows_on = True
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        tally = sp.get_tally(name='detector')
        pops = sp.adjoint_populations
        n_cat = pops.detector_categories[3]
        g = tally.mean.reshape(n_cat, 2)
        sg = tally.std_dev.reshape(n_cat, 2)
        source = pops.detector_source.mean(axis=0)
        a = sp.get_tally(name='analog')
        a_mean, a_sd = a.mean.ravel()[0], a.std_dev.ravel()[0]
    n = model.settings.particles
    folded = (g * source).sum() / n
    sigma = np.hypot(np.sqrt(((sg * source) ** 2).sum()) / n, a_sd)
    assert abs(folded - a_mean) < 4.0 * sigma


def test_photon_importance_by_target(run_in_tmpdir):
    """With the photoneutrons tallied by target, the probe and ray detector
    categories carry the target too, and the detector response rebuilt per
    target matches the single-target one where only the deuteron makes
    photoneutrons (below the oxygen thresholds)."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations['photoneutron_targets'] = ['H2']
    sp_path = model.run(**run_kwargs())
    heavy_water = model.materials[1]

    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        tally = sp.get_tally(name='detector')
        response = pops.detector_response(tally)
        off_pn, off_probe, off_ray, n_cat = pops.detector_categories
    assert pops.probe_targets == ['H2', 'other']
    K, KR, T = len(pops.probe_energies), len(pops.ray_photon_energies), 2
    assert off_ray - off_probe == K * T * 3
    off_coarse = pops.detector_coarse_offset
    assert off_coarse - off_ray == KR * T
    assert n_cat - off_coarse == KR * T

    by_target = response.photon_importance({'H2': heavy_water})
    single = response.photon_importance(heavy_water)
    for e in pops.probe_energies:
        assert by_target.fold([e], [1.0]).n == pytest.approx(
            single.fold([e], [1.0]).n, rel=1e-9)


def test_probe_reactions_grow_detector_trees(run_in_tmpdir):
    """A probed reaction's bin has probe and ray detector categories of its
    own after the fissioning-nuclide bin's, whose source weight is the
    reaction's weight, and the detector response to a photon born at its
    sites is rebuilt from them."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations['photoneutron_probe_reactions'] = \
        ['H2(n,gamma)']
    sp_path = model.run(**run_kwargs())
    heavy_water = model.materials[1]

    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        tally = sp.get_tally(name='detector')
        response = pops.detector_response(tally)
        off_pn, off_probe, off_ray, n_cat = pops.detector_categories
    K, KR = len(pops.probe_energies), len(pops.ray_photon_energies)
    assert off_ray - off_probe == 2 * K * 3
    off_coarse = pops.detector_coarse_offset
    assert off_coarse - off_ray == 2 * KR
    assert n_cat - off_coarse == 2 * KR

    # Every line of a bin is emitted with the bin's weight: the fission
    # bin's with its fission weight, the reaction's with its reaction weight
    source = pops.detector_source[:, :, 0]
    fission = source[:, off_probe]
    reaction = source[:, off_probe + K * 3]
    assert np.all(reaction > 0.0)
    np.testing.assert_allclose(
        reaction / fission,
        pops.probe_reaction_weight[:, 0] / pops.probe_fission_weight[:, 0],
        rtol=1e-9)
    np.testing.assert_allclose(source[:, off_ray + KR], reaction, rtol=1e-12)

    importance = response.photon_importance(heavy_water,
                                            nuclide='H2(n,gamma)')
    assert importance.name == 'H2(n,gamma)'
    for k, e in enumerate(pops.probe_energies):
        expected = (response.values[:, off_ray + KR + k, 0] +
                    response.values[:, off_probe + 3 * (K + k) + 1, 0] +
                    response.values[:, off_probe + 3 * (K + k) + 2, 0]).mean()
        assert importance.fold([e], [1.0]).n == pytest.approx(expected,
                                                               rel=1e-9)


def test_direct_share(run_in_tmpdir):
    """The direct share after shutdown from the critical run: D from the
    detector trees, the photon's worth from the probes, r from the trees'
    fission neutrons, F = I r k_s / (1 - k_s), share D / (D + F)."""
    from uncertainties import ufloat
    model, det, _ = detector_model(photoneutrons=True)
    sp_path = model.run(**run_kwargs())
    heavy_water = model.materials[1]
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        response = pops.detector_response(sp.get_tally(name='detector'))

    assert response.populations is pops
    w = response.fission_weights()
    assert w.shape == (len(pops.probe_fission_nuclides), response.n_origins)
    assert w.sum() == pytest.approx(1.0)

    # r is the trees' prompt and delayed signal
    signal = response.signal()
    fission = sum(v for k, v in signal.items()
                  if k not in ('photoneutrons', 'total'))
    assert response.fission_reading().n == pytest.approx(fission.n)

    energies = pops.probe_energies[[0, -1]]
    k_s = 0.9
    res = response.direct_share(heavy_water, k_s, energies=energies)
    assert np.array_equal(res['energy'], energies)
    # the comb's estimated errors are in the sds: one variable for D and
    # one for I, moving the share by s (1 - s) times their difference
    bare = response.direct_share(heavy_water, k_s, energies=energies,
                                 comb=False)
    assert not bare['comb_error_direct'].any()
    assert not bare['comb_error_worth'].any()
    ed, ei = res['comb_error_direct'], res['comb_error_worth']
    assert pops.ray_comb_check and (ed.any() or ei.any())
    for q, rel in (('direct', ed), ('worth', ei), ('descendants', ei)):
        for a, b, e in zip(res[q], bare[q], rel):
            assert a.n == b.n
            assert a.s ** 2 == pytest.approx(b.s ** 2 + (b.n * e) ** 2,
                                             rel=1e-9)
    for a, b, e1, e2 in zip(res['share'], bare['share'], ed, ei):
        g = b.n * (1.0 - b.n)
        assert a.n == b.n
        assert a.s ** 2 == pytest.approx(
            b.s ** 2 + g ** 2 * (e1 ** 2 + e2 ** 2), rel=1e-9)
    nu = pops.fission_neutrons_per_fission
    # U235 gives about 2.4 neutrons per fission
    assert 2.2 < nu < 2.7
    r = response.fission_reading().n
    worth = pops.photon_worth(heavy_water, energies)
    for i, E in enumerate(energies):
        # one bin and one origin: D is the detector photon importance
        D = response.photon_importance(heavy_water).fold([E], [1.0]).n
        I = nu * pops.probe_importance(heavy_water).fold([E], [1.0]).n
        assert res['direct'][i].n == pytest.approx(D)
        assert res['worth'][i].n == pytest.approx(I)
        assert worth[i].n == pytest.approx(I)
        F = I * r * k_s / (1.0 - k_s)
        assert res['descendants'][i].n == pytest.approx(F)
        assert res['share'][i].n == pytest.approx(D / (D + F))
        assert 0.0 < res['share'][i].n < 1.0
        assert res['share'][i].s > 0.0
    # the share falls as the shut-down core multiplies more
    deeper = response.direct_share(heavy_water, 0.5, energies=energies)
    assert np.all([a.n > b.n for a, b in zip(deeper['share'], res['share'])])
    # r may come from an ordinary tally instead
    given = response.direct_share(heavy_water, k_s, energies=energies,
                                  reading=ufloat(2.0 * r, 0.0))
    assert given['descendants'][0].n == pytest.approx(
        2.0 * res['descendants'][0].n)
    with pytest.raises(ValueError, match='k_shutdown'):
        response.direct_share(heavy_water, 1.0)

    # an operating model with k != 1 taken as a bias: the shut-down k
    # relative to it, which may exceed one by itself
    rel = response.direct_share(heavy_water, 1.08, energies=energies,
                                k_operating=1.2)
    for a, b in zip(rel['share'], res['share']):
        assert a.n == pytest.approx(b.n)
    run = response.direct_share(heavy_water, k_s * pops.keff,
                                energies=energies, k_operating='run')
    for a, b in zip(run['share'], res['share']):
        assert a.n == pytest.approx(b.n)
    with pytest.raises(ValueError, match='subcritical'):
        response.direct_share(heavy_water, 0.95, k_operating=0.9)
    # the k's standard deviations reach the share: dF/F = dk / (k (1-k))
    sk = response.direct_share(heavy_water, ufloat(k_s, 0.01),
                               energies=energies)
    for a, b in zip(sk['share'], res['share']):
        assert a.n == pytest.approx(b.n)
        extra = b.n * (1.0 - b.n) * 0.01 / (k_s * (1.0 - k_s))
        assert a.s ** 2 == pytest.approx(b.s ** 2 + extra ** 2, rel=1e-4)
    so = response.direct_share(heavy_water, 1.08, energies=energies,
                               k_operating=ufloat(1.2, 0.012))
    for a, b in zip(so['share'], res['share']):
        extra = b.n * (1.0 - b.n) * 0.009 / (k_s * (1.0 - k_s))
        assert a.s ** 2 == pytest.approx(b.s ** 2 + extra ** 2, rel=1e-4)


def test_comb_check_vanishes_on_two_point_comb(run_in_tmpdir):
    """The coarse comb of a two-point comb is the comb itself, so the two
    readings of every ray line are the same, for the importance and the
    detector alike: the check sees nothing and says so ('inconclusive',
    no error). Without the check there are no coarse categories."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations['photoneutron_ray_neutron_energies'] \
        = [1.0e5, 2.0e6]
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        response = pops.detector_response(sp.get_tally(name='detector'))
        checks = [pops.comb_check(), response.comb_check()]
        np.testing.assert_allclose(pops.ray_weight_coarse, pops.ray_weight,
                                   rtol=1e-12)
        np.testing.assert_array_equal(pops.ray_coarse_neutron_energies,
                                      pops.ray_neutron_energies)
    for check in checks:
        assert len(check['energy']) > 0
        assert all(abs(d.n) < 1e-9 for d in check['difference'])
        assert check['overall'] == 'inconclusive'
        assert set(check['verdict']) == {'inconclusive'}
        assert all(np.isnan(e.n) for e in check['error'])

    model.settings.adjoint_populations['photoneutron_ray_comb_check'] = False
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        response = pops.detector_response(sp.get_tally(name='detector'))
        assert not pops.ray_comb_check
        assert pops.ray_weight_coarse is None
        assert pops.detector_coarse_offset == pops.detector_categories[3]
        with pytest.raises(ValueError):
            pops.comb_check()
        with pytest.raises(ValueError):
            response.comb_check()


def test_comb_check_by_mesh_bin(run_in_tmpdir):
    """With a mesh on the detector tally, the coarse-comb readings of the
    mesh elements add up to the whole detector's as the comb's do, and
    every element with a reading can be comb-checked on its own."""
    model, det, _ = detector_model(photoneutrons=True)
    mesh = openmc.RegularMesh()
    mesh.lower_left = (-16.0, -16.0, -16.0)
    mesh.upper_right = (16.0, 16.0, 16.0)
    mesh.dimension = (2, 1, 1)
    det.filters = [openmc.MeshFilter(mesh)] + det.filters
    sp_path = model.run(**run_kwargs())

    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        tally = sp.get_tally(name='detector')
        whole = pops.detector_response(tally)
        parts = [pops.detector_response(tally, bins={openmc.MeshFilter: i})
                 for i in range(2)]
        checks = [p.comb_check() for p in parts]
        each = list(pops.detector_responses(tally, skip_empty=False))
        assert [r.labels for r in each] == [
            {'i': 0, 'j': 0, 'k': 0, 'x': -8.0, 'y': 0.0, 'z': 0.0},
            {'i': 1, 'j': 0, 'k': 0, 'x': 8.0, 'y': 0.0, 'z': 0.0}]
        for p, r in zip(parts, each):
            np.testing.assert_array_equal(r.values, p.values)
            # one bin selected by hand is named as detector_responses names it
            assert p.labels == r.labels
        assert whole.labels == {}

        # the bin's labels, keff's sigma and a given reading in the export
        each[1].export_photon_importance(
            'det.h5', model.materials[1], reading=ufloat(2.0e-3, 1.0e-4))
        with h5py.File('det.h5') as f:
            assert json.loads(f.attrs['labels']) == each[1].labels
            assert f.attrs['keff_std_dev'] == pytest.approx(sp.keff.s)
            assert f.attrs['reading'] == 2.0e-3
            assert f.attrs['reading_std_dev'] == 1.0e-4

    for coarse in (False, True):
        total = whole._line_totals(0, 0, coarse)
        summed = sum(p._line_totals(0, 0, coarse) for p in parts)
        np.testing.assert_allclose(summed, total, rtol=1e-9, atol=1e-300)
    for check in checks:
        assert len(check['energy']) > 0
        assert all(np.isfinite(d.n) for d in check['difference'])


def test_two_comb_verdicts():
    """A line FAILs on a significant error above the tolerance, is
    inconclusive when the error's sigma alone is above it, and passes
    otherwise; the overall verdict is the worst."""
    from openmc.adjoint_populations import _two_comb
    rng = np.random.default_rng(1)
    fine = np.ones((40, 3)) + rng.normal(0.0, 1.0e-4, (40, 3))
    coarse = fine.copy()
    coarse[:, 0] *= 1.0 + 0.003         # error 0.1 %: pass
    coarse[:, 1] *= 1.0 + 0.09          # error 3 %, significant: FAIL
    coarse[:, 2] *= 1.0 + rng.normal(0.0, 0.5, 40)  # noisy: inconclusive
    check = _two_comb([1.0, 2.0, 3.0], fine, coarse, tol=0.01)
    assert list(check['verdict']) == ['pass', 'FAIL', 'inconclusive']
    assert check['overall'] == 'FAIL'
    check = _two_comb([1.0, 3.0], fine[:, [0, 2]], coarse[:, [0, 2]])
    assert check['overall'] == 'inconclusive'
    assert _two_comb([1.0], fine[:, :1], coarse[:, :1])['overall'] == 'pass'
    # a line both combs read the same is not checked: inconclusive, with
    # no error; a line just within the tolerance but noisy is inconclusive
    same = _two_comb([1.0], fine[:, :1], fine[:, :1])
    assert same['overall'] == 'inconclusive' and np.isnan(same['error'][0].n)
    edge = fine[:, :1] * (1.0 + 0.027 + rng.normal(0.0, 0.02, (40, 1)))
    assert _two_comb([1.0], fine[:, :1], edge)['overall'] == 'inconclusive'


def test_coarse_comb_halves_every_interval(run_in_tmpdir):
    """With the comb check a built comb gets an odd number of points, and
    the coarse comb is every other one of them from the first to the last;
    a given comb with an even number leaves its finest interval in
    lethargy (of those it can) to both combs."""
    model, det, _ = detector_model(photoneutrons=True)
    model.settings.adjoint_populations['photoneutron_ray_comb_points'] = 6
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        assert len(pops.ray_neutron_energies) == 7
        np.testing.assert_array_equal(pops.ray_coarse_neutron_energies,
                                      pops.ray_neutron_energies[::2])
    del model.settings.adjoint_populations['photoneutron_ray_comb_points']
    comb = [1.0e5, 1.0e6, 2.0e6, 2.2e6, 5.0e6, 1.0e7]
    model.settings.adjoint_populations['photoneutron_ray_neutron_energies'] \
        = comb
    sp_path = model.run(**run_kwargs())
    with openmc.StatePoint(sp_path) as sp:
        pops = sp.adjoint_populations
        # intervals at even indices: 1e5-1e6, 2e6-2.2e6, 5e6-1e7; the
        # second is the finest and stays whole
        np.testing.assert_allclose(pops.ray_coarse_neutron_energies,
                                   [1.0e5, 2.0e6, 2.2e6, 1.0e7])
