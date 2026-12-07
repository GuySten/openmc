"""Results of the adjoint side populations of an eigenvalue calculation.

Each active generation, three populations of roots are grown a fixed number
of generations beside the driver, in the unperturbed physics, and their
summed weight at every depth is recorded per batch:

- fission roots: a sample of the fission bank, tagged with each site's delayed
  group (0 = prompt);
- delayed roots: the expected delayed neutrons of each group at every driver
  fission-site creation;
- photoneutron roots (optional): photoneutrons from driver photons, taken out
  of the transport so that they never enter the fission chain, tagged with
  the photofission delayed group (0 = prompt).

With perturbed importance on, the fission- and delayed-root trees also
transport photons below their root, and the photoneutrons those photons make
grow on as branches, scored separately. The trees without their branches give
the unperturbed importance; with them, the importance with photoneutrons in
the chain.

A root's weight at depth L is its importance (iterated fission probability).
All roots are weighted like fission sites, per 1/k. With importance sums I
and lifetime-weighted sums T at depth L (primes: branches included), the
quantities reported are

- beta_eff per group g: I_delayed,g / I_fission (forced), or
  I_fission,g / I_fission (analog, as in iterated fission probability);
- generation time: T_fission / (k I_fission);
- photoneutron reactivity: drho = 1/k - 1/k' = I_pn / I_fission, where k' is
  the eigenvalue with photoneutrons transported as secondaries;
- beta_eff with photoneutrons, per group:
  (I'_delayed,g + k I_pn,g) / (I'_fission + k I_pn);
- generation time with photoneutrons:
  (T'_fission + k T_pn) / (k' (I'_fission + k I_pn)),

where a primed sum at depth d includes the branches and is divided by
1 + (d - 1) k drho, the growth the branches add over the d - 1 generations
that make photons (iterated fission probability with photoneutrons in the
chain removes it by dividing by k' at every fission).

The last two follow the convention of iterated fission probability with
photoneutrons in the fission chain: a photoneutron counts as a neutron of the
generation of the neutron that made it, not divided by k. They are first
order in the photoneutron source, including its change of the importance
function (which needs perturbed importance), but not the redistribution of the
fission source that the photoneutrons cause.

Every quantity is a ratio of batch means. Its uncertainty is from the batch
statistics, linearised about the means (the delta method); k is treated as
exact.
"""

import numpy as np
from uncertainties import ufloat

#: MTs of fission, whose products are the fission yields' and are never
#: taken from a depletion chain
_FISSION_MT = (18, 19, 20, 21, 38)

CLASS_FISSION = 0
CLASS_DELAYED = 1
CLASS_PHOTONEUTRON = 2
CLASS_FISSION_BRANCH = 3
CLASS_DELAYED_BRANCH = 4


def _bin_labels(f, i, centroids=None):
    """Labels of bin i of a tally filter: a mesh element's indices 'i', 'j',
    'k' (from 0) and Cartesian centroid 'x', 'y', 'z', else the filter's
    class name and the bin. ``centroids`` caches each mesh's centroids."""
    import warnings
    import openmc
    if isinstance(f, openmc.MeshFilter):
        ijk = np.unravel_index(i, f.mesh.dimension, order='F')
        centroids = {} if centroids is None else centroids
        if id(f.mesh) not in centroids:
            with warnings.catch_warnings():
                # a cylindrical or spherical mesh warns that they are
                # Cartesian
                warnings.simplefilter('ignore')
                centroids[id(f.mesh)] = np.asarray(f.mesh.centroids)
        xyz = centroids[id(f.mesh)][ijk]
        labels = dict(zip('ijk', (int(n) for n in ijk)))
        labels.update(zip('xyz', (float(round(c, 6)) for c in xyz)))
        return labels
    b = f.bins[i]
    return {type(f).__name__: b.tolist() if isinstance(b, np.ndarray) else b}


class AdjointPopulations:
    """Adjoint side-population results read from a statepoint.

    Parameters
    ----------
    group : h5py.Group
        The ``adjoint_populations`` group of a statepoint file
    keff : float or uncertainties.UFloat
        Combined estimate of k of the calculation
    n_particles : int, optional
        Particles per generation, by which the detector signal is normalized
        like the tallies
    generations_per_batch : int, optional
        Generations per batch. The fission and detector source weights are
        summed over the generations of a batch, so they are normalized by
        the particles of the whole batch.

    Attributes
    ----------
    n_generation : int
        Depth to which each root was grown
    n_batches : int
        Number of active batches recorded
    photoneutrons : bool
        Whether photoneutrons were taken as a population
    perturbed_importance : bool
        Whether photoneutron branches were grown in the trees
    branchless : bool
        Whether the trees were grown with branchless collisions
    branchless_split : float
        Weight, over the root's, above which a branchless line was split
    branchless_depth : int
        First depth whose tree neutrons collided branchlessly
    keff : float
        k used to form the ratios
    keff_std_dev : float or None
        Its standard deviation, if keff was given with one
    weight : numpy.ndarray
        Summed root-importance weight, indexed [batch, class, tag, depth]
    weight_t0 : numpy.ndarray
        Summed weight times the root's lifetime at the fission that started
        its line, indexed [batch, class, tag, depth]
    n_delayed_groups : int
        Number of delayed groups found in the data
    n_histories : int
        Number of shadow-tree histories tracked in the whole run
    photoneutron_energy_bins : numpy.ndarray or None
        Energy-group edges [eV] of the grouped photoneutron tally, if on
    photoneutron_energy_variable : str or None
        'photon_birth' or 'photoneutron': what the groups bin
    photoneutron_energy_weight : numpy.ndarray or None
        Summed photoneutron-root weight, indexed [batch, energy group, depth]
    photoneutron_fission_nuclides : list of str or None
        Names of the fissioning-nuclide bins, the last being 'other', if the
        photoneutron roots were also tallied by the nuclide whose fission
        made the photon
    photoneutron_nuclide_weight : numpy.ndarray or None
        Summed photoneutron-root weight, indexed [batch, nuclide bin, energy
        group, depth]; one energy group if no energy edges were given
    probe_energies : numpy.ndarray or None
        Probe photon line energies [eV], if probes were on
    probe_fission_nuclides : list of str or None
        Names of the probes' fissioning-nuclide bins ('other' last, or a
        single 'all')
    probe_reactions : list of str or None
        Labels of the probed reactions' bins (e.g. 'Al27(n,gamma)'), which
        follow the fissioning-nuclide bins in every probe and ray array; an
        empty list if none was probed
    probe_reaction_mt : dict of str to tuple or None
        The nuclide and MT of each probed reaction, by label
    probe_targets : list of str or None
        Names of the photoneutron-target bins: the nuclides of the setting
        ``photoneutron_targets`` and 'other', or a single 'all'
    probe_weight : numpy.ndarray or None
        Summed probe-root weight, indexed [batch, nuclide bin, line, label,
        depth], summed over the photoneutron targets. With three labels: 0
        uncollided (empty when rays were on), 1 after coherent scattering
        only, 2 after an energy-changing collision. Files written before the
        labels have two: 0 at the line energy (uncollided or coherent), 1
        after an energy-changing collision
    probe_weight_by_target : numpy.ndarray or None
        As probe_weight, by photoneutron target: [batch, nuclide bin, line,
        target, label, depth]
    probe_n_labels : int or None
        Number of probe labels (2 or 3)
    ray_weight : numpy.ndarray or None
        Summed uncollided photoneutron-root weight of the ray probes,
        indexed [batch, nuclide bin, ray line, depth], summed over the
        photoneutron targets, if rays were on
    ray_weight_by_target : numpy.ndarray or None
        As ray_weight, by photoneutron target: [batch, nuclide bin, ray line,
        target, depth]
    ray_photon_energies : numpy.ndarray or None
        The rays' line energies [eV]: the probe lines, each interval
        subdivided ray_refinement times
    ray_refinement : int
        Subdivisions of each probe-line interval on the ray lines (1: the ray
        lines are the probe lines)
    ray_comb_weight : numpy.ndarray or None
        The ray trees' summed weight by photoneutron comb energy, indexed
        [batch, nuclide bin, comb energy, depth]
    ray_neutron_energies : numpy.ndarray or None
        The photoneutron comb [eV]
    ray_detector_neutron_energies : numpy.ndarray or None
        The detector trees' own photoneutron comb [eV] (None: they start at
        their ray root's energy)
    ray_comb_check : bool
        Whether every ray tree was also read with the coarse comb (every
        other comb energy) for the convergence check
    ray_coarse_neutron_energies : numpy.ndarray or None
        The comb check's coarse comb [eV]: every other energy of the comb,
        from the first to the last (an even comb leaves one interval, its
        finest in lethargy of those it can, to both combs)
    ray_detector_coarse_neutron_energies : numpy.ndarray or None
        As ray_coarse_neutron_energies, for the detector trees' own comb
    ray_weight_coarse : numpy.ndarray or None
        As ray_weight, read with the coarse comb, if ray_comb_check
    ray_weight_coarse_by_target : numpy.ndarray or None
        As ray_weight_by_target, read with the coarse comb, if
        ray_comb_check
    ray_detector_trees : int
        Detector trees per ray root
    ray_fission_weight : numpy.ndarray or None
        Fission weight of the events the rays were cast from, [batch,
        nuclide bin]
    probe_fission_weight : numpy.ndarray or None
        Probed fission weight (sum of w/k sigma_f/sigma_t over the recorded
        fission events), indexed [batch, probe bin]: the weight of probe
        photons emitted per line. For a probed reaction's bin it is the
        reaction's weight, w/k sigma_x/sigma_t over its sites
        (:attr:`probe_reaction_weight`)
    detector_source : numpy.ndarray or None
        Source weight of the detector trees' categories, indexed [batch,
        category, origin bin], if detector tallies were on: the fission-bank
        weight of prompt sites, the delayed-neutron weight per group, the
        driver photoneutrons' weight, and the fission weight emitting each
        probe and ray line. The detector tallies are divided by it per
        generation.
    detector_categories : tuple of int or None
        The first category of the driver photoneutrons, the probes and the
        rays, and the number of categories. Categories 0 and 1 to 8 are
        prompt fission neutrons and the delayed groups.
    detector_coarse_offset : int or None
        The first of the ray lines' categories read with the coarse comb of
        the comb check, which run to the last category (the number of
        categories, one past the last, without the check)
    n_detector_histories : int
        Histories transported in detector trees
    detector_batch_values : dict of int to numpy.ndarray
        Each detector tally's values per batch, by tally ID, indexed [batch,
        filter bin x nuclide x score] (flattened as in the tally)
    probe_trigger : tuple of float or None
        (threshold, floor) of the probe-importance trigger, if one was set

    """

    def __init__(self, group, keff, n_particles=None,
                 generations_per_batch=1):
        self.n_generation = int(group['n_generation'][()])
        self.n_batches = int(group['n_batches'][()])
        self.photoneutrons = bool(group['photoneutrons'][()])
        self.perturbed_importance = bool(group['perturbed_importance'][()]) \
            if 'perturbed_importance' in group else False
        self.branchless = bool(group['branchless'][()]) \
            if 'branchless' in group else False
        self.branchless_split = float(group['branchless_split'][()]) \
            if 'branchless_split' in group else 0.0
        self.branchless_depth = int(group['branchless_depth'][()]) \
            if 'branchless_depth' in group else 0
        n_class = int(group['n_class'][()])
        n_tag = int(group['n_tag'][()])
        shape = (self.n_batches, n_class, n_tag, self.n_generation + 1)
        self.weight = group['weight'][()].reshape(shape)
        self.weight_t0 = group['weight_t0'][()].reshape(shape)
        self.site_weight = group['site_weight'][()]
        self.n_roots_last_generation = group['n_roots_last_generation'][()]
        self.raw_weight_last_generation = \
            group['raw_weight_last_generation'][()]
        self.n_histories = int(group['n_histories'][()])
        self.keff = float(getattr(keff, 'nominal_value', keff))
        self.keff_std_dev = float(keff.std_dev) \
            if hasattr(keff, 'std_dev') else None

        self.photoneutron_energy_bins = None
        self.photoneutron_energy_variable = None
        self.photoneutron_energy_weight = None
        if 'photoneutron_energy_bins' in group:
            edges = group['photoneutron_energy_bins'][()]
            self.photoneutron_energy_bins = edges
            var = group['photoneutron_energy_variable'][()]
            self.photoneutron_energy_variable = \
                var.decode() if isinstance(var, bytes) else str(var)
            self.photoneutron_energy_weight = \
                group['photoneutron_energy_weight'][()].reshape(
                    (self.n_batches, len(edges) - 1, self.n_generation + 1))

        self.photoneutron_fission_nuclides = None
        self.photoneutron_nuclide_weight = None
        if 'photoneutron_fission_nuclides' in group:
            names = group['photoneutron_fission_nuclides'][()]
            names = names.decode() if isinstance(names, bytes) else str(names)
            self.photoneutron_fission_nuclides = names.split()
            n_group = 1 if self.photoneutron_energy_bins is None else \
                len(self.photoneutron_energy_bins) - 1
            self.photoneutron_nuclide_weight = \
                group['photoneutron_nuclide_weight'][()].reshape(
                    (self.n_batches, len(self.photoneutron_fission_nuclides),
                     n_group, self.n_generation + 1))

        self.probe_energies = None
        self.probe_n_labels = None
        self.probe_fission_nuclides = None
        self.probe_reactions = None
        self.probe_reaction_mt = None
        self.probe_targets = None
        self.probe_weight = None
        self.probe_weight_by_target = None
        self.probe_fission_weight = None
        if 'probe_energies' in group:
            self.probe_energies = group['probe_energies'][()]
            names = group['probe_fission_nuclides'][()]
            names = names.decode() if isinstance(names, bytes) else str(names)
            self.probe_fission_nuclides = names.split()
            self.probe_reactions = []
            self.probe_reaction_mt = {}
            if 'probe_reactions' in group:
                from openmc.photoneutron_probes import (
                    probe_reaction, probe_reaction_label)
                text = group['probe_reactions'][()]
                text = text.decode() if isinstance(text, bytes) else str(text)
                for spec in text.split():
                    pair = probe_reaction(spec)
                    label = probe_reaction_label(*pair)
                    self.probe_reactions.append(label)
                    self.probe_reaction_mt[label] = pair
            nn = len(self._probe_bin_names)
            self.probe_n_labels = int(group['probe_n_labels'][()]) \
                if 'probe_n_labels' in group else 2
            if 'probe_targets' in group:
                t = group['probe_targets'][()]
                self.probe_targets = (t.decode() if isinstance(t, bytes)
                                      else str(t)).split()
            else:
                self.probe_targets = ['all']
            self.probe_weight_by_target = group['probe_weight'][()].reshape(
                (self.n_batches, nn, len(self.probe_energies),
                 len(self.probe_targets), self.probe_n_labels,
                 self.n_generation + 1))
            self.probe_weight = self.probe_weight_by_target.sum(axis=3)
            self.probe_fission_weight = \
                group['probe_fission_weight'][()].reshape(self.n_batches, nn)
        self.probe_trigger = tuple(float(x) for x in group['probe_trigger'][()]) \
            if 'probe_trigger' in group else None
        self.ray_weight = None
        self.ray_weight_by_target = None
        self.ray_comb_weight = None
        self.ray_neutron_energies = None
        self.ray_detector_neutron_energies = None
        self.ray_detector_trees = 1
        self.ray_comb_check = False
        self.ray_weight_coarse = None
        self.ray_coarse_neutron_energies = None
        self.ray_detector_coarse_neutron_energies = None
        self.ray_weight_coarse_by_target = None
        self.ray_fission_weight = None
        self.ray_photon_energies = None
        self.ray_refinement = 1
        if 'ray_weight' in group:
            nn = len(self._probe_bin_names)
            nd = self.n_generation + 1
            self.ray_neutron_energies = group['ray_neutron_energies'][()]
            if 'ray_detector_neutron_energies' in group:
                self.ray_detector_neutron_energies = \
                    group['ray_detector_neutron_energies'][()]
                self.ray_detector_trees = int(
                    group['ray_detector_trees'][()])
            self.ray_photon_energies = group['ray_photon_energies'][()] \
                if 'ray_photon_energies' in group else self.probe_energies
            self.ray_refinement = int(group['ray_refinement'][()]) \
                if 'ray_refinement' in group else 1
            self.ray_comb_check = bool(group['ray_comb_check'][()]) \
                if 'ray_comb_check' in group else False
            rw = group['ray_weight'][()].reshape(
                (self.n_batches, 2 if self.ray_comb_check else 1, nn,
                 len(self.ray_photon_energies), len(self.probe_targets), nd))
            self.ray_weight_by_target = rw[:, 0]
            self.ray_weight = self.ray_weight_by_target.sum(axis=3)
            for name in ('ray_coarse_neutron_energies',
                         'ray_detector_coarse_neutron_energies'):
                if name in group:
                    setattr(self, name, group[name][()])
            if self.ray_comb_check:
                self.ray_weight_coarse_by_target = rw[:, 1]
                self.ray_weight_coarse = rw[:, 1].sum(axis=3)
            self.ray_comb_weight = group['ray_comb_weight'][()].reshape(
                (self.n_batches, nn, len(self.ray_neutron_energies), nd))
            self.ray_fission_weight = \
                group['ray_fission_weight'][()].reshape(self.n_batches, nn)

        self.detector_source = None
        self.detector_categories = None
        self.detector_coarse_offset = None
        self.n_detector_histories = 0
        if 'detector_source' in group:
            cats = tuple(int(c) for c in group['detector_categories'][()])
            n_origin = int(group['detector_n_origin_bins'][()])
            self.detector_categories = cats
            # files written before the comb check had no coarse
            # categories: the offset is then past the last one
            self.detector_coarse_offset = \
                int(group['detector_coarse_offset'][()]) \
                if 'detector_coarse_offset' in group else cats[3]
            self.detector_source = group['detector_source'][()].reshape(
                (self.n_batches, cats[3], n_origin))
            self.n_detector_histories = int(group['n_detector_histories'][()])
        self.n_particles = n_particles
        self.generations_per_batch = int(generations_per_batch)
        self.detector_batch_values = {}
        if 'detector_tally_ids' in group:
            for tid in group['detector_tally_ids'][()]:
                values = group[f'detector_tally_{int(tid)}'][()]
                self.detector_batch_values[int(tid)] = values.reshape(
                    self.n_batches, -1)

        # The highest group any fission or delayed root was tagged with
        w = self.weight[:, :CLASS_PHOTONEUTRON].sum(axis=(0, 1, 3))
        nonzero = np.nonzero(w[1:])[0]
        self.n_delayed_groups = int(nonzero[-1] + 1) if nonzero.size else 0

    # -------------------------------------------------------------------------
    # Per-batch sums at one depth

    def _depth(self, depth):
        d = self.n_generation if depth is None else depth
        if not 1 <= d <= self.n_generation:
            raise ValueError(f'depth must be in [1, {self.n_generation}].')
        return d

    def _groups(self, group):
        if group is None:
            return slice(1, None)
        if not 1 <= group <= self.weight.shape[2] - 1:
            raise ValueError(f'Invalid delayed group {group}.')
        return slice(group, group + 1)

    def _sums(self, depth, group):
        d = self._depth(depth)
        g = self._groups(group)
        w = self.weight[..., d]
        wt = self.weight_t0[..., d]
        x = {
            'I_F': w[:, CLASS_FISSION].sum(axis=1),
            'I_Fg': w[:, CLASS_FISSION, g].sum(axis=1),
            'I_Dg': w[:, CLASS_DELAYED, g].sum(axis=1),
            'I_P': w[:, CLASS_PHOTONEUTRON].sum(axis=1),
            'I_Pg': w[:, CLASS_PHOTONEUTRON, g].sum(axis=1),
            'T_F': wt[:, CLASS_FISSION].sum(axis=1),
            'T_P': wt[:, CLASS_PHOTONEUTRON].sum(axis=1),
        }
        if w.shape[1] > CLASS_DELAYED_BRANCH:
            x['B_F'] = w[:, CLASS_FISSION_BRANCH].sum(axis=1)
            x['B_Dg'] = w[:, CLASS_DELAYED_BRANCH, g].sum(axis=1)
            x['BT_F'] = wt[:, CLASS_FISSION_BRANCH].sum(axis=1)
        return x

    def _estimate(self, func, depth, group=None):
        """Evaluate func at the batch means of the sums, with a delta-method
        standard deviation from the batch-to-batch spread."""
        x = self._sums(depth, group)
        keys = list(x)
        n = self.n_batches
        m = {k: v.mean() for k, v in x.items()}
        value = func(m)
        if n < 2:
            return ufloat(value, np.nan)

        # Gradient by central differences, scaled to each mean
        z = np.zeros(n)
        for k in keys:
            if np.all(x[k] == m[k]):
                continue
            h = 1e-6 * abs(m[k])
            up = dict(m)
            dn = dict(m)
            up[k] += h
            dn[k] -= h
            grad = (func(up) - func(dn)) / (2.0 * h)
            if grad != 0.0:
                z += grad * (x[k] - m[k])
        return ufloat(value, z.std(ddof=1) / np.sqrt(n))

    # -------------------------------------------------------------------------
    # Unperturbed kinetics parameters

    def beta_eff(self, group=None, forced=True, depth=None):
        """Effective delayed-neutron fraction of the unperturbed system.

        Parameters
        ----------
        group : int, optional
            Delayed group (1-based); all groups if None
        forced : bool
            Use the expected-value delayed roots (True) or the delayed sites
            that happen to be in the fission bank (False, as in iterated
            fission probability)
        depth : int, optional
            Depth at which the importance is read; n_generation if None

        Returns
        -------
        uncertainties.UFloat

        """
        num = 'I_Dg' if forced else 'I_Fg'
        return self._estimate(lambda m: m[num] / m['I_F'], depth, group)

    def generation_time(self, depth=None):
        """Generation time of the unperturbed system [s]."""
        k = self.keff
        return self._estimate(lambda m: m['T_F'] / (k * m['I_F']), depth)

    # -------------------------------------------------------------------------
    # Photoneutron effects

    def _check_photoneutrons(self):
        if not self.photoneutrons:
            raise ValueError('The calculation did not take photoneutrons.')

    def _check_energy_groups(self):
        if self.photoneutron_energy_weight is None:
            raise ValueError('The calculation did not tally photoneutrons '
                             'by energy group.')

    def photoneutron_reactivity_by_energy(self, depth=None):
        """Contribution of each energy group to the photoneutron reactivity,
        I_pn,e / I_fission; they sum to :meth:`photoneutron_reactivity` when
        the groups cover every photoneutron.

        Returns
        -------
        list of uncertainties.UFloat
        """
        self._check_photoneutrons()
        self._check_energy_groups()
        d = self._depth(depth)
        i_f = self.weight[:, CLASS_FISSION, :, d].sum(axis=1)
        out = []
        for e in range(self.photoneutron_energy_weight.shape[1]):
            i_e = self.photoneutron_energy_weight[:, e, d]
            out.append(_ratio(i_e, i_f))
        return out

    def photoneutron_importance_by_energy(self, depth=None):
        """Importance per unit weight of a photoneutron in each energy group
        relative to a fission neutron's: (I_pn,e(d)/I_pn,e(0)) /
        (I_fission(d)/I_fission(0)). NaN for an empty group.

        Returns
        -------
        list of uncertainties.UFloat
        """
        self._check_photoneutrons()
        self._check_energy_groups()
        d = self._depth(depth)
        w = self.weight[:, CLASS_FISSION].sum(axis=1)
        out = []
        for e in range(self.photoneutron_energy_weight.shape[1]):
            x = self.photoneutron_energy_weight[:, e]
            if not x[:, 0].any():
                out.append(ufloat(np.nan, np.nan))
                continue
            out.append(_double_ratio(x[:, d], x[:, 0], w[:, d], w[:, 0]))
        return out

    def _check_nuclides(self):
        if self.photoneutron_nuclide_weight is None:
            raise ValueError('The calculation did not tally photoneutrons by '
                             'fissioning nuclide.')

    def photoneutron_reactivity_by_nuclide(self, depth=None):
        """Contribution of the photons from each fissioning nuclide (and
        energy group) to the photoneutron reactivity, I_pn,j,e / I_fission.

        Returns
        -------
        dict of str to list of uncertainties.UFloat
            One list per nuclide bin (the last is 'other'), one entry per
            energy group (a single entry if no energy edges were given)
        """
        self._check_photoneutrons()
        self._check_nuclides()
        d = self._depth(depth)
        i_f = self.weight[:, CLASS_FISSION, :, d].sum(axis=1)
        w = self.photoneutron_nuclide_weight
        return {name: [_ratio(w[:, j, e, d], i_f) for e in range(w.shape[2])]
                for j, name in enumerate(self.photoneutron_fission_nuclides)}

    def photoneutron_importance_by_nuclide(self, depth=None):
        """Importance per unit weight of a photoneutron from each fissioning
        nuclide's photons (and energy group), relative to a fission
        neutron's. NaN for an empty bin.

        Returns
        -------
        dict of str to list of uncertainties.UFloat
        """
        self._check_photoneutrons()
        self._check_nuclides()
        d = self._depth(depth)
        wf = self.weight[:, CLASS_FISSION].sum(axis=1)
        w = self.photoneutron_nuclide_weight
        out = {}
        for j, name in enumerate(self.photoneutron_fission_nuclides):
            row = []
            for e in range(w.shape[2]):
                x = w[:, j, e]
                if not x[:, 0].any():
                    row.append(ufloat(np.nan, np.nan))
                    continue
                row.append(_double_ratio(x[:, d], x[:, 0], wf[:, d], wf[:, 0]))
            out[name] = row
        return out

    def _check_probes(self):
        if self.probe_weight is None:
            raise ValueError('The calculation did not emit probe photons: '
                             "set adjoint_populations"
                             "['photoneutron_probe_energies'].")

    @property
    def _probe_bin_names(self):
        """Every probe bin: the fissioning-nuclide bins, then the probed
        reactions'."""
        return self.probe_fission_nuclides + (self.probe_reactions or [])

    @property
    def probe_reaction_weight(self):
        """Weight of each probed reaction's sites, w/k sigma_x/sigma_t,
        indexed [batch, probed reaction]; None without probes."""
        if self.probe_fission_weight is None:
            return None
        return self.probe_fission_weight[:, len(self.probe_fission_nuclides):]

    def reactions_per_fission(self, reaction):
        """Reactions of a probed reaction per fission (its weight over the
        probed fission weight of every fissioning-nuclide bin), with the
        delta-method standard deviation over the batches."""
        self._check_probes()
        j = self._probe_bin(reaction)
        n_f = len(self.probe_fission_nuclides)
        if j < n_f:
            raise ValueError(f'{reaction!r} is a fissioning-nuclide bin, not '
                             'a probed reaction.')
        return _ratio(self.probe_fission_weight[:, j],
                      self.probe_fission_weight[:, :n_f].sum(axis=1))

    def reaction_branching(self, chain_file=None):
        """What each probed reaction makes, with its branching ratios between
        ground and isomeric states, from a depletion chain.

        The chain's ratios are fixed numbers, not weighted with the spectrum
        at the reaction's sites. Fission is never looked up: its products
        are the fission yields'.

        Parameters
        ----------
        chain_file : str or os.PathLike, optional
            Depletion chain; openmc.config['chain_file'] if None

        Returns
        -------
        dict of str to dict of str to float
            {label: {product: branching ratio}} for every probed reaction
            the chain has; reactions it lacks, and fission, are left out

        """
        import openmc
        from openmc.data.reaction import REACTION_NAME
        from openmc.deplete import Chain
        if not self.probe_reactions:
            return {}
        if chain_file is None:
            chain_file = openmc.config.get('chain_file')
        if chain_file is None:
            raise ValueError('No depletion chain: give chain_file or set '
                             "openmc.config['chain_file'].")
        chain = Chain.from_xml(chain_file)
        out = {}
        for label in self.probe_reactions:
            nuclide, mt = self.probe_reaction_mt[label]
            if mt in _FISSION_MT or nuclide not in chain:
                continue
            kind = REACTION_NAME.get(mt)
            made = {}
            for rx in chain[nuclide].reactions:
                if rx.type == kind and rx.target is not None:
                    made[rx.target] = made.get(rx.target, 0.0) + \
                        float(rx.branching_ratio)
            if made:
                out[label] = made
        return out

    def _probe_bin(self, nuclide):
        names = self._probe_bin_names
        if nuclide is None:
            # the one fissioning-nuclide bin, whatever reactions are probed
            if len(self.probe_fission_nuclides) != 1:
                raise ValueError(f'Name a probe bin: {names}.')
            return 0
        if nuclide not in names and self.probe_reactions:
            # A probed reaction may also be named as NUCLIDE:MT or a pair
            from openmc.photoneutron_probes import (
                probe_reaction, probe_reaction_label)
            try:
                nuclide = probe_reaction_label(*probe_reaction(nuclide))
            except (TypeError, ValueError):
                pass
        if nuclide not in names:
            raise ValueError(f'No probe bin {nuclide!r}: {names}.')
        return names.index(nuclide)

    def _probe_parts(self, j, d):
        """Direct and scattered probe-root weight per batch and line at
        depth d: with rays, direct = rays + coherent-only probes."""
        w = self.probe_weight[:, j, :, :, d]
        if self.probe_n_labels == 2:
            return w[:, :, 0], w[:, :, 1]
        direct = w[:, :, 0] + w[:, :, 1]
        if self.ray_weight is not None:
            # The probe lines are every ray_refinement-th ray line
            direct = self.ray_weight[:, j, ::self.ray_refinement, d] + \
                w[:, :, 1]
        return direct, w[:, :, 2]

    def probe_photoneutron_yield(self, nuclide=None):
        """Photoneutrons made per probe photon of each line (depth 0), split
        into those made at the line energy and after scattering.

        Returns
        -------
        tuple of list of uncertainties.UFloat
            (direct, scattered), one entry per line

        """
        self._check_probes()
        j = self._probe_bin(nuclide)
        f = self.probe_fission_weight[:, j]
        out = []
        for part in self._probe_parts_yield(j):
            out.append([_ratio(part[:, k], f) for k in range(part.shape[1])])
        return tuple(out)

    def _probe_parts_yield(self, j):
        """As _probe_parts at depth 0, per unit fission weight of the probes;
        the rays' part is rescaled from their own fission weight."""
        if self.ray_weight is None or self.probe_n_labels == 2:
            return self._probe_parts(j, 0)
        w = self.probe_weight[:, j, :, :, 0]
        scale = (self.probe_fission_weight[:, j] /
                 np.where(self.ray_fission_weight[:, j] > 0,
                          self.ray_fission_weight[:, j], 1.0))[:, None]
        ray = self.ray_weight[:, j, ::self.ray_refinement, 0]
        return ray * scale + w[:, :, 1], w[:, :, 2]

    def probe_reactivity(self, nuclide=None, depth=None):
        """Photoneutron reactivity of each probe line of unit intensity per
        fission of a nuclide, I_probe / I_fission, split into direct and
        scattered parts.

        Returns
        -------
        tuple of list of uncertainties.UFloat
            (direct, scattered), one entry per line

        """
        self._check_probes()
        j = self._probe_bin(nuclide)
        d = self._depth(depth)
        i_f = self.weight[:, CLASS_FISSION, :, d].sum(axis=1)
        return tuple([_ratio(part[:, k], i_f) for k in range(part.shape[1])]
                     for part in self._probe_parts(j, d))

    def _line_totals(self, j, d, coarse=False):
        """Direct plus scattered weight per batch at the trigger's lines: the
        ray lines, the probes' parts interpolated per batch from the probe
        lines with the subdivision weights; the probe lines without rays.
        With ``coarse``, the rays as read with the comb check's coarse
        comb."""
        direct, scattered = self._probe_parts(j, d)
        if self.ray_weight is None or self.probe_n_labels == 2:
            return direct + scattered
        w = self.probe_weight[:, j, :, :, d]
        collided = w[:, :, 1] + w[:, :, 2]
        r = self.ray_refinement
        n = self.ray_photon_energies.size
        i = np.arange(n)
        k = i // r
        t = (i % r) / r
        k1 = np.minimum(k + 1, collided.shape[1] - 1)
        ray = self.ray_weight_coarse if coarse else self.ray_weight
        return (ray[:, j, :, d] + collided[:, k] * (1.0 - t) +
                collided[:, k1] * t)

    def ray_comb_importance(self, nuclide=None, depth=None):
        """Importance per unit weight of a photoneutron started at each
        energy of the rays' neutron comb, relative to a fission neutron's:
        (I_c(d)/I_c(0)) / (I_F(d)/I_F(0)), pooled over the fissioning-nuclide
        bins if none is named (a probed reaction's bin is used only when
        named). The comb's linear interpolation is checked against it.

        Returns
        -------
        list of uncertainties.UFloat
            One entry per comb energy (NaN where no tree started)
        """
        if self.ray_comb_weight is None:
            raise ValueError('The calculation did not use ray probes.')
        d = self._depth(depth)
        w = self.weight[:, CLASS_FISSION].sum(axis=1)
        if nuclide is None:
            n_f = len(self.probe_fission_nuclides)
            c = self.ray_comb_weight[:, :n_f].sum(axis=1)
        else:
            c = self.ray_comb_weight[:, self._probe_bin(nuclide)]
        out = []
        for m in range(c.shape[1]):
            if not c[:, m, 0].any():
                out.append(ufloat(np.nan, np.nan))
                continue
            out.append(_double_ratio(c[:, m, d], c[:, m, 0], w[:, d], w[:, 0]))
        return out

    def comb_check(self, nuclide=None, depth=None, tol=0.01):
        """Convergence check of the rays' neutron comb for the importance.

        Every ray tree is scored twice: with the comb's linear interpolation
        and with that of a coarse comb, every other comb energy from the
        first to the last (with an even number of energies, one interval,
        the comb's finest in lethargy of those it can be, is left to both). Halving the
        comb's spacing cuts the interpolation error about four times where
        the importance is smooth, so the comb's own error is about a third
        of the difference between the two readings (about a half at a kink,
        such as a reaction threshold). Both readings come from the same
        trees; the trees at the energies only the fine comb has score only
        its reading, so the difference is about as noisy as a reading.

        The third holds for photoneutrons spread over the comb's intervals;
        for a narrow line the comb's error is anywhere from none (on an
        energy only the comb has) to the whole difference (next to an energy
        both combs share), a half midway, so the third can understate a
        narrow line's error up to three times. Both combs share the end
        energies and hold the importance flat beyond them, so photoneutrons
        born outside the comb are invisible to the check. 'overall' takes
        the worst of the lines, each judged at two standard deviations, so
        with many lines and few batches a chance FAIL grows likelier. While
        a line's Monte Carlo error is above the tolerance, the line is
        judged against that error, and its estimated error's own standard
        deviation is about a third of it: a comb with no error at all then
        passes such a line only about two times in three, at any number of
        batches, so 'inconclusive' is the usual verdict there and, with many
        lines, 'overall' too; it says the check cannot see the comb's error
        through the noise, not that there is one. The estimated error,
        noise and all, is carried, signed, into the share's standard
        deviation: where it is only noise, that errs on the safe side.

        Parameters
        ----------
        nuclide : str, optional
            Fissioning-nuclide bin or probed reaction; pooled over the
            fissioning-nuclide bins if None
        depth : int, optional
            Depth of the importance; n_generation if None
        tol : float
            Relative error of the comb tolerated whatever the Monte Carlo
            error, for the verdicts. A line's own Monte Carlo relative
            standard deviation, where larger, is tolerated instead: the
            comb's error is carried into the standard deviations of the
            share (:meth:`DetectorResponse.direct_share`, the
            ``comb_error`` of the exported files), so a comb error below
            the Monte Carlo error adds little to them.

        Returns
        -------
        dict
            'energy' (ray lines [eV]), 'difference' (importance per photon
            of the line with the coarse comb over that with the comb, minus
            one, uncertainties.UFloat), 'error' (the comb's estimated
            relative error, difference / 3), 'z' (difference over its
            sigma), 'mc' (the line's Monte Carlo relative standard
            deviation), 'tolerance' (the larger of tol and 'mc'), 'verdict'
            per line and 'overall'. A line passes if its estimated error
            plus twice that error's standard deviation is within its
            tolerance, FAILs if the error less twice its standard deviation
            is above it, and is 'inconclusive' otherwise, or if both combs
            read it identically (its photoneutrons all fall in an interval
            the two combs share); 'overall' is the worst (inconclusive
            without lines). Lines without importance are left out.
        """
        if not self.ray_comb_check:
            raise ValueError('The calculation did not use the comb check.')
        d = self._depth(depth)
        bins = range(len(self.probe_fission_nuclides)) if nuclide is None \
            else [self._probe_bin(nuclide)]
        fine = sum(self._line_totals(j, d) for j in bins)
        coarse = sum(self._line_totals(j, d, coarse=True) for j in bins)
        return _two_comb(self.ray_photon_energies, fine, coarse, tol)

    def probe_relative_error(self, nuclide=None, depth=None, floor=0.1):
        """Standard deviation of each line's importance (direct plus
        scattered, per unit fission-neutron importance) over
        max(importance, floor * peak): the relative error where the
        importance is at least floor of its peak, the error relative to
        floor of the peak below. The probe trigger holds this below its
        threshold at every line. With rays the lines are the ray lines, the
        probes' collided part interpolated per batch from the probe lines.

        Returns
        -------
        numpy.ndarray
            One value per line (ray line with rays)
        """
        self._check_probes()
        j = self._probe_bin(nuclide)
        d = self._depth(depth)
        i_f = self.weight[:, CLASS_FISSION, :, d].sum(axis=1)
        r = [_ratio(x, i_f) for x in self._line_totals(j, d).T]
        mean = np.array([x.n for x in r])
        std = np.array([x.s for x in r])
        peak = mean.max()
        if not peak > 0.0:
            return np.full(mean.shape, np.inf)
        return std / np.maximum(mean, floor * peak)

    def probe_importance(self, target, nuclide=None, depth=None, rtol=0.01,
                         floor=1.0e-3, e_max=None, cross_sections=None):
        """Importance of a photon born at a fission of a nuclide, rebuilt at
        every energy from the probe lines and refined for linear
        interpolation.

        With ray probes on, the direct part is the rays' uncollided
        photoneutrons (one shared tree for every line) plus the probes'
        coherently scattered ones, and the scattered part the probes'
        photoneutrons after an energy-changing collision.

        The direct part of each line is interpolated divided by the target's
        photoneutron production over its removal cross section, and the
        scattered part times the removal cross section, both linearly in
        photoneutron lethargy; the two are recombined with the exact cross
        sections (:mod:`openmc.photoneutron_probes`). The result is tabulated
        on a grid on which linear interpolation is within rtol of the rebuilt
        function.

        Parameters
        ----------
        target : openmc.PhotoneutronTarget or openmc.Material, or dict
            Cross sections of the medium that makes the photoneutrons, or the
            material itself (its cross sections are then formed with
            :meth:`openmc.PhotoneutronTarget.from_material`). With the
            photoneutrons tallied by target (the setting
            ``photoneutron_targets``, e.g. ['Be9', 'H2']), a dict from each
            target bin to its medium, e.g. {'Be9': beryllium, 'H2':
            heavy_water}: a material then counts only that nuclide's
            photoneutrons (the 'other' bin's, all but the named targets'), and
            every target is rebuilt with its own cross sections and threshold.
            The 'other' bin may be left out; its share is then reported in a
            warning and dropped. A single target with the photoneutrons
            tallied by target takes their sum.
        nuclide : str, optional
            Fissioning-nuclide bin, or a probed reaction's (its label, e.g.
            'Al27(n,gamma)'); may be omitted if there is only one bin. A
            probed reaction's importance is per reaction at its sites and
            carries the reactions per fission, as a fissioning-nuclide bin's
            carries its share of the fissions
        depth : int, optional
            Depth at which the importance is read; n_generation if None
        rtol : float
            Tolerance of linear interpolation of the table
        floor : float
            Fraction of the largest importance below which the tolerance is
            absolute
        e_max : float, optional
            Top of the table [eV]; the highest line if None
        cross_sections : str or os.PathLike, optional
            cross_sections.xml for a material target;
            openmc.config['cross_sections'] if None

        Returns
        -------
        openmc.ProbeImportance
            Its table (``energy``, ``mean``, ``std_dev``) is linearly
            interpolable within rtol; calling it interpolates the table

        """
        from openmc.photoneutron_probes import ProbeImportance
        self._check_probes()
        target = self._resolve_targets(target, cross_sections)
        j = self._probe_bin(nuclide)
        d = self._depth(depth)
        i_f = self.weight[:, CLASS_FISSION, :, d].sum(axis=1)
        name = self._probe_bin_names[j]
        rays = self.ray_weight is not None and self.probe_n_labels == 3
        if isinstance(target, dict):
            direct, scattered, ray_direct = {}, {}, {}
            for key in target:
                t = self.probe_targets.index(key)
                w = self.probe_weight_by_target[:, j, :, t, :, d]
                if rays:
                    direct[key], scattered[key] = w[:, :, 1], w[:, :, 2]
                    ray_direct[key] = self.ray_weight_by_target[:, j, :, t, d]
                elif self.probe_n_labels == 2:
                    direct[key], scattered[key] = w[:, :, 0], w[:, :, 1]
                else:
                    direct[key] = w[:, :, 0] + w[:, :, 1]
                    scattered[key] = w[:, :, 2]
            return ProbeImportance(
                self.probe_energies, direct, scattered, i_f, target,
                rtol=rtol, floor=floor, e_max=e_max, name=name,
                ray_lines=self.ray_photon_energies if rays else None,
                ray_direct=ray_direct if rays else None)
        if rays:
            # The rays on their own lines, the probes' parts on theirs
            w = self.probe_weight[:, j, :, :, d]
            return ProbeImportance(self.probe_energies, w[:, :, 1], w[:, :, 2],
                                   i_f, target, rtol=rtol, floor=floor,
                                   e_max=e_max, name=name,
                                   ray_lines=self.ray_photon_energies,
                                   ray_direct=self.ray_weight[:, j, :, d])
        direct, scattered = self._probe_parts(j, d)
        return ProbeImportance(self.probe_energies, direct, scattered,
                               i_f, target, rtol=rtol, floor=floor,
                               e_max=e_max, name=name)

    @property
    def _batch_particles(self):
        """Particles of a whole batch, the normalization of the source
        weights summed over its generations"""
        if self.n_particles is None:
            return None
        return self.n_particles * self.generations_per_batch

    @property
    def fission_neutrons_per_fission(self):
        """Fission neutrons per fission of the run, nu: the particles per
        generation over the probed fission weight (w/k sigma_f/sigma_t) of
        the fissioning-nuclide bins, both per batch."""
        self._check_probes()
        n_f = len(self.probe_fission_nuclides)
        fw = self.probe_fission_weight[:, :n_f].sum(axis=1).mean()
        return self._batch_particles / fw

    def _worth_batches(self, target, energies, depth, cross_sections):
        """Per-batch numerator and denominator of the photon worth: the
        fold of one photon per fission, summed over the fissioning-nuclide
        bins, and the fission-root importance."""
        energies = np.atleast_1d(np.asarray(energies, float))
        num = np.zeros((energies.size, self.n_batches))
        den = None
        for name in self.probe_fission_nuclides:
            P = self.probe_importance(target, nuclide=name, depth=depth,
                                      cross_sections=cross_sections)
            for i, E in enumerate(energies):
                num[i] += P.fold_batches([E], [1.0])
            den = P._fission
        return energies, num, den

    def photon_worth(self, target, energies, depth=None,
                     cross_sections=None):
        """Worth of a photon born at a fission, in fission neutrons: the
        fission chains its photoneutrons start, relative to those of one
        fission neutron of the run, read at depth n_generation (or
        ``depth``).

        Parameters
        ----------
        target, depth, cross_sections
            As for :meth:`probe_importance`
        energies : float or Iterable of float
            Photon energies [eV]

        Returns
        -------
        numpy.ndarray of uncertainties.UFloat
            One value per energy, with the batch standard deviation

        """
        self._check_probes()
        energies, num, den = self._worth_batches(target, energies, depth,
                                                 cross_sections)
        n_f = len(self.probe_fission_nuclides)
        fws = self.probe_fission_weight[:, :n_f].sum(axis=1)
        n = self._batch_particles
        return np.array([_delta(lambda a, b, c: n / c * a / b,
                                [num[i], den, fws])
                         for i in range(energies.size)])

    def probe_importances(self, target, depth=None, rtol=0.01, floor=1.0e-3,
                          e_max=None, cross_sections=None, reactions=False):
        """:meth:`probe_importance` for every fissioning-nuclide bin, and with
        ``reactions`` for every probed reaction too.

        Returns
        -------
        dict of str to openmc.ProbeImportance
            One linearly interpolable table per nuclide bin

        """
        self._check_probes()
        target = self._resolve_targets(target, cross_sections)
        names = self._probe_bin_names if reactions else \
            self.probe_fission_nuclides
        return {n: self.probe_importance(target, nuclide=n, depth=depth,
                                         rtol=rtol, floor=floor, e_max=e_max)
                for n in names}

    def _resolve_targets(self, target, cross_sections=None):
        """The photoneutron target(s) of probe_importance: one
        PhotoneutronTarget, or a dict from target bin to PhotoneutronTarget
        when the photoneutrons were tallied by target."""
        import warnings
        from openmc.photoneutron_probes import PhotoneutronTarget

        def single(t):
            return t if isinstance(t, PhotoneutronTarget) else \
                PhotoneutronTarget.from_material(t, cross_sections)

        if not isinstance(target, dict):
            return single(target)
        bins = self.probe_targets
        if bins == ['all']:
            if len(target) != 1:
                raise ValueError(
                    'The calculation did not tally the photoneutrons by '
                    "target: set adjoint_populations['photoneutron_targets'] "
                    'to name them, or give a single target.')
            return single(next(iter(target.values())))
        named = [b for b in bins if b != 'other']
        unknown = set(target) - set(bins)
        if unknown:
            raise ValueError(f'No photoneutron target bin {sorted(unknown)}: '
                             f'{bins}.')
        missing = [b for b in named if b not in target]
        if missing:
            raise ValueError(f'No medium given for the photoneutron target '
                             f'bins {missing}.')
        out = {}
        for b in bins:
            if b not in target:
                # 'other' left out: report its share of the probe weight
                t = bins.index(b)
                w = self.probe_weight_by_target[..., t, :, :].sum()
                if self.ray_weight_by_target is not None:
                    w += self.ray_weight_by_target[..., t, :].sum()
                total = self.probe_weight.sum() + (
                    0.0 if self.ray_weight is None else self.ray_weight.sum())
                if w > 0.0:
                    warnings.warn(
                        f"The 'other' photoneutron target bin holds "
                        f"{w / total:.3%} of the probe weight and no medium was "
                        'given for it: it is left out.')
                continue
            t = target[b]
            if not isinstance(t, PhotoneutronTarget):
                if b == 'other':
                    t = PhotoneutronTarget.from_material(
                        t, cross_sections, exclude=named)
                else:
                    t = PhotoneutronTarget.from_material(
                        t, cross_sections, nuclides=[b])
            out[b] = t
        return out

    def export_photon_importance(self, path, target, depth=None, rtol=1.0e-3,
                                 floor=1.0e-3, e_max=None,
                                 cross_sections=None, chain_file=None):
        """Write the photon importance of every fissioning-nuclide bin and
        probed reaction, the bins' fission fractions and the reactions per
        fission to an HDF5 file, for folding with delayed-photon sources
        outside OpenMC (e.g. glowup).

        The file holds, at the root, the attributes ``filetype``
        ('photon_importance'), ``version`` (1, 1), ``nuclides`` (the bin
        names, 'other' for every fissioning nuclide not named), ``depth``,
        ``n_batches``, ``keff``, ``keff_std_dev`` (when known) and
        ``threshold`` (of the photoneutron target, the lowest of the
        targets' [eV]); the datasets ``fission_importance`` [batch], the fission-root
        importance I_F of each batch, ``delayed_importance`` [batch, group],
        the delayed-root importance of each delayed group, and
        ``fission_lifetime`` [batch], the lifetime-weighted fission-root sum
        T_F, so that beta_eff = mean(delayed_importance) / mean(I_F) and the
        generation time mean(T_F) / (k mean(I_F)) pair with the importance
        batch by batch; and one group per bin, ``nuclides/<name>``, with

        - ``energy`` [eV]: a grid on which linear interpolation of the
          importance is within rtol of the rebuilt function;
        - ``importance``, ``std_dev``: the importance I_j(E) on the grid,
          the photoneutron reactivity (per unit fission-neutron importance)
          that a photon line of unit intensity per fission of the bin's
          nuclides adds, and its batch standard deviation;
        - ``batch_numerator`` [batch, energy]: its per-batch numerators, so
          that I_j(E) = mean(batch_numerator) / mean(fission_importance)
          over any set of batches;
        - ``fission_weight`` [batch]: the collision estimate of the bin's
          fissions per batch, with the attribute ``fission_fraction``, the
          bin's share of all fissions;
        - ``comb_error`` [energy], if the run used the comb check: the
          rays' comb's estimated relative error of the importance on the
          grid (signed: the importance is about the true one times one
          plus it; a third of the two-comb difference, :meth:`comb_check`),
          interpolated from the ray lines.

        and the attribute ``reactions`` (the probed reactions' labels, e.g.
        'Al27(n,gamma)'), with one group per probed reaction,
        ``reactions/<label>``: ``energy``, ``importance``, ``std_dev`` and
        ``batch_numerator`` as above, per reaction at the reaction's sites;
        ``reaction_weight`` [batch], the collision estimate of its reactions;
        the attributes ``nuclide``, ``mt`` and ``reactions_per_fission``; and,
        where the depletion chain has the reaction (never fission),
        ``products`` and ``branching_ratio``, what one reaction makes in each
        ground or isomeric state (:meth:`reaction_branching`), with the
        attribute ``branching_source`` 'chain' (else 'none').

        A delayed-photon source S_j(E) per fission of bin j then gives
        beta_ph = sum_j integral S_j(E) I_j(E) dE; I_j / fission_fraction is
        the importance of one photon born at an average fission of the bin.
        Likewise S_r(E) per reaction r (the photons of what it makes, per
        atom made) adds integral S_r(E) I_r(E) dE, and I_r /
        reactions_per_fission is the importance of one photon born at an
        average site of the reaction.

        Parameters
        ----------
        path : str or os.PathLike
            File to write
        target : openmc.PhotoneutronTarget or openmc.Material, or dict
            The medium (or, by photoneutron target, the media) that makes
            the photoneutrons, as for :meth:`probe_importance`
        depth : int, optional
            Depth at which the importance is read; n_generation if None
        rtol : float
            Tolerance of linear interpolation of the tables
        floor : float
            Fraction of the largest importance below which the tolerance is
            absolute
        e_max : float, optional
            Top of the tables [eV]; the highest line if None
        cross_sections : str or os.PathLike, optional
            cross_sections.xml for a material target
        chain_file : str or os.PathLike, optional
            Depletion chain giving the probed reactions' products and their
            branching ratios; openmc.config['chain_file'] if None. Without
            either, the products are left to the folding code, with a
            warning.

        """
        import warnings
        import h5py
        import openmc
        from openmc import __version__
        self._check_probes()
        target = self._resolve_targets(target, cross_sections)
        d = self._depth(depth)
        tables = self.probe_importances(target, depth=d, rtol=rtol,
                                        floor=floor, e_max=e_max,
                                        reactions=True)
        names = self.probe_fission_nuclides
        n_f = len(names)
        fw = self.probe_fission_weight
        total = fw[:, :n_f].sum()
        branching = {}
        if self.probe_reactions:
            if chain_file is None and \
                    openmc.config.get('chain_file') is None:
                warnings.warn('No depletion chain: the probed reactions\' '
                              'products and isomeric branching are not '
                              'written.')
            else:
                branching = self.reaction_branching(chain_file)
        with h5py.File(path, 'w') as f:
            f.attrs['filetype'] = np.bytes_('photon_importance')
            f.attrs['version'] = np.array([1, 1])
            f.attrs['openmc_version'] = np.bytes_(__version__)
            f.attrs['nuclides'] = np.array([n.encode() for n in names])
            f.attrs['depth'] = d
            f.attrs['n_batches'] = self.n_batches
            f.attrs['keff'] = self.keff
            if self.keff_std_dev is not None:
                f.attrs['keff_std_dev'] = self.keff_std_dev
            f.attrs['threshold'] = tables[names[0]].threshold
            f.attrs['rtol'] = rtol
            f.attrs['floor'] = floor
            f['fission_importance'] = tables[names[0]]._fission
            f['delayed_importance'] = self.weight[:, CLASS_DELAYED, 1:, d]
            f['fission_lifetime'] = \
                self.weight_t0[:, CLASS_FISSION, :, d].sum(axis=1)
            for j, name in enumerate(names):
                imp = tables[name]
                g = f.create_group(f'nuclides/{name}')
                g['energy'] = imp.energy
                g['importance'] = imp.mean
                g['std_dev'] = imp.std_dev
                g['batch_numerator'] = imp._batch_numerators(imp.energy)
                g['fission_weight'] = fw[:, j]
                g.attrs['fission_fraction'] = \
                    fw[:, j].sum() / total if total > 0 else 0.0
                self._write_comb_error(g, imp.energy, name, d)
            # The probed reactions: importance per reaction at their sites,
            # carrying the reactions per fission
            f.attrs['reactions'] = np.array(
                [r.encode() for r in self.probe_reactions], dtype='S')
            for k, label in enumerate(self.probe_reactions):
                j = n_f + k
                imp = tables[label]
                nuclide, mt = self.probe_reaction_mt[label]
                g = f.create_group(f'reactions/{label}')
                g.attrs['nuclide'] = np.bytes_(nuclide)
                g.attrs['mt'] = mt
                g['energy'] = imp.energy
                g['importance'] = imp.mean
                g['std_dev'] = imp.std_dev
                g['batch_numerator'] = imp._batch_numerators(imp.energy)
                g['reaction_weight'] = fw[:, j]
                self._write_comb_error(g, imp.energy, label, d)
                g.attrs['reactions_per_fission'] = \
                    fw[:, j].sum() / total if total > 0 else 0.0
                made = branching.get(label)
                g.attrs['branching_source'] = np.bytes_(
                    'chain' if made else 'none')
                if made:
                    g['products'] = np.array([n.encode() for n in made],
                                             dtype='S')
                    g['branching_ratio'] = np.array(list(made.values()))

    def _write_comb_error(self, group, energy, name, depth):
        """The comb check's error of a bin's table, if the run checked."""
        if not self.ray_comb_check:
            return
        try:
            check = self.comb_check(nuclide=name, depth=depth)
        except ValueError:
            return
        err = _comb_error_on(energy, check)
        if err is not None:
            group['comb_error'] = err
            group['comb_error_std_dev'] = _comb_error_std_dev_on(energy,
                                                                 check)

    def photoneutron_reactivity(self, depth=None):
        """Reactivity added by the photoneutrons, 1/k - 1/k'."""
        self._check_photoneutrons()
        return self._estimate(lambda m: m['I_P'] / m['I_F'], depth)

    def keff_with_photoneutrons(self, depth=None):
        """k' of the system with photoneutrons transported."""
        self._check_photoneutrons()
        k = self.keff
        return self._estimate(
            lambda m: k / (1.0 - k * m['I_P'] / m['I_F']), depth)

    def _check_perturbed(self):
        self._check_photoneutrons()
        if not self.perturbed_importance:
            raise ValueError(
                'The change of beta_eff and of the generation time needs the '
                'change of the importance function: run with '
                "adjoint_populations['perturbed_importance'] = True.")

    def _perturbed(self, m, d):
        """Importance sums with photoneutron branches, less the growth the
        branches add to every tree. Branches do not branch, so over the d - 1
        generations that make photons a tree grows by 1 + (d - 1) k drho to
        first order; iterated fission probability with photoneutrons in the
        chain removes that growth by dividing by k' at every fission."""
        k = self.keff
        g = 1.0 + (d - 1) * k * m['I_P'] / m['I_F']
        return ((m['I_F'] + m['B_F']) / g, (m['I_Dg'] + m['B_Dg']) / g,
                (m['T_F'] + m['BT_F']) / g)

    def _beta_pn(self, m, d):
        k = self.keff
        I_F, I_D, _ = self._perturbed(m, d)
        return (I_D + k * m['I_Pg']) / (I_F + k * m['I_P'])

    def _gen_time_pn(self, m, d):
        k = self.keff
        kp = k / (1.0 - k * m['I_P'] / m['I_F'])
        I_F, _, T_F = self._perturbed(m, d)
        return (T_F + k * m['T_P']) / (kp * (I_F + k * m['I_P']))

    def beta_eff_with_photoneutrons(self, group=None, depth=None):
        """Effective delayed-neutron fraction with photoneutrons transported,
        using the expected-value delayed roots."""
        self._check_perturbed()
        d = self._depth(depth)
        return self._estimate(lambda m: self._beta_pn(m, d), depth, group)

    def delta_beta_eff(self, group=None, depth=None):
        """Change in beta_eff due to the photoneutrons."""
        self._check_perturbed()
        d = self._depth(depth)
        return self._estimate(
            lambda m: self._beta_pn(m, d) - m['I_Dg'] / m['I_F'], depth, group)

    def generation_time_with_photoneutrons(self, depth=None):
        """Generation time with photoneutrons transported [s]."""
        self._check_perturbed()
        d = self._depth(depth)
        return self._estimate(lambda m: self._gen_time_pn(m, d), depth)

    def delta_generation_time(self, depth=None):
        """Change in generation time due to the photoneutrons [s]."""
        self._check_perturbed()
        k = self.keff
        d = self._depth(depth)
        return self._estimate(
            lambda m: self._gen_time_pn(m, d) - m['T_F'] / (k * m['I_F']),
            depth)

    # -------------------------------------------------------------------------

    def detector_response(self, tally, score=0, nuclide=0, bins=None):
        """Per-batch detector responses of a detector tally, by root category
        and origin, summed over the selected bins of its other filters.

        Parameters
        ----------
        tally : openmc.Tally
            A detector tally read from the same statepoint
        score : int or str
            Score, by index or name
        nuclide : int or str
            Nuclide, by index or name
        bins : dict, optional
            Bins to keep of the tally's other filters, summed; filters not
            listed are summed over all their bins. Keys are a filter of the
            tally, its class or its ID; values are a bin index, a sequence of
            indices, or a boolean mask over the filter's bins. For a
            :class:`openmc.MeshFilter` the mask may also have the mesh's
            shape (``mesh.dimension``), e.g. ``mesh.centroids`` tested for a
            region. For example, the thermal group of an energy filter in a
            ring of a cylindrical mesh::

                r = mesh_filter.mesh.centroids[..., 0]   # for a RegularMesh
                pops.detector_response(tally, bins={
                    openmc.EnergyFilter: 0,
                    openmc.MeshFilter: (r > 60.0) & (r < 77.0)})

        Returns
        -------
        openmc.DetectorResponse
            With :attr:`DetectorResponse.labels` naming the bin when one bin
            of each selected filter is kept, as :meth:`detector_responses`
            names it

        """
        import openmc
        if tally.id not in self.detector_batch_values:
            raise ValueError(f'Tally {tally.id} has no per-batch detector '
                             'values in the statepoint.')
        if isinstance(score, str):
            score = tally.scores.index(score)
        if isinstance(nuclide, str):
            nuclide = tally.get_nuclide_index(nuclide)
        values = self.detector_batch_values[tally.id].reshape(
            (self.n_batches, tally.num_filter_bins, tally.num_nuclides,
             tally.num_scores))[:, :, nuclide, score]
        shape = [f.num_bins for f in tally.filters]
        values = values.reshape([self.n_batches] + shape)
        i_root = [isinstance(f, openmc.AdjointRootFilter)
                  for f in tally.filters].index(True)
        selection = []
        for key, sel in (bins or {}).items():
            j = self._filter_index(tally, key)
            if j == i_root:
                raise ValueError('The AdjointRootFilter bins are the result; '
                                 'select only other filters.')
            mask = self._bin_mask(tally.filters[j], sel)
            selection.append((tally.filters[j], mask))
            values = np.compress(mask, values, axis=j + 1)
            shape[j] = int(mask.sum())
        values = np.moveaxis(values, i_root + 1, 1)
        values = values.reshape(self.n_batches, shape[i_root], -1).sum(axis=2)
        resp = DetectorResponse(
            values.reshape(self.detector_source.shape), self, tally=tally,
            selection=selection, score=tally.scores[score],
            nuclide=tally.nuclides[nuclide])
        # a single bin of every selected filter is named as
        # detector_responses names it
        if selection and all(m.sum() == 1 for _, m in selection):
            for f, m in selection:
                resp.labels.update(_bin_labels(
                    f, int(np.flatnonzero(m)[0]),
                    self.__dict__.setdefault('_centroids', {})))
        return resp

    def detector_responses(self, tally, skip_empty=True, **kwargs):
        """The detector response of every bin of a detector tally's binned
        filters (those with more than one bin, other than the
        AdjointRootFilter), e.g. every mesh element, for a map of the
        direct share.

        Parameters
        ----------
        tally : openmc.Tally
            A detector tally read from the same statepoint
        skip_empty : bool
            Leave out bins without any response (no detector there)
        **kwargs
            score and nuclide, as for :meth:`detector_response`

        Yields
        ------
        openmc.DetectorResponse
            With :attr:`DetectorResponse.labels` naming its bin: for a
            :class:`openmc.MeshFilter` the indices 'i', 'j', 'k' and the
            centroid 'x', 'y', 'z'; for another filter, its class name and
            the bin. The indices count from 0, as numpy indexes
            ``mesh.centroids``; the MeshFilter's own bins count from 1.
            Nothing if the tally has no binned filter.

        """
        import itertools
        import warnings
        import openmc
        fs = [f for f in tally.filters if f.num_bins > 1 and
              not isinstance(f, openmc.AdjointRootFilter)]
        if not fs:
            return
        for idx in itertools.product(*(range(f.num_bins) for f in fs)):
            resp = self.detector_response(tally, bins=dict(zip(fs, idx)),
                                          **kwargs)
            if skip_empty and not resp.values.any():
                continue
            yield resp

    @staticmethod
    def _filter_index(tally, key):
        """Position in the tally of a filter given as instance, class or ID."""
        for j, f in enumerate(tally.filters):
            if (f is key or (isinstance(key, type) and isinstance(f, key))
                    or (isinstance(key, int) and f.id == key)):
                return j
        raise ValueError(f'Tally {tally.id} has no filter matching {key!r}.')

    @staticmethod
    def _bin_mask(f, sel):
        """Boolean mask over a filter's bins from an index, indices or mask."""
        import openmc
        n = f.num_bins
        sel = np.asarray(sel)
        if sel.dtype == bool:
            if isinstance(f, openmc.MeshFilter) and sel.shape == tuple(
                    f.mesh.dimension):
                sel = sel.ravel(order='F')
            if sel.size != n:
                raise ValueError(f'A mask over filter {f.id} needs {n} '
                                 f'entries, not {sel.size}.')
            return sel.ravel()
        mask = np.zeros(n, dtype=bool)
        mask[np.atleast_1d(sel).astype(int)] = True
        return mask

    def depth_curve(self, quantity, **kwargs):
        """A quantity at every depth 1..n_generation, to check that the
        importance has converged by the last depth.

        Parameters
        ----------
        quantity : str
            Name of one of this object's estimator methods, e.g. 'beta_eff'
        **kwargs
            Passed to the method

        Returns
        -------
        list of uncertainties.UFloat

        """
        method = getattr(self, quantity)
        return [method(depth=d, **kwargs)
                for d in range(1, self.n_generation + 1)]


class DetectorResponse:
    """Detector response per unit source weight, per batch, by the category
    of the detector trees' roots and the mesh element of their origin.

    The detector trees are the non-multiplying response: the detector signal
    a neutron born at the origin causes before it is absorbed or leaks,
    fission counting as absorption. Folding it with a transient's sources,
    prompt fission neutrons and the delayed-neutron and photoneutron
    precursors' decay rates by origin, gives the signal split by what emitted
    the neutrons.

    Parameters
    ----------
    values : numpy.ndarray
        Response per unit source weight, [batch, category, origin]
    populations : openmc.AdjointPopulations
        The side populations it came from

    Attributes
    ----------
    values : numpy.ndarray
        Response per unit source weight, [batch, category, origin]
    source : numpy.ndarray
        Source weight of each batch, summed over its generations, [batch,
        category, origin]
    tally : openmc.Tally or None
        The detector tally it was read from
    selection : list of (openmc.Filter, numpy.ndarray)
        The selected bins: each filter of the tally with a bin mask
    score : str or None
        The tally score read
    nuclide : str or None
        The tally nuclide read
    labels : dict
        Names of the selected bin, from
        :meth:`AdjointPopulations.detector_responses`

    """

    def __init__(self, values, populations, tally=None, selection=(),
                 score=None, nuclide=None):
        self.values = np.asarray(values, float)
        self._pops = populations
        self.source = populations.detector_source
        off_pn, off_probe, off_ray, n_cat = populations.detector_categories
        self._off_pn, self._off_probe, self._off_ray = off_pn, off_probe, off_ray
        self._n_cat = n_cat
        self._off_rayc = populations.detector_coarse_offset
        self.tally = tally
        self.selection = list(selection)
        self.score = score
        self.nuclide = nuclide
        self.labels = {}

    @property
    def n_batches(self):
        return self.values.shape[0]

    @property
    def n_origins(self):
        return self.values.shape[2]

    @property
    def populations(self):
        """The :class:`AdjointPopulations` this response was read from."""
        return self._pops

    def fission_weights(self):
        """Share of the probe lines' fission weight emitted in each
        fissioning-nuclide bin and origin element: the weights that mix
        their photon importances into the response to a photon born at an
        average fission.

        Returns
        -------
        numpy.ndarray
            Shape (fissioning-nuclide bins, origins), summing to one

        """
        pops = self._pops
        n_f = len(pops.probe_fission_nuclides)
        K, T = len(pops.probe_energies), len(pops.probe_targets)
        # the first probe line's category of each bin carries its weight
        w = np.array([[self.source[:, self._off_probe + 3 * (j * K * T),
                                   o].mean()
                       for o in range(self.n_origins)] for j in range(n_f)])
        if w.sum() <= 0.0:
            raise ValueError('The detector trees have no probe source.')
        return w / w.sum()

    def _mean(self, x):
        n = x.shape[0]
        m = x.mean(axis=0)
        s = x.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else \
            np.full_like(m, np.nan)
        return np.array([ufloat(a, b) for a, b in zip(m.ravel(), s.ravel())]
                        ).reshape(m.shape)

    def category(self, index):
        """Response per unit source weight of one category, per origin.

        Returns
        -------
        numpy.ndarray of uncertainties.UFloat

        """
        return self._mean(self.values[:, index, :])

    @property
    def prompt(self):
        """Response per prompt fission neutron, per origin"""
        return self.category(0)

    def delayed(self, group):
        """Response per delayed neutron of a group (1 to 8), per origin"""
        if not 1 <= group < self._off_pn:
            raise ValueError(f'No delayed group {group}.')
        return self.category(group)

    @property
    def photoneutrons(self):
        """Response per driver photoneutron, [photoneutron bin, origin]: one
        bin per energy group and fissioning-nuclide bin, and a last one for
        those outside the groups (a single bin without groups)"""
        return self._mean(self.values[:, self._off_pn:self._off_probe, :])

    def signal(self):
        """Steady-state detector signal per source particle by category,
        summed over the origins: per batch, response times source weight,
        normalized like the tallies. The probe and ray lines are not sources
        of their own; fold them with :meth:`photon_importance`.

        Returns
        -------
        dict of str to uncertainties.UFloat
            'prompt', 'delayed 1' to 'delayed 8' (those with a source),
            'photoneutrons' and 'total'

        """
        n = self._pops._batch_particles
        if n is None:
            raise ValueError('The number of particles is unknown.')
        s = (self.values * self.source).sum(axis=2) / n
        parts = {'prompt': s[:, 0]}
        for g in range(1, self._off_pn):
            if self.source[:, g].any():
                parts[f'delayed {g}'] = s[:, g]
        if self._off_probe > self._off_pn:
            parts['photoneutrons'] = s[:, self._off_pn:self._off_probe].sum(
                axis=1)
        parts['total'] = sum(v for k, v in parts.items())
        return {k: self._mean(v[:, None])[0] for k, v in parts.items()}

    def photon_importance(self, target, nuclide=None, origin=0, rtol=0.01,
                          floor=1.0e-3, e_max=None, cross_sections=None):
        """Detector response to a photon born at a fission event, as a
        function of its energy, rebuilt from the probe (and ray) lines as
        :meth:`AdjointPopulations.probe_importance` rebuilds the fission
        importance.

        Its :meth:`openmc.ProbeImportance.fold` of a gamma source per fission
        is the detector response per unit fission weight (w/k
        sigma_f/sigma_t) of the nuclide bin at the origin, with batch
        statistics that keep the correlation of the lines. For a probed
        reaction's bin, the photon is born at the reaction's sites and the
        response is per unit reaction weight (w/k sigma_x/sigma_t).

        Parameters
        ----------
        target : openmc.PhotoneutronTarget or openmc.Material, or dict
            Cross sections of the medium that makes the photoneutrons, or,
            with the photoneutrons tallied by target, a dict of media as for
            :meth:`AdjointPopulations.probe_importance`
        nuclide : str, optional
            Fissioning-nuclide bin or probed reaction (e.g.
            'Al27(n,gamma)'); may be omitted if there is only one bin
        origin : int
            Origin mesh element
        rtol, floor, e_max, cross_sections
            As for :meth:`AdjointPopulations.probe_importance`

        Returns
        -------
        openmc.ProbeImportance

        """
        from openmc.photoneutron_probes import ProbeImportance
        pops = self._pops
        pops._check_probes()
        target = pops._resolve_targets(target, cross_sections)
        j = pops._probe_bin(nuclide)
        K = len(pops.probe_energies)
        T = len(pops.probe_targets)
        v = self.values[:, :, origin]
        # [batch, line, target, label] and [batch, ray line, target]
        probe = v[:, self._off_probe:self._off_ray].reshape(
            self.n_batches, -1, K, T, 3)[:, j]
        rays = self._off_rayc > self._off_ray
        if rays:
            KR = len(pops.ray_photon_energies)
            ray = v[:, self._off_ray:self._off_rayc].reshape(
                self.n_batches, -1, KR, T)[:, j]
        ones = np.ones(self.n_batches)
        name = pops._probe_bin_names[j]

        def parts(sel):
            p = probe[:, :, sel].sum(axis=2) if isinstance(sel, slice) \
                else probe[:, :, sel]
            r = (ray[:, :, sel].sum(axis=2) if isinstance(sel, slice)
                 else ray[:, :, sel]) if rays else None
            direct = p[:, :, 1] if rays else p[:, :, 0] + p[:, :, 1]
            return direct, p[:, :, 2], r

        if isinstance(target, dict):
            direct, scattered, ray_direct = {}, {}, {}
            for key in target:
                direct[key], scattered[key], ray_direct[key] = \
                    parts(pops.probe_targets.index(key))
        else:
            direct, scattered, ray_direct = parts(slice(None))
        return ProbeImportance(
            pops.probe_energies, direct, scattered, ones, target, rtol=rtol,
            floor=floor, e_max=e_max, name=name,
            ray_lines=pops.ray_photon_energies if rays else None,
            ray_direct=ray_direct if rays else None)

    def _fission_reading_batches(self):
        n = self._pops._batch_particles
        if n is None:
            raise ValueError('The number of particles is unknown.')
        s = (self.values * self.source).sum(axis=2) / n
        return s[:, :self._off_pn].sum(axis=1)

    def fission_reading(self, tally=None, score=None, nuclide=None):
        """Reading of one generation of fission neutrons (prompt and
        delayed) per fission neutron of the run, r: the detector trees'
        steady-state signal of the fission neutrons, as an ordinary tally
        of the same detector gives it, normalized like the tallies.

        Parameters
        ----------
        tally : openmc.Tally, optional
            An ordinary tally of the same detector to read r from instead
            (usually less noisy): restricted to the response's selected
            bins, each matched to the tally's equal filter (same type and
            bins, and mesh), and summed over the rest of its bins
        score : str or int, optional
            Score of ``tally`` to read, by name or index; by default the one
            this response was read with (or the tally's only score, for a
            response that does not know its own)
        nuclide : str or int, optional
            Nuclide of ``tally`` to read, likewise

        Returns
        -------
        uncertainties.UFloat
            With a tally, the standard deviation of a sum over several bins
            is the sum of the bins' standard deviations, an upper bound, as
            the bins are scored by the same histories and the tally keeps no
            covariance between them. It can be a loose one: between 1
            (bins that rise and fall together) and about sqrt(N) times the
            true one for N independent bins; in one test model 2.4 times
            over 40 energy bins, 8 times over a 6x6x6 mesh and 22 times over
            both. Give a tally whose kept bins are one, e.g.
            the same detector without its energy or mesh filter (not
            ``tally.summation(...)``, whose standard deviation takes the
            bins as independent and so is too small).

        """
        if tally is None:
            r = self._fission_reading_batches()
            return self._mean(r[:, None])[0]
        def pick(given, own, names, what):
            # by name or index; else the response's own, or the tally's
            # only one for a response that does not know its own
            if isinstance(given, (bool, np.bool_)):
                raise TypeError(f'{what}= takes a name or an index, not '
                                f'{given!r}')
            if given is None and own is None and len(names) > 1:
                raise ValueError(
                    f'Tally {tally.id} has several {what}s ({names}) and the '
                    f'response does not know its own; give {what}=.')
            if given is None:
                given = own
            if given is None and len(names) == 1:
                given = names[0]
            if isinstance(given, (int, np.integer)) and \
                    -len(names) <= given < len(names):
                given = names[given]
            return given

        score = pick(score, self.score, list(tally.scores), 'score')
        nuclide = pick(nuclide, self.nuclide, list(tally.nuclides),
                       'nuclide')
        if score is None or score not in tally.scores:
            raise ValueError(f'Tally {tally.id} has no score {score!r} '
                             f'(it has {tally.scores}); give score=.')
        if nuclide is None or nuclide not in tally.nuclides:
            raise ValueError(f'Tally {tally.id} has no nuclide {nuclide!r} '
                             f'(it has {tally.nuclides}); give nuclide=.')
        i_s = tally.scores.index(score)
        i_n = tally.get_nuclide_index(nuclide)
        shape = [f.num_bins for f in tally.filters]
        m = np.asarray(tally.mean)[:, i_n, i_s].reshape(shape)
        sd = np.asarray(tally.std_dev)[:, i_n, i_s].reshape(shape)
        for f, mask in self.selection:
            k = next((k for k, g in enumerate(tally.filters) if g == f),
                     None)
            if k is None:
                raise ValueError(
                    f'Tally {tally.id} has no filter equal to the selected '
                    f'{type(f).__name__} (same type and bins).')
            m = np.compress(mask, m, axis=k)
            sd = np.compress(mask, sd, axis=k)
        return ufloat(float(m.sum()), float(sd.sum()))

    def _direct_tables(self, target, rtol=0.01, floor=1.0e-3, e_max=None,
                       cross_sections=None):
        """Per fissioning-nuclide bin: (energy grid, per-batch numerators
        [batch, energy], share of the fissions), the response to a photon
        born at a fission of the bin mixed over the origins by their
        fission weight; the threshold is that of the lowest table."""
        pops = self._pops
        w = self.fission_weights()
        tables, threshold = {}, np.inf
        for j, name in enumerate(pops.probe_fission_nuclides):
            parts = [(w[j, o], self.photon_importance(
                          target, nuclide=name, origin=o, rtol=rtol,
                          floor=floor, e_max=e_max,
                          cross_sections=cross_sections))
                     for o in range(self.n_origins) if w[j, o] > 0.0]
            if not parts:
                continue
            thr = min(P.threshold for _, P in parts)
            threshold = min(threshold, thr)
            grid = np.unique(np.concatenate([P.energy for _, P in parts]))
            grid = grid[grid > thr]
            num = sum(wo * P._batch_numerators(grid) for wo, P in parts)
            tables[name] = (grid, num, float(w[j].sum()))
        if not tables:
            raise ValueError('The detector trees have no probe source.')
        return tables, threshold

    def export_photon_importance(self, path, target, rtol=0.01,
                                 floor=1.0e-3, e_max=None,
                                 cross_sections=None, reading=None):
        """Write the detector's response to a photon born at a fission, as
        a photon importance file (the format of
        :meth:`AdjointPopulations.export_photon_importance`), for folding
        with delayed-photon sources outside OpenMC (e.g. glowup).

        Each fissioning-nuclide bin's table, ``nuclides/<name>``, holds the
        direct detector reading of one photon's photoneutrons (before any
        fission), mixed over the origin elements by their fission weight
        (:meth:`fission_weights`) and carrying the bin's share of the
        fissions as ``fission_fraction``, with its per-batch numerators.
        ``fission_importance`` is one in every batch, so a fold of a
        delayed-photon source per fission of each bin gives the direct
        reading per fission of the run. The file adds, at the root, the
        attributes ``source`` ('detector_response') and
        ``fission_neutrons_per_fission`` (nu, to turn a reading per fission
        into one per fission neutron) and the dataset ``fission_reading``
        [batch], the reading of one generation of fission neutrons per
        fission neutron (:meth:`fission_reading`), paired with the tables
        batch by batch. ``depth`` is 0 and there are no delayed-importance,
        lifetime or reaction datasets. ``keff_std_dev`` is the run's keff
        standard deviation, when known; ``labels`` (JSON) names the
        response's bin (:attr:`labels`); a ``reading`` given here is written
        as the attributes ``reading`` and ``reading_std_dev``, to use instead
        of ``fission_reading``. If the run used the comb check, each table
        has ``comb_error``, the comb's estimated relative error of the
        reading (:meth:`comb_check`), as in the importance's file.

        Parameters
        ----------
        path : str or os.PathLike
            File to write
        target, cross_sections
            As for :meth:`photon_importance`
        rtol, floor, e_max
            As for :meth:`photon_importance`
        reading : float or uncertainties.UFloat, optional
            r from elsewhere, e.g. ``self.fission_reading(tally)`` of an
            ordinary tally

        """
        import json
        import h5py
        from openmc import __version__
        pops = self._pops
        tables, threshold = self._direct_tables(
            target, rtol=rtol, floor=floor, e_max=e_max,
            cross_sections=cross_sections)
        nb = self.n_batches
        fw = pops.probe_fission_weight
        index = {n: j for j, n in enumerate(pops.probe_fission_nuclides)}
        keff = getattr(pops.keff, 'nominal_value', pops.keff)
        with h5py.File(path, 'w') as f:
            f.attrs['filetype'] = np.bytes_('photon_importance')
            f.attrs['version'] = np.array([1, 1])
            f.attrs['openmc_version'] = np.bytes_(__version__)
            f.attrs['source'] = np.bytes_('detector_response')
            f.attrs['nuclides'] = np.array([n.encode() for n in tables])
            f.attrs['depth'] = 0
            f.attrs['n_batches'] = nb
            f.attrs['keff'] = keff
            if pops.keff_std_dev is not None:
                f.attrs['keff_std_dev'] = pops.keff_std_dev
            f.attrs['labels'] = np.bytes_(json.dumps(self.labels))
            if reading is not None:
                f.attrs['reading'] = getattr(reading, 'nominal_value',
                                             reading)
                f.attrs['reading_std_dev'] = getattr(reading, 'std_dev', 0.0)
            f.attrs['threshold'] = threshold
            f.attrs['rtol'] = rtol
            f.attrs['floor'] = floor
            f['fission_importance'] = np.ones(nb)
            if pops._batch_particles is not None:
                f.attrs['fission_neutrons_per_fission'] = \
                    pops.fission_neutrons_per_fission
                f['fission_reading'] = self._fission_reading_batches()
            for name, (grid, num, frac) in tables.items():
                g = f.create_group(f'nuclides/{name}')
                g['energy'] = grid
                g['importance'] = num.mean(axis=0)
                g['std_dev'] = num.std(axis=0, ddof=1) / np.sqrt(nb) \
                    if nb > 1 else np.full(grid.size, np.nan)
                g['batch_numerator'] = num
                g['fission_weight'] = fw[:, index[name]]
                g.attrs['fission_fraction'] = frac
                if pops.ray_comb_check and self._off_rayc < self._n_cat:
                    try:
                        check = self.comb_check(name)
                        err = _comb_error_on(grid, check)
                    except ValueError:
                        err = None
                    if err is not None:
                        g['comb_error'] = err
                        g['comb_error_std_dev'] = \
                            _comb_error_std_dev_on(grid, check)

    def direct_response(self, target, energies, cross_sections=None):
        """Direct detector reading per photon born at a fission: the
        reading of its photoneutrons before any fission, mixed over the
        fissioning-nuclide bins and the origin elements by their fission
        weight (:meth:`photon_importance` folded with one photon).

        Parameters
        ----------
        target, cross_sections
            As for :meth:`photon_importance`
        energies : float or Iterable of float
            Photon energies [eV]

        Returns
        -------
        numpy.ndarray of uncertainties.UFloat

        """
        energies, d = _detector_direct_batches(self, target, energies,
                                               cross_sections)
        return np.array([_delta(lambda a: a, [d[i]])
                         for i in range(energies.size)])

    def _line_totals(self, j, origin, coarse=False):
        """Per batch, the reading at each ray line of probe bin j and an
        origin: the rays' (read with the comb, or the coarse comb) plus the
        probes' collided parts, interpolated from the probe lines."""
        pops = self._pops
        K, T = len(pops.probe_energies), len(pops.probe_targets)
        KR = len(pops.ray_photon_energies)
        nb = self.n_batches
        v = self.values[:, :, origin]
        probe = v[:, self._off_probe:self._off_ray].reshape(
            nb, -1, K, T, 3)[:, j].sum(axis=2)
        collided = probe[:, :, 1] + probe[:, :, 2]
        lo, hi = (self._off_rayc, self._n_cat) if coarse else \
            (self._off_ray, self._off_rayc)
        ray = v[:, lo:hi].reshape(nb, -1, KR, T)[:, j].sum(axis=2)
        r = pops.ray_refinement
        i = np.arange(KR)
        k = i // r
        t = (i % r) / r
        k1 = np.minimum(k + 1, K - 1)
        return ray + collided[:, k] * (1.0 - t) + collided[:, k1] * t

    def comb_check(self, nuclide=None, tol=0.01):
        """Convergence check of the neutron comb the ray roots' detector
        trees start on (the rays' comb, or the detector trees' own), as
        :meth:`AdjointPopulations.comb_check` checks the importance: the
        reading per photon of each ray line with the comb's interpolation
        and with a coarse comb's, every other comb energy, from the same
        trees. The comb's own error is about a third of their difference
        (a half at a kink), and the verdicts are as there. With bins selected
        (:meth:`AdjointPopulations.detector_response`), the check is of the
        reading in those bins, e.g. one mesh element: the reading's energy
        dependence, and so the comb it needs, can vary by location.

        Parameters
        ----------
        nuclide : str, optional
            Fissioning-nuclide bin or probed reaction; the fissioning-nuclide
            bins mixed by their fission weight if None
        tol : float
            Relative error of the comb tolerated whatever the Monte Carlo
            error; a line's own Monte Carlo relative standard deviation,
            where larger, is tolerated instead
            (:meth:`AdjointPopulations.comb_check`)

        Returns
        -------
        dict
            As :meth:`AdjointPopulations.comb_check`
        """
        pops = self._pops
        if not pops.ray_comb_check or self._off_rayc >= self._n_cat:
            raise ValueError('The calculation did not use the comb check.')
        KR, T = len(pops.ray_photon_energies), len(pops.probe_targets)
        bins = range(len(pops.probe_fission_nuclides)) if nuclide is None \
            else [pops._probe_bin(nuclide)]
        fine = coarse = 0.0
        for j in bins:
            for o in range(self.n_origins):
                # the weight that emits the bin's lines at the origin
                w = self.source[:, self._off_ray + j * KR * T, o].mean()
                if w > 0.0:
                    fine = fine + w * self._line_totals(j, o)
                    coarse = coarse + w * self._line_totals(j, o, True)
        if np.isscalar(fine):
            raise ValueError('The detector trees have no ray source.')
        return _two_comb(pops.ray_photon_energies, fine, coarse, tol)

    def direct_share(self, target, k_shutdown, energies=None, reading=None,
                     cross_sections=None, k_operating=None, comb=True):
        """Direct photoneutron share of the detector reading after
        shutdown, per photon line, from this eigenvalue run of the critical
        state and the shut-down k.

        A photon of energy E born at a fission gives the detector D(E)
        through its photoneutrons (the detector trees) and, through their
        descendants in the shut-down core, assuming the rods leave the flux
        shape unchanged,

            F(E) = I(E) r k_s / (1 - k_s)

        with I(E) the photon's worth in fission neutrons
        (:meth:`AdjointPopulations.photon_worth`) and r the reading of one
        generation of fission neutrons (:meth:`fission_reading`). The share
        is D / (D + F). On a test core it was within about 30 % of the
        exact share of fixed-source runs, too high or too low depending on
        k_s: an estimate, not a bound.

        D, I and r do not depend on this run's k, so the formula holds
        for an operating model with k != 1 taken as it is. When the
        operating state is critical in fact and the model's k_op != 1 is a
        bias, give k_operating: the shut-down state's multiplication is then
        taken relative to it, k_s / k_op in place of k_s (a bias common to
        both models cancels). This is exact for a bias that scales the
        fission neutrons per fission alike in both models (the eigenvalue
        run's own normalization), and needs k_s from the same model, not a
        measured one.

        With the comb check (``photoneutron_ray_comb_check``), the comb's
        estimated error of D (:meth:`comb_check`) and of I
        (:meth:`AdjointPopulations.comb_check`) is in the standard
        deviations: each one variable, fully correlated over the lines
        (one comb interpolates them all), D's and I's independent.

        Parameters
        ----------
        target, cross_sections
            As for :meth:`photon_importance`
        k_shutdown : float or uncertainties.UFloat
            k of the shut-down core; its standard deviation, if given, is
            propagated
        k_operating : float or uncertainties.UFloat or 'run', optional
            The model's k of the operating state, which is critical in fact
            ('run': this run's k, with its standard deviation when
            known). None takes k_shutdown as it is.
        energies : float or Iterable of float, optional
            Photon energies [eV]; the probe lines if None
        reading : float or uncertainties.UFloat, optional
            r from an ordinary tally of the same detector (per source
            particle), in place of the detector trees'
        comb : bool
            Carry the comb's estimated error, where the run checked it

        Returns
        -------
        dict of str to numpy.ndarray
            'energy' [eV], and per energy as uncertainties.UFloat:
            'direct' (D), 'worth' (I), 'descendants' (F) and 'share'; and
            'comb_error_direct', 'comb_error_worth', the comb's estimated
            relative errors of D and I carried (zero without a check)

        """
        pops = self._pops
        if isinstance(k_operating, str):
            if k_operating != 'run':
                raise ValueError("k_operating must be a number or 'run'.")
            k_operating = pops.keff if pops.keff_std_dev is None else \
                ufloat(pops.keff, pops.keff_std_dev)
        ks = (float(getattr(k_shutdown, 'n', k_shutdown)),
              float(getattr(k_shutdown, 's', 0.0)))
        ko = (1.0, 0.0) if k_operating is None else \
            (float(getattr(k_operating, 'n', k_operating)),
             float(getattr(k_operating, 's', 0.0)))
        if not ko[0] > 0.0:
            raise ValueError(f'k_operating = {ko[0]}: give a positive k.')
        if not 0.0 < ks[0] / ko[0] < 1.0:
            raise ValueError(
                f'k_shutdown / k_operating = {ks[0] / ko[0]:.5f}: the '
                'shut-down state must be subcritical.')
        if energies is None:
            energies = pops.probe_energies
        energies, d = _detector_direct_batches(self, target, energies,
                                               cross_sections)
        _, num, den = pops._worth_batches(target, energies, None,
                                          cross_sections)
        n_f = len(pops.probe_fission_nuclides)
        fws = pops.probe_fission_weight[:, :n_f].sum(axis=1)
        n = pops._batch_particles
        # r per batch from the detector trees, or an independent value
        if reading is None:
            r_cols, extra = [self._fission_reading_batches()], ()
        else:
            rv = getattr(reading, 'n', reading)
            rs = getattr(reading, 's', 0.0)
            r_cols, extra = [], ((float(rv), float(rs)),)
        extra += (ks, ko)

        # D, I and r from the batch means of the direct response, the
        # worth's numerator and denominator, the fission weight and r
        def D(a, b, c, e, r, k_s, k_o):
            return a

        def I(a, b, c, e, r, k_s, k_o):
            return n / e * b / c

        def F(*v):
            k = v[5] / v[6]
            return I(*v) * v[4] * k / (1.0 - k)

        def S(*v):
            return D(*v) / (D(*v) + F(*v))

        def parts(i):
            cols = [d[i], num[i], den, fws] + r_cols
            return tuple(_delta(f, cols, extra) for f in (D, I, F, S))

        res = [parts(i) for i in range(energies.size)]
        out = {'energy': energies,
               'direct': np.array([r[0] for r in res]),
               'worth': np.array([r[1] for r in res]),
               'descendants': np.array([r[2] for r in res]),
               'share': np.array([r[3] for r in res])}

        # the comb's errors: one variable each for D and I, so that they
        # are correlated over the lines and between D, I, F and the share
        eps = {'d': np.zeros(energies.size), 'i': np.zeros(energies.size)}
        if comb and pops.ray_comb_check and self._off_rayc < self._n_cat:
            for side, check in (('d', self.comb_check),
                                ('i', pops.comb_check)):
                try:
                    e = _comb_error_on(energies, check())
                except ValueError:
                    e = None
                if e is not None:
                    eps[side] = e
        eps_d, eps_i = eps['d'], eps['i']
        if eps_d.any() or eps_i.any():
            x_d = ufloat(0.0, 1.0, 'comb D')
            x_i = ufloat(0.0, 1.0, 'comb I')
            for i in range(energies.size):
                d_, w_, f_, s_ = (out[k][i] for k in
                                  ('direct', 'worth', 'descendants', 'share'))
                out['direct'][i] = d_ + d_.n * eps_d[i] * x_d
                out['worth'][i] = w_ + w_.n * eps_i[i] * x_i
                out['descendants'][i] = f_ + f_.n * eps_i[i] * x_i
                g = s_.n * (1.0 - s_.n)
                out['share'][i] = s_ + g * (eps_d[i] * x_d - eps_i[i] * x_i)
        out['comb_error_direct'] = eps_d
        out['comb_error_worth'] = eps_i
        return out


def _detector_direct_batches(resp, target, energies, cross_sections):
    """Per-batch direct response to a photon born at a fission, mixed over
    the fissioning-nuclide bins and the origin elements by the fission
    weight that emits the probe lines in each."""
    names = resp.populations.probe_fission_nuclides
    energies = np.atleast_1d(np.asarray(energies, float))
    w = resp.fission_weights()
    out = np.zeros((energies.size, resp.n_batches))
    for j, name in enumerate(names):
        for o in range(resp.n_origins):
            if w[j, o] == 0.0:
                continue
            P = resp.photon_importance(target, nuclide=name, origin=o,
                                       cross_sections=cross_sections)
            for i, E in enumerate(energies):
                out[i] += w[j, o] * P.fold_batches([E], [1.0])
    return energies, out


def _comb_error_on(grid, check):
    """The comb's estimated relative error from a two-comb check (signed:
    a third of the difference, 'error'), interpolated from the ray lines
    onto a table's energy grid (held at the end values outside them); None
    without lines."""
    err = np.array([e.n for e in check['error']], dtype=float)
    ok = np.isfinite(err)
    if not ok.any():
        return None
    return np.interp(np.asarray(grid, float), check['energy'][ok], err[ok])


def _comb_error_std_dev_on(grid, check):
    """The Monte Carlo standard deviation of :func:`_comb_error_on`'s
    error, interpolated the same way; None without lines."""
    err = np.array([e.n for e in check['error']], dtype=float)
    sd = np.array([e.s for e in check['error']], dtype=float)
    ok = np.isfinite(err) & np.isfinite(sd)
    if not ok.any():
        return None
    return np.interp(np.asarray(grid, float), check['energy'][ok], sd[ok])


def _two_comb(energies, fine, coarse, tol=0.01):
    """The two-comb check from per-batch values at each line, [batch, line],
    read with a comb and with its coarse comb, with a verdict per line: the
    comb's error is tolerated up to tol or, if larger, the line's own Monte
    Carlo relative standard deviation.  A line passes when its estimated
    error is below that tolerance by two of its standard deviations, fails
    when above it by two, and is inconclusive otherwise, or when the two
    combs read it identically (its photoneutrons all fall in an interval
    both combs share)."""
    E = np.asarray(energies, float)
    fine = np.asarray(fine, float)
    n = fine.shape[0]
    coarse = np.asarray(coarse, float)
    energy, diff, mc, same = [], [], [], []
    for i in range(E.size):
        if not fine[:, i].any():
            continue
        energy.append(E[i])
        # both combs read the line the same in every batch (to rounding)
        same.append(np.allclose(coarse[:, i], fine[:, i], rtol=1e-12,
                                atol=0.0))
        diff.append(_delta(lambda a, c: c / a - 1.0,
                           [fine[:, i], coarse[:, i]]))
        m = fine[:, i].mean()
        mc.append(fine[:, i].std(ddof=1) / np.sqrt(n) / abs(m)
                  if n > 1 and m != 0.0 else np.nan)
    diff = np.array(diff)
    mc = np.array(mc)
    allowed = np.fmax(tol, mc)
    z = np.array([x.n / x.s if x.s > 0 else np.nan for x in diff])
    def judge(x, a, same):
        e, s = abs(x.n) / 3.0, x.s / 3.0
        if same or not (np.isfinite(e) and np.isfinite(s)):
            return 'inconclusive'
        if e - 2.0 * s > a:
            return 'FAIL'
        return 'pass' if e + 2.0 * s <= a else 'inconclusive'
    verdict = np.array([judge(x, a, c) for x, a, c in
                        zip(diff, allowed, same)], dtype=object)
    overall = 'FAIL' if 'FAIL' in verdict else 'inconclusive' \
        if 'inconclusive' in verdict or verdict.size == 0 else 'pass'
    # the comb's error where the combs differ there; unknown (NaN, so the
    # exported comb_error takes its neighbours') where they coincide
    error = np.array([ufloat(np.nan, np.nan) if c else x / 3.0
                      for x, c in zip(diff, same)], dtype=object)
    return {'energy': np.array(energy), 'difference': diff,
            'error': error, 'z': z, 'mc': mc, 'tolerance': allowed,
            'verdict': verdict, 'overall': overall}


def _delta(fn, columns, extra=()):
    """fn of the batch means of ``columns`` with a delta-method standard
    deviation over the batches; ``extra`` holds (value, sigma) of
    independent inputs, passed after the columns."""
    x = np.array([np.asarray(c, float) for c in columns])
    m = x.mean(axis=1)
    e = np.array([v for v, _ in extra], float)
    se = np.array([s for _, s in extra], float)
    args = np.concatenate([m, e])
    f0 = fn(*args)
    grad = np.zeros(args.size)
    for i in range(args.size):
        h = 1.0e-7 * (abs(args[i]) or 1.0)
        a = args.copy()
        a[i] += h
        grad[i] = (fn(*a) - f0) / h
    n = x.shape[1]
    if n < 2:
        return ufloat(f0, np.nan)
    z = grad[:m.size] @ (x - m[:, None])
    var = (z.std(ddof=1) / np.sqrt(n)) ** 2
    var += float(((grad[m.size:] * se) ** 2).sum())
    return ufloat(f0, np.sqrt(var))


def _ratio(a, b):
    """mean(a)/mean(b) over batches with a delta-method sigma."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    ma, mb = a.mean(), b.mean()
    r = ma / mb
    if n < 2:
        return ufloat(r, np.nan)
    z = (a - ma) / mb - r * (b - mb) / mb
    return ufloat(r, z.std(ddof=1) / np.sqrt(n))


def _double_ratio(a, b, c, d):
    """(mean a / mean b) / (mean c / mean d) with a delta-method sigma."""
    x = np.stack([np.asarray(v, float) for v in (a, b, c, d)])
    m = x.mean(axis=1)
    r = (m[0] / m[1]) / (m[2] / m[3])
    n = x.shape[1]
    if n < 2:
        return ufloat(r, np.nan)
    g = np.array([1 / m[0], -1 / m[1], -1 / m[2], 1 / m[3]]) * r
    z = g @ (x - m[:, None])
    return ufloat(r, z.std(ddof=1) / np.sqrt(n))
