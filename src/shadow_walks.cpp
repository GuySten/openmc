#include "openmc/shadow_walks.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/distribution_angle.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/particle.h"
#include "openmc/random_lcg.h"
#include "openmc/reaction.h"
#include "openmc/reaction_product.h"
#include "openmc/secondary_uncorrelated.h"
#include "openmc/settings.h"
#include "openmc/thermal.h"
#include "openmc/vector.h"

// Configuration, from the environment:
//   OPENMC_SHADOW_OFFSETS  comma-separated lethargy offsets of the shadows,
//                          ln(E_shadow / E); the diagnostic is off without it
//   OPENMC_SHADOW_EC       cut-off energy [eV] (default 20)
//   OPENMC_SHADOW_FRAC     fraction of the detector roots walked (default 0.02)
//   OPENMC_SHADOW_NAVG     samples averaged for a random density in the
//                          denominator of a weight ratio (default 8)
//
// Output, shadow_diag.txt, one line per root (whitespace separated):
//   E0 cat K n_cell
//   real[n_cell]               weight of the real walk crossing E_c, by cell
//   then for each offset k:
//     offset
//     shadow[n_cell]           shadow weight crossing E_c, by cell
//     direct[n_cell]           weight of the walk from E0 e^offset crossing E_c
//     rho_1MeV rho_100keV rho_1keV   primary shadow weight when the real
//                              primary first falls below each (-1: never)
//     rho_x n_x                primary shadow weight and the real walk's
//                              collisions when the shadow crosses E_c (-1)
//     lost                     estimate of the shadow weight scattered by a
//                              reaction the real walk cannot have
//     unfollowed               shadow weight stopped at an event it cannot
//                              follow (S(a,b), mismatched target model)
//     n_noisy                  events whose real density was estimated
//   reach_real[3]              whether the real primary falls below each of
//                              1 MeV, 100 keV and 1 keV (its weight)
//   reach_direct[K][3]         the same for each direct walk
//   t_shadow t_direct          wall time of the shadowed walk and of all the
//                              direct walks [s]

namespace openmc {
namespace shadow {

thread_local ElasticRecord elastic_record;

namespace {

struct Config {
  vector<double> offsets;
  double E_c {20.0};
  double frac {0.02};
  int n_avg {8};
  double E_sab {0.0}; //!< highest S(a,b) energy of any table
  bool debug {false};
};

Config make_config()
{
  Config c;
  if (const char* s = std::getenv("OPENMC_SHADOW_OFFSETS")) {
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
      if (!tok.empty())
        c.offsets.push_back(std::stod(tok));
  }
  if (const char* s = std::getenv("OPENMC_SHADOW_EC"))
    c.E_c = std::stod(s);
  if (const char* s = std::getenv("OPENMC_SHADOW_FRAC"))
    c.frac = std::stod(s);
  if (const char* s = std::getenv("OPENMC_SHADOW_NAVG"))
    c.n_avg = std::max(1, std::stoi(s));
  c.debug = std::getenv("OPENMC_SHADOW_DEBUG") != nullptr;
  for (const auto& t : data::thermal_scatt)
    c.E_sab = std::max(c.E_sab, t->energy_max_);
  return c;
}

const Config& config()
{
  static const Config c = make_config();
  return c;
}

constexpr std::array<double, 3> MILESTONES {1.0e6, 1.0e5, 1.0e3};

struct Shadow {
  double E;
  double rho; //!< shadow weight over the real walk's
  bool live;
  bool crossed;
};

//! A neutron of the real walk (the root's or a secondary) and its shadows
struct Segment {
  vector<Shadow> s;
  bool real_crossed {false};
  bool primary {false};
  int n_coll {0};
  int milestone {0}; //!< milestones passed so far
};

struct Record {
  int K, nc;
  vector<double> real, sh, dir, ms, rho_x, n_x, lost, unf, noisy;
  //! Whether the primary of the real walk, and of each direct walk, falls
  //! below each milestone
  vector<double> reach_real, reach_dir;
  double t_shadow {0.0}, t_direct {0.0}; //!< wall time of the walks [s]
  Record(int K_, int nc_)
    : K(K_), nc(nc_), real(nc_, 0.0), sh(K_ * nc_, 0.0), dir(K_ * nc_, 0.0),
      ms(K_ * MILESTONES.size(), -1.0), rho_x(K_, -1.0), n_x(K_, -1.0),
      lost(K_, 0.0), unf(K_, 0.0), noisy(K_, 0.0),
      reach_real(MILESTONES.size(), 0.0), reach_dir(K_ * MILESTONES.size(), 0.0)
  {}
};

std::string out;
bool truncated {false};

//! A scratch neutron for evaluating cross sections at a shadow's energy
Particle& scratch()
{
  thread_local std::unique_ptr<Particle> q;
  if (!q) {
    q = std::make_unique<Particle>();
    q->type() = ParticleType::neutron();
    init_particle_seeds(0, q->seeds());
  }
  return *q;
}

//! Cross sections at energy E in p's material and temperature
Particle& at_energy(const Particle& p, double E)
{
  auto& q = scratch();
  q.E() = E;
  q.sqrtkT() = p.sqrtkT();
  q.material() = p.material();
  q.macro_xs().total = 0.0;
  if (p.material() != MATERIAL_VOID)
    model::materials[p.material()]->calculate_xs(q);
  return q;
}

double elastic_xs(Particle& q, int i)
{
  auto& micro = q.neutron_xs(i);
  if (micro.elastic == CACHE_INVALID)
    data::nuclides[i]->calculate_elastic_xs(q);
  return micro.elastic - micro.thermal;
}

//! Free-gas normalisation: the mean relative speed over the neutron speed,
//! at y = sqrt(A E / kT)
double g_free_gas(double y)
{
  return (1.0 + 0.5 / (y * y)) * std::erf(y) +
         std::exp(-y * y) / (y * std::sqrt(PI));
}

//! Whether elastic scattering at E samples a moving target
bool moving_target(const Nuclide& nuc, const NuclideMicroXS& micro, double E)
{
  if (micro.use_ptable)
    return false;
  const double kT = nuc.kTs_[micro.index_temp];
  return !(E >= settings::free_gas_threshold * kT && nuc.awr_ > 1.0);
}

//! The scattering cross section of p's material at q's energy that the
//! real walk, at p's, cannot sample
double unsupported(Particle& p, Particle& q)
{
  const auto& mat = *model::materials[p.material()];
  double lost = 0.0;
  for (int j = 0; j < static_cast<int>(mat.nuclide_.size()); ++j) {
    const int i = mat.nuclide_[j];
    const auto& nuc = *data::nuclides[i];
    double s = 0.0;
    if (elastic_xs(p, i) <= 0.0)
      s += elastic_xs(q, i);
    for (int r : nuc.index_inelastic_scatter_) {
      const auto& rx = *nuc.reactions_[r];
      if (rx.xs(p.neutron_xs(i)) <= 0.0)
        s += rx.xs(q.neutron_xs(i));
    }
    lost += mat.atom_density(j) * s;
  }
  return lost;
}

uint64_t mix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void start(Particle& p, const SourceSite& site, int64_t seed_id, int64_t key)
{
  p.from_source(&site);
  p.id() = seed_id;
  p.n_progeny() = 0;
  p.n_event() = 0;
  p.n_tracks() = 1;
  p.n_split() = 0;
  p.write_track() = false;
  p.current_work() = 1;
  init_particle_seeds(key, p.seeds());
  p.stream() = STREAM_TRACKING;
}

//! Walk p, with shadows at the offsets (none for a direct walk), adding the
//! weight crossing E_c to cross[] by cell and the shadows' results to rec
void walk(Particle& p, const vector<double>& offsets, double* cross,
  double* reach, Record& rec, uint64_t* seed)
{
  const auto& c = config();
  const int K = offsets.size();
  auto& h = elastic_record;
  h.on = true;

  Segment seg;
  seg.primary = true;
  for (int k = 0; k < K; ++k)
    seg.s.push_back({p.E() * std::exp(offsets[k]), 1.0, true, false});
  vector<Segment> stack;
  vector<double> St_s(K);

  auto active = [&](const Shadow& s) { return s.live && !s.crossed; };
  auto stop = [&](int k) {
    auto& s = seg.s[k];
    rec.unf[k] += s.rho * p.wgt();
    s.live = false;
  };

  while (true) {
    while (p.alive()) {
      p.event_calculate_xs();
      if (!p.alive())
        break;
      const double E_r = p.E();
      const Position r0 = p.r();
      const double St_r = p.macro_xs().total;
      for (int k = 0; k < K; ++k)
        if (active(seg.s[k]))
          St_s[k] = at_energy(p, seg.s[k].E).macro_xs().total;

      h.set = false;
      const auto event = p.event_advance();
      if (!p.alive())
        break;
      const double d = (p.r() - r0).norm();

      if (event == TransportEvent::SURFACE_CROSSING) {
        for (int k = 0; k < K; ++k)
          if (active(seg.s[k]))
            seg.s[k].rho *= std::exp(-(St_s[k] - St_r) * d);
        p.event_cross_surface();
      } else if (event == TransportEvent::COLLISION) {
        const size_t n_bank = p.local_secondary_bank().size();
        // The shadows' unsupported scattering, at the real cross sections
        // still cached for E_r
        if (p.material() != MATERIAL_VOID)
          for (int k = 0; k < K; ++k)
            if (active(seg.s[k])) {
              auto& q = at_energy(p, seg.s[k].E);
              rec.lost[k] += seg.s[k].rho * p.wgt() * unsupported(p, q) *
                             std::exp(-(St_s[k] - St_r) * d) / St_r;
            }
        // Cached real cross sections at E_r, for the event's ratio
        p.event_collide();
        ++seg.n_coll;

        if (p.alive()) {
          const int i = p.event_nuclide();
          const int mt = p.event_mt();
          auto& nuc = *data::nuclides[i];
          const double E_out = p.E();
          const bool sab = (mt == ELASTIC && !h.set);
          for (int k = 0; k < K; ++k) {
            auto& s = seg.s[k];
            if (!active(s))
              continue;
            if (sab) {
              stop(k);
              continue;
            }
            auto& q = at_energy(p, s.E);
            const double E_before = s.E;
            double f = std::exp(-(St_s[k] - St_r) * d);
            if (mt == ELASTIC) {
              if (q.neutron_xs(i).thermal > 0.0 || nuc.resonant_) {
                stop(k);
                continue;
              }
              const auto& mr = p.neutron_xs(i);
              const bool mov_r = moving_target(nuc, mr, E_r);
              const bool mov_s = moving_target(nuc, q.neutron_xs(i), s.E);
              if (mov_r != mov_s) {
                stop(k);
                continue;
              }
              f *= elastic_xs(q, i) / (mr.elastic - mr.thermal);
              const double lam2 = s.E / E_r;
              if (mov_r) {
                const double kT = nuc.kTs_[mr.index_temp];
                const double A = nuc.awr_;
                const double V2 = h.v_t.dot(h.v_t);
                f *= lam2 * std::sqrt(lam2) * std::exp(-A * (lam2 - 1.0) * V2 / kT) *
                     g_free_gas(std::sqrt(A * E_r / kT)) /
                     g_free_gas(std::sqrt(A * s.E / kT));
              }
              auto* d_ = dynamic_cast<UncorrelatedAngleEnergy*>(
                nuc.reactions_[0]->products_[0].distribution_[0].get());
              if (!d_->angle().empty())
                f *= d_->angle().evaluate(s.E, h.mu_cm) /
                     d_->angle().evaluate(E_r, h.mu_cm);
              s.E = lam2 * E_out;
            } else {
              const auto& rx = *nuc.reactions_[nuc.reaction_index_[mt]];
              const double sr = rx.xs(p.neutron_xs(i));
              const double ss = rx.xs(q.neutron_xs(i));
              const auto& prod = rx.products_[0];
              const double yr = (*prod.yield_)(E_r);
              const double ys = (*prod.yield_)(s.E);
              const bool int_r = (std::floor(yr) == yr && yr > 0);
              if (int_r && ys != yr) {
                stop(k);
                continue;
              }
              if (!int_r)
                f *= ys / yr;
              const double awr = nuc.awr_;
              const double mu = p.mu();
              double pr = 0.0, pr2 = 0.0;
              for (int n = 0; n < c.n_avg; ++n) {
                double Ed;
                const double v = prod.sample_energy_and_pdf(
                  E_r, mu, Ed, seed, rx.scatter_in_cm_, awr);
                pr += v;
                pr2 += v * v;
              }
              pr /= c.n_avg;
              if (pr2 / c.n_avg - pr * pr > 1e-12 * pr * pr)
                rec.noisy[k] += 1.0;
              double E_s_out = 0.0;
              const double ps = (ss > 0.0)
                                  ? prod.sample_energy_and_pdf(s.E, mu,
                                      E_s_out, seed, rx.scatter_in_cm_, awr)
                                  : 0.0;
              if (!(sr > 0.0) || !(pr > 0.0)) {
                stop(k);
                continue;
              }
              f *= (ss / sr) * (ps / pr);
              s.E = E_s_out;
            }
            if (c.debug && !(std::abs(std::log(f)) < 1.0)) {
              const auto& m = *model::materials[p.material()];
#pragma omp critical(shadow_walks_debug)
              std::fprintf(stderr,
                "SHDBG nuc=%s mt=%d Er=%.6g Es=%.6g Eout=%.6g Esout=%.6g "
                "mu=%.4f f=%.4g flight=%.4g d=%.4g mat=%d\n",
                nuc.name_.c_str(), mt, E_r, E_before, E_out, s.E, p.mu(), f,
                std::exp(-(St_s[k] - St_r) * d), d, m.id_);
            }
            s.rho *= f;
            if (!(s.rho > 0.0) || !(s.E > 0.0))
              s.live = false;
          }
        }

        // Secondaries (n,xn) leave with copies of the shadows
        for (size_t b = n_bank; b < p.local_secondary_bank().size(); ++b) {
          Segment copy = seg;
          copy.primary = false;
          stack.push_back(copy);
        }

        if (p.alive()) {
          const int cell = p.lowest_coord().cell();
          if (seg.primary)
            while (seg.milestone < static_cast<int>(MILESTONES.size()) &&
                   p.E() < MILESTONES[seg.milestone]) {
              for (int k = 0; k < K; ++k)
                rec.ms[k * MILESTONES.size() + seg.milestone] =
                  seg.s[k].live ? seg.s[k].rho : 0.0;
              reach[seg.milestone] = p.wgt();
              ++seg.milestone;
            }
          if (!seg.real_crossed && p.E() < c.E_c) {
            seg.real_crossed = true;
            cross[cell] += p.wgt();
          }
          for (int k = 0; k < K; ++k) {
            auto& s = seg.s[k];
            if (active(s) && s.E < c.E_c) {
              s.crossed = true;
              rec.sh[k * rec.nc + cell] += s.rho * p.wgt();
              if (seg.primary && rec.rho_x[k] < 0.0) {
                rec.rho_x[k] = s.rho;
                rec.n_x[k] = seg.n_coll;
              }
            }
          }
        }
      }

      // Done when the real neutron and every live shadow are below E_c; a
      // shadow left above it once the real one reaches S(a,b) energies
      // cannot be followed
      if (p.alive() && seg.real_crossed) {
        bool pending = false;
        for (int k = 0; k < K; ++k)
          if (active(seg.s[k])) {
            if (p.E() < c.E_sab)
              stop(k);
            else
              pending = true;
          }
        if (!pending)
          p.wgt() = 0.0;
      }

      p.n_event()++;
      if (p.n_event() == settings::max_particle_events)
        p.wgt() = 0.0;
    }

    auto& bank = p.local_secondary_bank();
    if (bank.empty())
      break;
    p.event_revive_from_secondary(bank.back());
    bank.pop_back();
    seg = stack.back();
    stack.pop_back();
  }
  h.on = false;
  p.event_death();
}

} // namespace

bool enabled()
{
  return !config().offsets.empty();
}

bool selected(int64_t seed_id)
{
  const double u = (mix(static_cast<uint64_t>(seed_id) ^ 0x5bd1e995ULL) >> 11) *
                   (1.0 / 9007199254740992.0);
  return u < config().frac;
}

void run(const SourceSite& site, int64_t seed_id, int cat)
{
  const auto& c = config();
  const int K = c.offsets.size();
  const int nc = model::cells.size();
  Record rec(K, nc);
  uint64_t seed = mix(static_cast<uint64_t>(seed_id) ^ 0x7001ULL);

  using clock = std::chrono::steady_clock;
  auto t0 = clock::now();
  {
    Particle p;
    start(p, site, seed_id, combine_ids({seed_id, 7001}));
    walk(p, c.offsets, rec.real.data(), rec.reach_real.data(), rec, &seed);
  }
  auto t1 = clock::now();
  for (int k = 0; k < K; ++k) {
    SourceSite s = site;
    s.E = site.E * std::exp(c.offsets[k]);
    Particle p;
    start(p, s, seed_id, combine_ids({seed_id, 7002, k}));
    walk(p, {}, rec.dir.data() + k * nc,
      rec.reach_dir.data() + k * MILESTONES.size(), rec, &seed);
  }
  auto t2 = clock::now();
  rec.t_shadow = std::chrono::duration<double>(t1 - t0).count();
  rec.t_direct = std::chrono::duration<double>(t2 - t1).count();

  std::ostringstream line;
  line.precision(9);
  line << site.E << ' ' << cat << ' ' << K << ' ' << nc;
  for (double v : rec.real)
    line << ' ' << v;
  for (int k = 0; k < K; ++k) {
    line << ' ' << c.offsets[k];
    for (int j = 0; j < nc; ++j)
      line << ' ' << rec.sh[k * nc + j];
    for (int j = 0; j < nc; ++j)
      line << ' ' << rec.dir[k * nc + j];
    for (size_t m = 0; m < MILESTONES.size(); ++m)
      line << ' ' << rec.ms[k * MILESTONES.size() + m];
    line << ' ' << rec.rho_x[k] << ' ' << rec.n_x[k] << ' ' << rec.lost[k]
         << ' ' << rec.unf[k] << ' ' << rec.noisy[k];
  }
  for (double v : rec.reach_real)
    line << ' ' << v;
  for (double v : rec.reach_dir)
    line << ' ' << v;
  line << ' ' << rec.t_shadow << ' ' << rec.t_direct << '\n';
#pragma omp critical(shadow_walks_out)
  out += line.str();
}

void flush()
{
  if (out.empty())
    return;
  std::ofstream f("shadow_diag.txt", truncated ? std::ios::app : std::ios::trunc);
  f << out;
  out.clear();
  truncated = true;
}

} // namespace shadow
} // namespace openmc
