#ifndef OPENMC_SHADOW_WALKS_H
#define OPENMC_SHADOW_WALKS_H

//! \file shadow_walks.h
//! A diagnostic of correlated sampling in the detector trees.
//!
//! A detector root's neutron is walked once with "shadows": neutrons at
//! energies a fixed lethargy offset away, which follow the real walk's path
//! (its flights and directions) with weights carrying the ratio of their
//! densities to the real walk's. The same root is also walked directly from
//! each shifted energy. Both count the weight slowing down below a cut-off
//! energy, by cell, so the shadows' estimates can be compared with the direct
//! ones. Enabled through environment variables (see shadow_walks.cpp); it
//! changes nothing else in a run.

#include <cstdint>

#include "openmc/particle_data.h"
#include "openmc/position.h"

namespace openmc {
namespace shadow {

//! What elastic_scatter() sampled, recorded while a diagnostic walk runs
struct ElasticRecord {
  bool on {false};  //!< record the next elastic scatters
  bool set {false}; //!< an elastic scatter (not S(a,b)) was recorded
  Direction v_t;    //!< target velocity
  double mu_cm {0.0};
};
extern thread_local ElasticRecord elastic_record;

//! Whether the diagnostic is enabled
bool enabled();

//! Whether a root, by its seed id, is one the diagnostic walks
bool selected(int64_t seed_id);

//! Walk a root with shadows and directly from every shifted energy, and
//! record the result
void run(const SourceSite& site, int64_t seed_id, int cat);

//! Append the records of the walks so far to shadow_diag.txt
void flush();

} // namespace shadow
} // namespace openmc

#endif // OPENMC_SHADOW_WALKS_H
