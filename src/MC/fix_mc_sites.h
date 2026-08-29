/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(mc/sites,FixMCSites);
// clang-format on
#else

#ifndef LMP_FIX_MC_SITES_H
#define LMP_FIX_MC_SITES_H

#include "fix.h"

namespace LAMMPS_NS {

class FixMCSites : public Fix {
 public:
  FixMCSites(class LAMMPS *, int, char **);
  ~FixMCSites() override;
  int setmask() override;
  void init() override;
  void pre_exchange() override;
  double compute_vector(int) override;
  void write_restart(FILE *) override;
  void restart(char *) override;
  double memory_usage() override;

  int species_type() const { return mcs_type; }

 protected:
  // one frozen-catalogue entry: empty site (tag 0) or species atom (tag > 0)
  struct SiteEntry {
    double x[3];
    double clearance;
    tagint tag;
  };

  int mcs_nevery;         // MD steps between MC blocks
  int ntrials;            // trial flips per block
  int mcs_type;           // atom type of the MC species
  int seed;               // RNG seed
  double temp;            // MC temperature
  char *temp_var_name;    // equal-style variable for temp (or null)
  int temp_var;
  int mode;             // MODE_GC or MODE_SOURCE
  double mu;            // lattice-gas chemical potential (gc mode)
  char *mu_var_name;    // equal-style variable for mu (or null)
  int mu_var;
  int rate;              // insertions per invocation (source mode)
  double tfac_insert;    // inserted-atom velocity temperature scale
  double charge_val;     // charge assigned to inserted atoms
  int charge_flag;
  bigint maxspecies;        // cap on N_species (insertions skipped above)
  double overlap_cutoff;    // pre-reject insertions at clearance below this
  int check_flag;           // per-block state-consistency verification

  char *idsites_compute;    // sites compute ID (dynamic catalogue) or null
  class Compute *sites_compute;
  char *sites_file;     // static site-list file (validation mode) or null
  int nfile_sites;      // rows in the file list
  double **file_xyz;    // file site positions (wrapped into the box)

  char *idregion;
  class Region *region;

  class RanPark *random_equal;      // identical stream on all ranks
  class RanPark *random_unequal;    // owner-only draws (velocities)
  class Compute *c_pe;
  int *grace_energy_only;    // GRACE extract hook (or null)

  double beta, sigma, gas_mass;
  double energy_stored;
  int triclinic;
  double *sublo, *subhi;
  int groupbitall;

  double *exchbuf;    // pack_exchange buffer for deletion-trial restore
  int exchbufsize;

  SiteEntry *catalog;    // frozen per-block catalogue, replicated on all ranks
  int ncatalog, maxcatalog;

  // counters / output vector state
  double nattempts, ninsert_acc, ndelete_acc, nsource_skip;
  double nspecies_out, ncatalog_out;
  int nblocks_offband;    // consecutive blocks with acceptance out of [0.01,0.99]
  int noowner_warned;     // one-shot warning flag for dropped no-owner sites

  virtual void build_catalog();
  void catalog_append(const double *xyz, double clearance, tagint tag);
  void read_sites_file();
  virtual void attempt_insertion(int);
  virtual void attempt_deletion(int);
  virtual void run_source_mode();
  virtual double energy_full();
  void run_consistency_checks(bigint);
  void assert_site_owner_count(int, int, const char *);
  void assert_rank_uniform_decision(int, double, double, const char *);
  int debug_perturb_rank;         // test hook: rank whose energy_full is offset (-1 = off)
  bigint debug_perturb_ncalls;    // test hook: energy_full call counter
  void report_count_forensics(bigint);
  int site_owner_flag(double *);
  tagint global_new_tag(int);

  // device<->host coherence hooks for the Kokkos subclass: no-ops here.
  // sync_atoms_host() runs before any host read or in-place host edit of
  // atom arrays; mark_atoms_modified() runs after host code has changed
  // atoms (insert / delete / velocities / forces / nlocal / tags)
  virtual void sync_atoms_host() {}
  virtual void mark_atoms_modified() {}
};

}    // namespace LAMMPS_NS

#endif
#endif
