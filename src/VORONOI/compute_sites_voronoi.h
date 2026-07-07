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

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(sites/voronoi,ComputeSitesVoronoi);
// clang-format on
#else

#ifndef LMP_COMPUTE_SITES_VORONOI_H
#define LMP_COMPUTE_SITES_VORONOI_H

#include "compute.h"

namespace LAMMPS_NS {

class ComputeSitesVoronoi : public Compute {
 public:
  ComputeSitesVoronoi(class LAMMPS *, int, char **);
  ~ComputeSitesVoronoi() override;
  void init() override;
  void compute_local() override;
  double compute_scalar() override;
  double memory_usage() override;

 private:
  double rmerge;          // vertex merge (clustering) distance
  double rmin, rmax;      // clearance window (empty-sphere radius)
  double vmin, vmax;      // probe Voronoi volume window
  int volume_flag;        // 1 if probe volume metric is active
  int coord_kmin;         // min # of host atoms within coord_rcut
  double coord_rcut;      // coordination cutoff
  int coord_flag;         // 1 if coordination criterion active
  int hostgroupbit;       // group of atoms counted for coordination
  double occcut;          // exclusion distance around exclgroup atoms
  int exclgroupbit;       // group of atoms carrying the occcut veto
  int occcut_flag;        // 1 if occcut/exclgroup veto active
  char *idregion;         // region ID for site filtering (or null)
  class Region *region;

  char *rminstr, *rmaxstr, *vminstr, *vmaxstr;    // equal-style variable names
  int rminvar, rmaxvar, vminvar, vmaxvar;         // variable indices

  int nsitesmax;      // allocated rows of array_local
  double **sites;     // local site table: x y z clearance [volume] coord
  int cutghost_warned;

  void evaluate_variables();
};

}    // namespace LAMMPS_NS

#endif
#endif
