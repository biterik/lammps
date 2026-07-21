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
ComputeStyle(sites/voronoi/kk,ComputeSitesVoronoiKokkos);
ComputeStyle(sites/voronoi/kk/device,ComputeSitesVoronoiKokkos);
ComputeStyle(sites/voronoi/kk/host,ComputeSitesVoronoiKokkos);
// clang-format on
#else

#ifndef LMP_COMPUTE_SITES_VORONOI_KOKKOS_H
#define LMP_COMPUTE_SITES_VORONOI_KOKKOS_H

#include "compute_sites_voronoi.h"

namespace LAMMPS_NS {

class ComputeSitesVoronoiKokkos : public ComputeSitesVoronoi {
 public:
  ComputeSitesVoronoiKokkos(class LAMMPS *, int, char **);
  void compute_local() override;
};

}    // namespace LAMMPS_NS

#endif
#endif
