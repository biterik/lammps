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
FixStyle(mc/sites/kk,FixMCSitesKokkos);
FixStyle(mc/sites/kk/device,FixMCSitesKokkos);
FixStyle(mc/sites/kk/host,FixMCSitesKokkos);
// clang-format on
#else

#ifndef LMP_FIX_MC_SITES_KOKKOS_H
#define LMP_FIX_MC_SITES_KOKKOS_H

#include "fix_mc_sites.h"

namespace LAMMPS_NS {

class FixMCSitesKokkos : public FixMCSites {
 public:
  FixMCSitesKokkos(class LAMMPS *, int, char **);

 protected:
  void sync_atoms_host() override;
  void mark_atoms_modified() override;
};

}    // namespace LAMMPS_NS

#endif
#endif
