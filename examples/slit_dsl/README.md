# Slit pore with a uniaxial solvent (dos Santos & Levin setup)

Replica of the slit of dos Santos & Levin (arXiv:2607.23812, Fig. 2): 20 Na+ + 20 Cl- in a 1 nm slit,
L_xy = 4 nm, solvent eps = diag(78.54, 78.54, eps_perp), eps_perp = 4. Ions are either dielectric cavities
(eps_int = 2, R+ = 1.5 A, R- = 3.0 A) or point charges.

## Environment variables (C library)
| variable | meaning |
|---|---|
| `MAZE_EPS_PERP` | eps on z edges (uniaxial solvent); unset = isotropic `eps_s` |
| `MAZE_NO_CAVITY=1` | point ions: uniform eps map, radii only set the stress-tensor integration balls |
| `MAZE_WALL="zc,H,s0_0,s0_1,..."` | soft walls at zc +- H [A], U = kT[(s0/s_top)^48 + (s0/s_bot)^48] on the ion centre, s0 per type [A]. Purely steric (eps unchanged). Only with `potential = SC`. MaZe stops if an ion crosses a plane |
| `MAZE_WALL_EPS_HA` | wall energy scale in Ha (default kT at 298.15 K) |
| `MAZE_SLAB_CORR=1` | Yeh-Berkowitz slab correction 2 pi M_z^2/(eps_perp V), needs `MAZE_WALL` and `MAZE_EPS_PERP`; goes into V_notelec |
| `MAZE_MG_MAXDEPTH`, `MAZE_MG_CORR_SCALE` | multigrid depth / coarse correction scale (already in this branch) |

## Run
```
MAZE_SC_D=hard15 OMP_NUM_THREADS=4 python3 run_slit.py cav|point start.csv outdir N_steps [eps_perp=4] [L=40] [h=0.5] [thermostat=1] [stride=20] [seed]
python3 make_restart.py outdir/solute.csv restart.csv   # last complete frame -> restart (A, velocities a.u.)
```
- `MAZE_SC_D=hard15`: soft-core diameters d = 3.170 / 4.796 / 6.434 A (++, +-, --), beta U_SC(R_i + R_j) = 15 kT, no cavity overlap in practice.
- Cubic box only (L = 40 A, h = 0.5 A -> 80^3); slit centred at L/2.
- `TOL` overrides the solver tolerance (default 1e-7).

## Known limitations / cost
- ~94% of the step is the PB multigrid. With eps_perp = 4 it needs 10-12 V-cycles/step vs 4 for isotropic eps (point smoother + full coarsening, anisotropy 19.6). Semi-coarsening in x,y is the expected fix (not implemented).
- At h = 0.5 point-ion z forces are ~10% low vs exact Ewald (grid); profiles of MaZe-point nevertheless agree with exact-Ewald MC.
- Stress tensor undefined when two cavities are closer than ~2-3h (gap); hard15 soft core keeps them apart.

## Dielectric slab + exact wall stress tensor (run_slit_slab.py, 2026-11)
Driver for the dielectric-slab slit (eps tensor only inside the slit, vacuum outside) with the corrected forces.
| variable | meaning |
|---|---|
| `MAZE_EPS_OUT` | isotropic eps outside the slab \|z - zc\| > H (zc, H from `MAZE_WALL`); inside uniaxial. Unset = uniform medium |
| `MAZE_EPS_H` | dielectric interface at zc +- MAZE_EPS_H [A] if different from the wall H |
| `MAZE_ST_WALL=1` | exact closure of the stress-tensor control volume at the dielectric interface |
| `MAZE_MG_SEMI=1` | semi-coarsening (x,y) multigrid, needed for eps_perp << eps_par (standard MG converges slowly or diverges) |
| `MAZE_SLAB_CORR=1` | slab correction now uses the effective eps_z of slab + outside medium |
| `MAZE_ELECTRODE="t,lTF,psi_top,psi_bot"` | Thomas-Fermi metal electrodes at fixed potential beyond the slab (A, A, V, V); needs `MAZE_EPS_OUT`, unset `MAZE_SLAB_CORR`, use `MAZE_MG_K2SCALE=4` and `MAZE_MG_SEMI=1`; induced charges written to `MAZE_ELEC_OUT` (default electrode.csv) every `MAZE_ELEC_STRIDE` solves |

Driver variables: `MAZE_EPS_PAR` (eps_par), `MAZE_SLIT_H` (slit half-width, A), `MAZE_RADII` (R+,R-), `MAZE_SC_D` (default hard15), `MAZE_TOL`, `MAZE_DT`.
```
MAZE_EPS_PAR=66.1 MAZE_SLIT_H=7.5 MAZE_TOL=1e-5 MAZE_DT=2 OMP_NUM_THREADS=8 python3 run_slit_slab.py cav start.csv outdir 150000 2.1 40 0.5 1 5 7521
python3 make_restart.py outdir/solute.csv restart.csv 32
```

## Graphene-like slit, WCA short range (2026-11)
Short range matched to the explicit SPC/E runs (graphene_nacl_10A): ion-ion WCA and repulsive Steele 10-4 walls.
| variable | meaning |
|---|---|
| `MAZE_POT=LJ_WCA` (driver) / `MAZE_LJ_WCA=1` (library) | ion-ion WCA: LJ cut at 2^(1/6) sigma, shifted by +eps (driver writes eps 0.1553 kcal/mol, sigma 3.32 / 5.41 / 7.07 A) |
| `MAZE_POT=LJ_JC` (driver) | full Joung-Cheatham SPC/E LJ |
| `MAZE_WALL_S0="s0P,s0M"` (driver) | wall sigma per type [A], overrides 0.98833 R |
| `MAZE_WALL_LJ_KCAL=eps` | WCA walls (LAMMPS wall/lj126, shifted), sigma = s0 |
| `MAZE_WALL_1004="epsP,epsM"` | Steele 10-4 walls (kcal/mol), sigma = s0; `MAZE_WALL_RHO` (A^-2, default 0.382), `MAZE_WALL_RC` (A, default 10), `MAZE_WALL_1004_REP=1` repulsive part only (cut at s = sigma, shifted) |
| `MAZE_EPS_INT` (driver) | eps inside the cavities (default 2) |
| `MAZE_MG_SEMI_HZ=1` | semi-MG: z coupling from the column harmonic mean (needed for strong eps jumps along z) |
| `MAZE_EPS_PROFILE=file` | smooth eps(z) profile instead of the sharp slab (rows "\|z-zc\| [A], f") |
| `MAZE_SHELL="Rs+,Rs-"`, `MAZE_SHELL_W` | hydrated shell of bulk eps moving with each ion |
| `MAZE_ST_ZCORR=files`, `MAZE_ST_SKIP_UNOWNED=1` | one-body ST z-force tables (superseded by `MAZE_ST_WALL`); skip unowned ball pieces |

Example (10.05 A graphene slit, PM at eps_perp = 3.24):
```
MAZE_ST_WALL=1 MAZE_MG_SEMI=1 MAZE_TOL=1e-5 MAZE_DT=2 MAZE_OUT_FORMAT=bin MAZE_SLIT_H=5.025 MAZE_RADII=1.5,3.0 MAZE_EPS_PAR=86.4 \
MAZE_EPS_INT=1.0 MAZE_POT=LJ_WCA MAZE_WALL_S0=1.914,4.684 MAZE_WALL_1004=0.0937,0.0937 MAZE_WALL_1004_REP=1 \
OMP_NUM_THREADS=4 python3 run_slit_slab.py point start.csv outdir 150000 3.24 40 0.5 1 5 9601
```

## Shorter box along z and non-periodic z boundaries (2026-12)
The grid can have a different number of nodes along z (same spacing h): box L x L x Lz, slit centred at Lz/2.
| variable | meaning |
|---|---|
| `N_z` or `L_z_ang` (grid_setting), `MAZE_LZ` (driver, A) | box length along z; default L (cubic). The start file must already be in the new box (z centred at Lz/2) |
| `MAZE_Z_BC=pbc` (default) | periodic in z, as before; keep `MAZE_SLAB_CORR=1` |
| `MAZE_Z_BC=dirichlet` | phi = 0 on node plane k = 0 (grounded plane, penalty k2 = 1e8 there). k = 0 mode as in the periodic case: keep `MAZE_SLAB_CORR=1` |
| `MAZE_Z_BC=neumann` | eps_z = 0 on the edge that closes the period (insulating faces, D_z = 0): k = 0 mode of the isolated slab, exact also with cavities; the library skips `MAZE_SLAB_CORR` |

Supported for nz != n: MAZE-MULTIGRID with `MAZE_MG_SEMI=1`, eps_map SPHERE, STRESS_TENSOR forces (PBC), CIC, one MPI rank
(other combinations, `MAZE_ELECTRODE` and `MAZE_SHELL` stop with an error). With nz != n or z BC != pbc the initial field is solved
with the multigrid (the plain CG would be slow with the Dirichlet penalty).
Check: `tests/slit_zbox/zbox_compare.py` (phi, forces, energies and time per step vs the cubic periodic box); reference results in
`tests/slit_zbox/results/`. For the 10.05 A graphene slit (PM, eps_perp 3.24, eps_out 1 or 4) Lz = 20 A gives phi and forces within
~1e-3 of the 40 A box at 1.7-1.85x speed; Dirichlet and Neumann deviate with opposite signs (images of opposite sign).

## Rectangular box in the plane (2026-12)
Box Lx x Ly x Lz with the same spacing h along all axes: `L_ang` (= Lx, N = Lx / h nodes) and `N_y` or `L_y_ang` (grid_setting),
`MAZE_LY` (driver, A); default Ly = Lx. Ly / h must be an integer. Same support as nz != n (list above). The semi-coarsening
multigrid needs each of N, N_y, N_z to have enough factors of 2 (e.g. 88 x 96 x 40): with N_y = 94 = 2 x 47 the coarsest level stays
too large and the library stops. Check: `tests/slit_xybox/xybox_check.py` (square/cubic path bit-identical to the previous commit;
configuration repeated along y or x gives the same forces and twice the energy; x <-> y transposition, static and 30 MD steps:
all equal to ~1e-13).
