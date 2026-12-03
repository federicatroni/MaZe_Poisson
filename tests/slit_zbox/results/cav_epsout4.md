# z-box comparison: model cav, eps_perp 3.24, eps_par 86.4, eps_out 4.0, slit H 5.025 A, h 0.5 A, 4 threads

Reference: cubic 40 A box, periodic z + slab correction. phi_t = phi minus its xy-plane mean, on the planes inside the slit. Step time = median over the MD steps (tol 1e-5).

| case | Lz [A] | z BC | nz | nodes | phi_t rel max | phi_t rel rms | F max/rms | dE [kT] | |dr| after 100 steps [A] | init solve [s] | step [ms] | MG cycles/step | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 40 | pbc | 80 | 512k | 0.0e+00 | 0.0e+00 | 0.0e+00 | +0.0e+00 | 0.0e+00 | 0.57 | 27 | 3.0 | 1.00x |
| Lz40_dirichlet | 40 | dirichlet | 80 | 512k | 1.5e-06 | 1.8e-05 | 3.9e-04 | -8.0e-04 | 8.6e-05 | 0.09 | 27 | 3.0 | 1.00x |
| Lz40_neumann | 40 | neumann | 80 | 512k | 5.4e-07 | 6.0e-06 | 3.2e-03 | +3.5e-04 | 5.1e-05 | 0.09 | 27 | 2.9 | 1.02x |
| Lz30_pbc | 30 | pbc | 60 | 384k | 3.4e-06 | 3.4e-05 | 1.4e-03 | +1.2e-03 | 1.5e-04 | 0.06 | 21 | 2.7 | 1.33x |
| Lz30_dirichlet | 30 | dirichlet | 60 | 384k | 5.0e-06 | 5.4e-05 | 1.4e-03 | -2.6e-03 | 2.7e-04 | 0.07 | 23 | 2.7 | 1.17x |
| Lz30_neumann | 30 | neumann | 60 | 384k | 3.3e-06 | 3.5e-05 | 3.5e-03 | +1.9e-03 | 1.4e-04 | 0.06 | 21 | 2.7 | 1.29x |
| Lz20_pbc | 20 | pbc | 40 | 256k | 1.9e-05 | 1.9e-04 | 5.0e-03 | +7.2e-03 | 6.6e-04 | 0.04 | 15 | 2.7 | 1.80x |
| Lz20_dirichlet | 20 | dirichlet | 40 | 256k | 2.6e-05 | 2.6e-04 | 4.9e-03 | -1.3e-02 | 1.5e-03 | 0.04 | 16 | 2.7 | 1.66x |
| Lz20_neumann | 20 | neumann | 40 | 256k | 1.7e-05 | 1.8e-04 | 4.7e-03 | +9.1e-03 | 1.0e-03 | 0.04 | 16 | 2.7 | 1.74x |

Note (cavity model): the force differences of the Neumann cases (and part of the PBC ones) are a uniform field along z
proportional to the ion charge (k = 0 mode): the analytic slab correction of the reference assumes a slab with eps_perp = 3.24,
while the eps = 1 cavities lower its effective eps_perp. Neumann gives the isolated-slab k = 0 mode exactly, without the formula.
In the PM model (no cavities) the same difference is ~1e-5.
