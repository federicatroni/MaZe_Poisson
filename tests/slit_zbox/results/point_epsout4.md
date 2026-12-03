# z-box comparison: model point, eps_perp 3.24, eps_par 86.4, eps_out 4.0, slit H 5.025 A, h 0.5 A, 4 threads

Reference: cubic 40 A box, periodic z + slab correction. phi_t = phi minus its xy-plane mean, on the planes inside the slit. Step time = median over the MD steps (tol 1e-5).

| case | Lz [A] | z BC | nz | nodes | phi_t rel max | phi_t rel rms | F max/rms | dE [kT] | |dr| after 200 steps [A] | init solve [s] | step [ms] | MG cycles/step | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 40 | pbc | 80 | 512k | 0.0e+00 | 0.0e+00 | 0.0e+00 | +0.0e+00 | 0.0e+00 | 0.62 | 21 | 2.2 | 1.00x |
| Lz40_dirichlet | 40 | dirichlet | 80 | 512k | 2.6e-05 | 1.2e-04 | 1.2e-04 | -1.7e-04 | 1.8e-04 | 0.09 | 22 | 2.2 | 0.95x |
| Lz40_neumann | 40 | neumann | 80 | 512k | 9.7e-06 | 5.1e-05 | 3.8e-05 | +2.9e-05 | 8.8e-05 | 0.09 | 21 | 2.2 | 1.00x |
| Lz30_pbc | 30 | pbc | 60 | 384k | 6.8e-05 | 2.5e-04 | 1.4e-04 | +2.2e-04 | 1.4e-04 | 0.04 | 16 | 1.8 | 1.29x |
| Lz30_dirichlet | 30 | dirichlet | 60 | 384k | 9.7e-05 | 3.7e-04 | 4.8e-04 | -5.7e-04 | 7.3e-04 | 0.04 | 17 | 1.8 | 1.18x |
| Lz30_neumann | 30 | neumann | 60 | 384k | 6.9e-05 | 2.6e-04 | 3.4e-04 | +3.7e-04 | 5.8e-04 | 0.03 | 16 | 1.8 | 1.28x |
| Lz24_pbc | 24 | pbc | 48 | 307k | 2.0e-04 | 7.2e-04 | 3.7e-04 | +6.6e-04 | 3.8e-04 | 0.03 | 14 | 1.8 | 1.48x |
| Lz24_dirichlet | 24 | dirichlet | 48 | 307k | 2.5e-04 | 9.2e-04 | 1.2e-03 | -1.4e-03 | 1.9e-03 | 0.03 | 15 | 1.8 | 1.39x |
| Lz24_neumann | 24 | neumann | 48 | 307k | 1.9e-04 | 6.9e-04 | 9.2e-04 | +1.1e-03 | 1.5e-03 | 0.03 | 14 | 1.8 | 1.47x |
| Lz20_pbc | 20 | pbc | 40 | 256k | 4.0e-04 | 1.4e-03 | 6.8e-04 | +1.2e-03 | 7.4e-04 | 0.02 | 12 | 1.8 | 1.68x |
| Lz20_dirichlet | 20 | dirichlet | 40 | 256k | 5.1e-04 | 1.8e-03 | 2.5e-03 | -2.9e-03 | 3.9e-03 | 0.02 | 13 | 1.8 | 1.59x |
| Lz20_neumann | 20 | neumann | 40 | 256k | 3.5e-04 | 1.3e-03 | 1.7e-03 | +2.0e-03 | 2.7e-03 | 0.02 | 12 | 1.8 | 1.65x |
| Lz12_pbc | 12 | pbc | 24 | 154k | 1.7e-03 | 5.5e-03 | 3.0e-03 | +2.0e-03 | 3.8e-03 | 0.02 | 9 | 1.8 | 2.22x |
| Lz12_dirichlet | 12 | dirichlet | 24 | 154k | 3.3e-03 | 1.1e-02 | 1.5e-02 | -1.8e-02 | 2.5e-02 | 0.02 | 10 | 1.8 | 2.16x |
| Lz12_neumann | 12 | neumann | 24 | 154k | 1.1e-03 | 3.6e-03 | 4.9e-03 | +5.9e-03 | 8.0e-03 | 0.02 | 9 | 1.8 | 2.22x |
