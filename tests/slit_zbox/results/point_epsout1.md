# z-box comparison: model point, eps_perp 3.24, eps_par 86.4, eps_out 1.0, slit H 5.025 A, h 0.5 A, 4 threads

Reference: cubic 40 A box, periodic z + slab correction. phi_t = phi minus its xy-plane mean, on the planes inside the slit. Step time = median over the MD steps (tol 1e-5).

| case | Lz [A] | z BC | nz | nodes | phi_t rel max | phi_t rel rms | F max/rms | dE [kT] | |dr| after 200 steps [A] | init solve [s] | step [ms] | MG cycles/step | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 40 | pbc | 80 | 512k | 0.0e+00 | 0.0e+00 | 0.0e+00 | +0.0e+00 | 0.0e+00 | 0.81 | 23 | 1.8 | 1.00x |
| Lz40_dirichlet | 40 | dirichlet | 80 | 512k | 8.4e-06 | 3.9e-05 | 3.9e-05 | -7.0e-05 | 5.3e-05 | 0.06 | 26 | 1.8 | 0.90x |
| Lz40_neumann | 40 | neumann | 80 | 512k | 3.1e-06 | 1.7e-05 | 1.5e-05 | -8.5e-06 | 3.4e-05 | 0.05 | 24 | 1.8 | 0.97x |
| Lz30_pbc | 30 | pbc | 60 | 384k | 2.2e-05 | 7.9e-05 | 4.5e-05 | +5.8e-05 | 4.1e-05 | 0.04 | 17 | 1.8 | 1.38x |
| Lz30_dirichlet | 30 | dirichlet | 60 | 384k | 3.1e-05 | 1.2e-04 | 1.5e-04 | -2.0e-04 | 2.4e-04 | 0.04 | 20 | 1.8 | 1.17x |
| Lz30_neumann | 30 | neumann | 60 | 384k | 2.2e-05 | 8.3e-05 | 1.1e-04 | +1.1e-04 | 1.9e-04 | 0.04 | 18 | 1.8 | 1.31x |
| Lz24_pbc | 24 | pbc | 48 | 307k | 6.5e-05 | 2.3e-04 | 1.1e-04 | +1.9e-04 | 1.2e-04 | 0.03 | 15 | 1.8 | 1.60x |
| Lz24_dirichlet | 24 | dirichlet | 48 | 307k | 8.4e-05 | 3.1e-04 | 4.1e-04 | -4.9e-04 | 6.4e-04 | 0.05 | 16 | 1.8 | 1.44x |
| Lz24_neumann | 24 | neumann | 48 | 307k | 6.0e-05 | 2.2e-04 | 2.9e-04 | +3.2e-04 | 4.8e-04 | 0.03 | 15 | 1.8 | 1.55x |
| Lz20_pbc | 20 | pbc | 40 | 256k | 1.3e-04 | 4.4e-04 | 2.2e-04 | +3.5e-04 | 2.4e-04 | 0.02 | 13 | 1.8 | 1.85x |
| Lz20_dirichlet | 20 | dirichlet | 40 | 256k | 1.8e-04 | 6.3e-04 | 8.5e-04 | -9.9e-04 | 1.3e-03 | 0.02 | 13 | 1.8 | 1.73x |
| Lz20_neumann | 20 | neumann | 40 | 256k | 1.1e-04 | 3.9e-04 | 5.3e-04 | +6.0e-04 | 8.5e-04 | 0.02 | 13 | 1.8 | 1.81x |
| Lz12_pbc | 12 | pbc | 24 | 154k | 6.8e-04 | 2.4e-03 | 1.3e-03 | -2.1e-05 | 2.9e-03 | 0.02 | 9 | 1.8 | 2.50x |
| Lz12_dirichlet | 12 | dirichlet | 24 | 154k | 1.6e-03 | 5.3e-03 | 7.4e-03 | -8.5e-03 | 1.2e-02 | 0.02 | 10 | 1.8 | 2.42x |
| Lz12_neumann | 12 | neumann | 24 | 154k | 3.1e-04 | 1.0e-03 | 1.4e-03 | +1.7e-03 | 2.3e-03 | 0.02 | 9 | 1.9 | 2.49x |
