# z-box comparison on 20 trajectory frames: model point, forces qe, eps_perp 3.45, eps_par 86.4, eps_out 1.0

Reference: Lz79.6_neumann. Per frame: max over ions and components of |F - F_ref|, divided by the rms of the total (or of the electrostatic) reference force, same force scheme as the case; then mean and max over the frames.

| case | Lz [A] | z BC | F err/rms(F_tot) mean | max | F err/rms(F_elec) mean | max | phi_t rel rms mean | |dE| [kT] mean | max |
|---|---|---|---|---|---|---|---|---|---|
| Lz79.6_pbc | 79.6 | pbc | 2.6e-10 | 1.5e-09 | 2.6e-07 | 5.7e-07 | 5.8e-07 | 5.0e-07 | 1.5e-06 |
| Lz79.6_neumann | 79.6 | neumann | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| Lz79.6_robin | 79.6 | robin | 2.1e-10 | 1.0e-09 | 2.3e-07 | 5.3e-07 | 4.8e-07 | 6.1e-07 | 1.4e-06 |
| Lz43.78_pbc | 43.78 | pbc | 2.1e-08 | 1.1e-07 | 2.2e-05 | 6.4e-05 | 5.6e-05 | 2.2e-05 | 7.9e-05 |
| Lz43.78_neumann | 43.78 | neumann | 2.4e-08 | 1.1e-07 | 2.6e-05 | 5.7e-05 | 5.4e-05 | 6.9e-05 | 1.6e-04 |
| Lz43.78_robin | 43.78 | robin | 8.9e-10 | 4.2e-09 | 9.7e-07 | 2.6e-06 | 2.5e-06 | 2.5e-06 | 7.1e-06 |
| Lz31.84_pbc | 31.84 | pbc | 1.1e-07 | 5.2e-07 | 1.1e-04 | 3.5e-04 | 2.7e-04 | 7.7e-05 | 2.9e-04 |
| Lz31.84_neumann | 31.84 | neumann | 1.2e-07 | 5.4e-07 | 1.3e-04 | 2.9e-04 | 2.6e-04 | 3.4e-04 | 7.4e-04 |
| Lz31.84_robin | 31.84 | robin | 5.1e-09 | 2.4e-08 | 5.6e-06 | 1.4e-05 | 1.4e-05 | 1.4e-05 | 4.0e-05 |
| Lz23.88_pbc | 23.88 | pbc | 3.3e-07 | 1.7e-06 | 3.5e-04 | 1.1e-03 | 8.1e-04 | 2.6e-04 | 7.7e-04 |
| Lz23.88_neumann | 23.88 | neumann | 3.2e-07 | 1.5e-06 | 3.6e-04 | 8.1e-04 | 7.0e-04 | 9.4e-04 | 2.0e-03 |
| Lz23.88_robin | 23.88 | robin | 2.2e-08 | 1.0e-07 | 2.4e-05 | 5.4e-05 | 5.7e-05 | 5.8e-05 | 1.5e-04 |
| Lz19.9_pbc | 19.9 | pbc | 6.3e-07 | 3.2e-06 | 6.5e-04 | 2.0e-03 | 1.5e-03 | 5.8e-04 | 1.6e-03 |
| Lz19.9_neumann | 19.9 | neumann | 5.1e-07 | 2.3e-06 | 5.7e-04 | 1.3e-03 | 1.1e-03 | 1.5e-03 | 3.1e-03 |
| Lz19.9_robin | 19.9 | robin | 4.7e-08 | 2.2e-07 | 5.2e-05 | 1.2e-04 | 1.2e-04 | 1.3e-04 | 3.3e-04 |
| Lz15.92_pbc | 15.92 | pbc | 1.3e-06 | 7.1e-06 | 1.4e-03 | 3.9e-03 | 2.9e-03 | 1.6e-03 | 4.5e-03 |
| Lz15.92_neumann | 15.92 | neumann | 7.9e-07 | 3.5e-06 | 8.7e-04 | 2.0e-03 | 1.7e-03 | 2.3e-03 | 4.7e-03 |
| Lz15.92_robin | 15.92 | robin | 1.2e-07 | 5.4e-07 | 1.3e-04 | 2.9e-04 | 2.8e-04 | 3.3e-04 | 7.8e-04 |
| Lz11.94_pbc | 11.94 | pbc | 4.4e-06 | 2.5e-05 | 4.4e-03 | 1.2e-02 | 9.1e-03 | 7.3e-03 | 1.9e-02 |
| Lz11.94_neumann | 11.94 | neumann | 1.2e-06 | 5.3e-06 | 1.3e-03 | 2.9e-03 | 2.4e-03 | 3.3e-03 | 6.7e-03 |
| Lz11.94_robin | 11.94 | robin | 1.6e-06 | 8.0e-06 | 1.4e-03 | 2.8e-03 | 1.1e-03 | 3.6e-03 | 1.0e-02 |
