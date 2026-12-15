# Rectangular box checks (point, forces qe), static tol 1e-9; |dF| in units of rms(F); dE in kT

- regress point 40x40x40 static: dF = 0.00e+00, dE = 0.00e+00
- regress point 40x40x40 md: dpos_A = 0.00e+00
- replicate point 40x40 -> 40x80 (along y): dF_copy1 = 9.70e-14, dF_copy2 = 1.00e-13, dE = -1.18e-13
- replicate point 40x40 -> 80x40 (along x): dF_copy1 = 8.79e-14, dF_copy2 = 9.11e-14, dE = 0.00e+00
- transpose point 44x48 vs 48x44: dF = 7.91e-14, dE = 5.88e-14
- transpose point 44x48 vs 48x44, 30 Verlet steps: dpos_A = 7.11e-15, max_disp_A = 1.03e+00
- fd point neumann 44x48x24 (88 x 96 x 48), F_elec vs -(U+ - U-)/2h, 4 ions x 3 axes: max_dF = 2.49e-04, median_dF = 2.38e-12
- fd point robin 44x48x24 (88 x 96 x 48), F_elec vs -(U+ - U-)/2h, 4 ions x 3 axes: max_dF = 2.41e-04, median_dF = 2.42e-12
- fd point pbc 44x48x24 (88 x 96 x 48), F_elec vs -(U+ - U-)/2h, 4 ions x 3 axes: max_dF = 2.40e-04, median_dF = 2.48e-12
