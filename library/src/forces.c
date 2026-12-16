#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "sphere_intersect.h"
#include "mpi_base.h"
#include "mp_structs.h"
#include "linalg.h"

static int pbc_grid_index(int idx, int n) {
    // Same periodic index wrap used elsewhere as (idx + n) % n, generalized for larger offsets.
    idx %= n;
    if (idx < 0) idx += n;
    return idx;
}

static long grid_index_3d(int i, int j, int k, int n) {
    const long nz = grid_zdim(n);   /* [z-box patch] */
    return (long)k + (long)j * nz + (long)i * grid_plane(n);   /* [xy-box patch] i * ny * nz */
}

// /*
// Compute the forces on each particle by computing the field from the potential using finite differences.
// New version computes the field only where the particles are located.

// @param n_grid: the number of grid points in each dimension
// @param n_p: the number of particles
// @param h: the grid spacing
// @param num_neigh: the number of neighbors for each particle
// @param phi: the potential field of size n_grid * n_grid * n_grid
// @param neighbors: Array (x,y,z) of neighbors indexes for each particle (n_p x 8 x 3)
// @param charges: the charges on each particle of size n_p
// @param pos: the positions of the particles of size n_p * 3
// @param forces: the output forces on each particle of size n_p * 3
// @param g: the function to compute the charge assignment

// @return the sum of the charges on the neighbors
// */
double compute_force_fd(
    int n_grid, int n_p, double h, int num_neigh,
    double *phi, long int *neighbors, double *charges, double *pos, double *forces,
    double (*g)(double, double, double)
) {
    int nn3 = num_neigh * 3;
    long int n = n_grid;
    const long int ny = grid_ydim(n_grid), nz = grid_zdim(n_grid);   /* [xy-box patch] q.E forces on n x ny x nz */
    long int n2 = grid_plane(n_grid);

    long int i, j, k, jn, in2;
    long int i0, i1, i2;
    long int j0, j1, j2;
    long int k0, k1, k2;
    double E, qc;

    int n_loc = get_n_loc();
    int n_start = get_n_start();

    double const h2 = 2.0 * h;
    double const L = n * h;
    double const hz = grid_hz(h);   /* [hz patch] z spacing */
    double const Ly = ny * h, Lz = nz * hz;
    double px, py, pz, chg;
    
    // Exchange the top and bottom slices
    mpi_grid_exchange_bot_top(phi, n_loc, n);

    double sum_q = 0.0;
    #pragma omp parallel for private(i, j, k, i0, i1, i2, in2, j0, j1, j2, jn, k0, k1, k2, E, qc, px, py, pz, chg) reduction(+:sum_q)
    for (int ip = 0; ip < n_p; ip++) {
        i0 = ip * nn3;
        j0 = ip*3;
        forces[j0] = 0.0;
        forces[j0+1] = 0.0;
        forces[j0+2] = 0.0;
        px = pos[j0];
        py = pos[j0 + 1];
        pz = pos[j0 + 2];
        chg = charges[ip];
        // printf("ip: %d, chg: %f, px: %f, py: %f, pz: %f L: %f, h: %f\n", ip, chg, px, py, pz, L, h);
        for (int in = 0; in < nn3; in += 3) {
            i1 = i0 + in;
            i = neighbors[i1] - n_start;
            if (i < 0 || i >= n_loc) {
                continue;
            }
            j = neighbors[i1 + 1];
            k = neighbors[i1 + 2];

            in2 = i * n2;
            jn = j * nz;

            qc = chg * g(px - (i+n_start)*h, L, h) * g(py - j*h, Ly, h) * g(pz - k*hz, Lz, hz);
            sum_q += qc;
            // X
            i1 = (i+1) * n2;
            i2 = (i-1) * n2;
            E = (phi[i2 + jn + k] - phi[i1 + jn + k]) / h2;
            forces[j0] += qc * E;
            // Y
            j1 = ((j+1) % ny) * nz;
            j2 = ((j-1 + ny) % ny) * nz;
            E = (phi[in2 + j2 + k] - phi[in2 + j1 + k]) / h2;
            forces[j0 + 1] += qc * E;
            // Z
            k1 = ((k+1) % nz);
            k2 = ((k-1 + nz) % nz);
            E = (phi[in2 + jn + k2] - phi[in2 + jn + k1]) / (2.0 * hz);
            forces[j0 + 2] += qc * E;
        }
    }

    allreduce_sum(&sum_q, 1);
    allreduce_sum(forces, 3 * n_p);

    return sum_q;
}

/*
Compute the particle-particle forces using the tabulated Tosi-Fumi potential

@param n_p: the number of particles
@param L: the size of the box
@param pos: the positions of the particles (n_p, 3)
@param params: the parameters of the potential [A, B, C, D, sigma, alpha, beta] (7, n_p, n_p)
@param r_cut: the cutoff radius
@param forces: the output forces on each particle (n_p, 3)
*/
double compute_tf_forces(int n_p, double L, double *pos, double *params, double r_cut, double *forces) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    int ip, jp;
    int n_p2 = 2 * n_p;
    long int n_p_pow2 = n_p * n_p;
    long int idx1, idx2;

    double *A = params;
    double *B = A + n_p_pow2;
    double *C = B + n_p_pow2;
    double *D = C + n_p_pow2;
    double *sigma_TF = D + n_p_pow2;
    double *alpha = sigma_TF + n_p_pow2;
    double *beta = alpha + n_p_pow2;

    double app;
    double r_diff[3];
    double r_mag, f_mag, V_mag;
    double potential_energy = 0.0;
    double a, b, c, d, sigma, al, be;

    #pragma omp parallel for private(app, ip, jp, r_diff, r_mag, f_mag, V_mag, a, b, c, d, sigma, al, be, idx1, idx2) reduction(+:potential_energy)
    for (int i = 0; i < n_p; i++) {
        r_mag = 0.0;
        ip = i * 3;
        idx1 = i * n_p;
        forces[ip] = 0.0;
        forces[ip + 1] = 0.0;
        forces[ip + 2] = 0.0;
        for (int j = 0; j < n_p; j++) {
            if (i == j) {
                continue;
            }
            jp = 3 * j;
            app = pos[ip] - pos[jp];
            app -= L * round(app / L);
            r_mag = app * app;
            r_diff[0] = app;
            app = pos[ip + 1] - pos[jp + 1];
            app -= Ly * round(app / Ly);   /* [xy-box patch] */
            r_diff[1] = app;
            r_mag += app * app;
            app = pos[ip + 2] - pos[jp + 2];
            app -= Lz * round(app / Lz);
            r_diff[2] = app;
            r_mag += app * app;
            r_mag = sqrt(r_mag);
            if (r_mag > r_cut) {
                continue;
            }
            r_diff[0] /= r_mag;
            r_diff[1] /= r_mag;
            r_diff[2] /= r_mag;
                
            idx2 = idx1 + j;
            a = A[idx2];
            b = B[idx2];
            c = C[idx2];
            d = D[idx2];
            sigma = sigma_TF[idx2];
            al = alpha[idx2];
            be = beta[idx2];

            f_mag = b * a * exp(b * (sigma - r_mag)) - 6 * c / pow(r_mag, 7) - 8 * d / pow(r_mag, 9) - al;
            V_mag = a * exp(b * (sigma - r_mag)) - c / pow(r_mag, 6) - d / pow(r_mag, 8) + al * r_mag + be;

            forces[ip] += f_mag * r_diff[0];
            forces[ip + 1] += f_mag * r_diff[1];
            forces[ip + 2] += f_mag * r_diff[2];

            potential_energy += V_mag;
        }
    }

    return potential_energy / 2;
}


/*
Compute the particle-particle forces using the tabulated Lennard-Jones potential

@param n_p: the number of particles
@param L: the size of the box
@param pos: the positions of the particles (n_p, 3)
@param params: the parameters of the potential [sigma, epsilon] (4, n_p, n_p)
@param r_cut: the cutoff radius
@param forces: the output forces on each particle (n_p, 3)
*/
double compute_lj_forces(int n_p, double L, double *pos, double *params, double r_cut, double *forces) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    int ip, jp;
    int n_p2 = 2 * n_p;
    long int n_p_pow2 = n_p * n_p;
    long int idx1, idx2;

    double *sigma_lj = params;
    double *epsilon_lj = sigma_lj + n_p_pow2;
    double *alpha = epsilon_lj + n_p_pow2;
    double *beta = alpha + n_p_pow2;

    double app;
    double r_diff[3];
    double r_mag, f_mag, V_mag;
    double potential_energy = 0.0;
    double epsilon, sigma, al, be;
    /* [WCA patch 2026-11-23] MAZE_LJ_WCA=1: purely repulsive LJ (Weeks-Chandler-Andersen), per-pair cutoff 2^(1/6) sigma,
     * U = 4e[(s/r)^12-(s/r)^6] + e (alpha = 0, beta = e set in particles_init_potential_lj), as LAMMPS lj/cut with rc = 2^(1/6) sigma */
    static int wca = -1;
    if (wca < 0) { const char *w = getenv("MAZE_LJ_WCA"); wca = (w != NULL && atoi(w) != 0); }
    const double wca_fac = 1.122462048309373;

    #pragma omp parallel for private(app, ip, jp, r_diff, r_mag, f_mag, V_mag, epsilon, sigma, al, be, idx1, idx2) reduction(+:potential_energy)
    for (int i = 0; i < n_p; i++) {
        r_mag = 0.0;
        ip = i * 3;
        idx1 = i * n_p;
        forces[ip] = 0.0;
        forces[ip + 1] = 0.0;
        forces[ip + 2] = 0.0;
        for (int j = 0; j < n_p; j++) {
            if (i == j) {
                continue;
            }
            jp = 3 * j;
            app = pos[ip] - pos[jp];
            app -= L * round(app / L);
            r_mag = app * app;
            r_diff[0] = app;
            app = pos[ip + 1] - pos[jp + 1];
            app -= Ly * round(app / Ly);   /* [xy-box patch] */
            r_diff[1] = app;
            r_mag += app * app;
            app = pos[ip + 2] - pos[jp + 2];
            app -= Lz * round(app / Lz);
            r_diff[2] = app;
            r_mag += app * app;
            r_mag = sqrt(r_mag);
            if (r_mag > r_cut) {
                continue;
            }
            r_diff[0] /= r_mag;
            r_diff[1] /= r_mag;
            r_diff[2] /= r_mag;
                
            idx2 = idx1 + j;
            sigma = sigma_lj[idx2];
            epsilon = epsilon_lj[idx2];
            al = alpha[idx2];
            be = beta[idx2];
            if (wca && r_mag > wca_fac * sigma) continue;

            //write f_mag and V_mag for lennard-jones potential
            f_mag = 4 * epsilon * (12 * pow(sigma / r_mag, 12) - 6 * pow(sigma / r_mag, 6)) / r_mag - al;
            V_mag = 4 * epsilon * (pow(sigma / r_mag, 12) - pow(sigma / r_mag, 6)) + al * r_mag + be;

            forces[ip] += f_mag * r_diff[0];
            forces[ip + 1] += f_mag * r_diff[1];
            forces[ip + 2] += f_mag * r_diff[2];

            potential_energy += V_mag;
        }
    }

    return potential_energy / 2;
}

/*
 * Pairwise reduction of the SPHERE dielectric map.  Across a layer of width h
 * centred at contact, f is the fraction inside the ionic spheres and the
 * dielectric is mixed harmonically:
 *     1/eps(r) = f/eps_int + (1-f)/eps_s.
 * The homogeneous 1/eps_s field is already present in forces; this routine
 * adds only q_i q_j f (1/eps_int - 1/eps_s) / r and its exact derivative.
 */
double compute_sphere_pairwise_harmonic_correction(
    int n_p, double L, double h, double eps_int, double eps_s,
    const double *charges, const double *pos, const double *radii, double *forces
) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    double correction_energy = 0.0;
    const int size = 3 * n_p;
    const double delta_inv_eps = 1.0 / eps_int - 1.0 / eps_s;

    #pragma omp parallel reduction(+:correction_energy, forces[:size])
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_p; i++) {
            const int ip = 3 * i;
            for (int j = i + 1; j < n_p; j++) {
                const int jp = 3 * j;
                double dr[3];
                double r2 = 0.0;
                for (int k = 0; k < 3; k++) {
                    dr[k] = pos[ip + k] - pos[jp + k];
                    dr[k] -= (k == 2 ? Lz : (k == 1 ? Ly : L)) * round(dr[k] / (k == 2 ? Lz : (k == 1 ? Ly : L)));
                    r2 += dr[k] * dr[k];
                }
                const double r = sqrt(r2);
                if (r == 0.0) {
                    continue;
                }

                const double contact = radii[i] + radii[j];
                const double lower = contact - 0.5 * h;
                const double upper = contact + 0.5 * h;
                double frac;
                double dfrac_dr;
                if (r <= lower) {
                    frac = 1.0;
                    dfrac_dr = 0.0;
                } else if (r < upper) {
                    frac = (upper - r) / h;
                    dfrac_dr = -1.0 / h;
                } else {
                    continue;
                }

                const double qij = charges[i] * charges[j];
                const double inv_r = 1.0 / r;

                correction_energy += qij * delta_inv_eps * frac * inv_r;
                const double f_mag = qij * delta_inv_eps * (
                    frac * inv_r * inv_r - dfrac_dr * inv_r
                );
                for (int k = 0; k < 3; k++) {
                    const double f_k = f_mag * dr[k] * inv_r;
                    forces[ip + k] += f_k;
                    forces[jp + k] -= f_k;
                }
            }
        }
    }
    return correction_energy;
}

/*
 * Pairwise Ribar dielectric window with pair-specific contact distances.
 * For contact = R_i + R_j and outward width Delta:
 *
 *   eps(r) = eps_int                                      r <= contact
 *          = eps_int + (eps_s-eps_int)(r-contact)/Delta  contact < r < contact+Delta
 *          = eps_s                                        r >= contact+Delta.
 *
 * The homogeneous Coulomb contribution at eps_s is already in forces.  This
 * routine adds the correction q_i q_j [1/eps(r)-1/eps_s]/r and its exact
 * radial derivative.  This follows Ribar et al.'s linear ramp in eps rather
 * than the harmonic (linear-in-1/eps) edge mixing used by SPHERE.
 */
double compute_ribar_window_pairwise_correction(
    int n_p, double L, double window, double eps_int, double eps_s,
    const double *charges, const double *pos, const double *radii, double *forces
) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    double correction_energy = 0.0;
    const int size = 3 * n_p;
    const double deps_dr_window = (eps_s - eps_int) / window;

    #pragma omp parallel reduction(+:correction_energy, forces[:size])
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_p; i++) {
            const int ip = 3 * i;
            for (int j = i + 1; j < n_p; j++) {
                const int jp = 3 * j;
                double dr[3];
                double r2 = 0.0;
                for (int k = 0; k < 3; k++) {
                    dr[k] = pos[ip + k] - pos[jp + k];
                    dr[k] -= (k == 2 ? Lz : (k == 1 ? Ly : L)) * round(dr[k] / (k == 2 ? Lz : (k == 1 ? Ly : L)));
                    r2 += dr[k] * dr[k];
                }
                const double r = sqrt(r2);
                if (r == 0.0) {
                    continue;
                }

                const double contact = radii[i] + radii[j];
                const double upper = contact + window;
                if (r >= upper) {
                    continue;
                }

                double eps_d = eps_int;
                double deps_dr = 0.0;
                if (r > contact) {
                    eps_d += deps_dr_window * (r - contact);
                    deps_dr = deps_dr_window;
                }

                const double qij = charges[i] * charges[j];
                const double inv_r = 1.0 / r;
                const double inv_eps = 1.0 / eps_d;
                const double delta_inv_eps = inv_eps - 1.0 / eps_s;

                correction_energy += qij * delta_inv_eps * inv_r;
                const double f_mag = qij * (
                    delta_inv_eps * inv_r * inv_r
                    + deps_dr * inv_eps * inv_eps * inv_r
                );
                for (int k = 0; k < 3; k++) {
                    const double f_k = f_mag * dr[k] * inv_r;
                    forces[ip + k] += f_k;
                    forces[jp + k] -= f_k;
                }
            }
        }
    }
    return correction_energy;
}


/*
Compute the particle-particle forces using the SC repulsive potential

@param n_p: the number of particles
@param L: the size of the box
@param pos: the positions of the particles (n_p, 3)
@param params: the parameters of the potential [nu, d, B] (3)
@param r_cut: the cutoff radius
@param forces: the output forces on each particle (n_p, 3)
*/
double compute_sc_forces(int n_p, double L, double *pos, double *params, double r_cut, double *forces) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    int i, j, k, ip, jp;
    double nu, d, B_nu, alpha, beta;
    double potential_energy = 0.0;

    int size = n_p * 3;

    double app;
    double r_diff[3];
    double r_mag, f_mag, V_mag;
    double d_over_r_pow;
    double f_k;

    nu    = params[0];
    d     = params[1];
    B_nu  = params[2];
    alpha = params[3];
    beta  = params[4];

    memset(forces, 0, size * sizeof(double));

    #pragma \
        omp parallel private(i, j, k, ip, jp, r_diff, r_mag, f_mag, f_k, V_mag, d_over_r_pow) \
        reduction(+:potential_energy, forces[:size])
    #pragma omp for schedule(static)
    for (i = 0; i < n_p; i++) {
        ip = 3 * i;
        for (j = i + 1; j < n_p; j++) {
            jp = 3 * j;

            r_mag = 0.0;
            for (k = 0; k < 3; k++) {
                app = pos[ip + k] - pos[jp + k];
                app -= (k == 2 ? Lz : (k == 1 ? Ly : L)) * round(app / (k == 2 ? Lz : (k == 1 ? Ly : L)));
                r_mag += app * app;
                r_diff[k] = app;
            }

            r_mag = sqrt(r_mag);
            if (r_mag > r_cut) {
                continue;
            }

            d_over_r_pow = pow(d / r_mag, nu);
            V_mag = B_nu * d_over_r_pow + alpha * r_mag + beta;
            f_mag = B_nu * nu * d_over_r_pow / r_mag - alpha;

            for (k = 0; k < 3; k++) {
                f_k = f_mag * r_diff[k] / r_mag;
                forces[ip + k] += f_k;
                forces[jp + k] -= f_k;
            }

            potential_energy += V_mag;
        }
    }
    return potential_energy;
}

/*
Compute SC forces with one shifted-force parameter set per particle-type pair.
Each interleaved parameter record is [nu, d, B_nu, alpha, beta].
*/
double compute_sc_forces_pairwise(
    int n_p, int n_typ, double L, const int *types, double *pos,
    double *params, double r_cut, double *forces
) {
    const double Lz = grid_Lz(L);   /* [z-box patch] z period */
    const double Ly = grid_Ly(L);   /* [xy-box patch] y period */
    const int size = n_p * 3;
    double potential_energy = 0.0;
    memset(forces, 0, size * sizeof(double));

    #pragma omp parallel reduction(+:potential_energy, forces[:size])
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_p; i++) {
            const int ip = 3 * i;
            for (int j = i + 1; j < n_p; j++) {
                const int jp = 3 * j;
                double r_diff[3];
                double r2 = 0.0;
                for (int k = 0; k < 3; k++) {
                    double delta = pos[ip + k] - pos[jp + k];
                    delta -= (k == 2 ? Lz : (k == 1 ? Ly : L)) * round(delta / (k == 2 ? Lz : (k == 1 ? Ly : L)));
                    r_diff[k] = delta;
                    r2 += delta * delta;
                }
                const double r_mag = sqrt(r2);
                if (r_mag > r_cut) {
                    continue;
                }
                const long int pair = (long int)types[i] * n_typ + types[j];
                const double *pair_params = params + 5 * pair;
                const double nu = pair_params[0];
                const double d = pair_params[1];
                const double B_nu = pair_params[2];
                const double alpha = pair_params[3];
                const double beta = pair_params[4];
                const double d_over_r_pow = pow(d / r_mag, nu);
                const double V_mag = B_nu * d_over_r_pow + alpha * r_mag + beta;
                const double f_mag = B_nu * nu * d_over_r_pow / r_mag - alpha;

                for (int k = 0; k < 3; k++) {
                    const double f_k = f_mag * r_diff[k] / r_mag;
                    forces[ip + k] += f_k;
                    forces[jp + k] -= f_k;
                }
                potential_energy += V_mag;
            }
        }
    }
    return potential_energy;
}


/*
Compute the stress tensor forces on particles

@param g: the grid structure containing the grid parameters
@param p: the particles structure containing the particle parameters
@param phi: the potential field of size n_grid * n_grid * n_grid
@param out_forces: the output forces on each particle of size n_p * 3
*/
void compute_stress_tensor_forces_dbc(
    int n, double eps_s, int n_p,
    double L, double h, const double *phi, const unsigned int *region,
    double *pos, double *solv_radii, double *out_forces
) {
    mpi_fprintf(stderr, "`compute_stress_tensor_forces_dbc` should not be used YET!!\n");
    exit(1);
    const double stress_prefactor = 1.0 / (4.0 * M_PI);

    double h2 = h * h;

    double Ex, Ey, Ez;

    #pragma omp parallel for private(Ex, Ey, Ez)
    for (int p_idx = 0; p_idx < n_p; p_idx++) {
        int ip = round(pos[p_idx * 3 + 0] / h);
        int jp = round(pos[p_idx * 3 + 1] / h);
        int kp = round(pos[p_idx * 3 + 2] / h);
        int num_points_min = ceil(solv_radii[p_idx] / h) + 1;
        // +1 rispetto al cubo: garantisce che idx_a sia sempre nel solvente anche quando
        // il centro della particella è sfasato di 0.5*h dal punto di griglia più vicino.
        // Con R = num_points_min la faccia assiale più vicina è a (R-1.5)*h dal centro reale
        // (caso peggiore), potenzialmente dentro la molecola; con R+1 la distanza minima
        // sale a (R-0.5)*h = (num_points_min+0.5)*h >= solv_radii + 0.5*h.
        int R2 = (num_points_min + 1) * (num_points_min + 1);

        for (int di = -num_points_min; di <= num_points_min; di++) {
            for (int dj = -num_points_min; dj <= num_points_min; dj++) {
                for (int dk = -num_points_min; dk <= num_points_min; dk++) {
                    if (di*di + dj*dj + dk*dk >= R2) continue;

                    int i = ip + di, j = jp + dj, k = kp + dk;
                    if (i < 1 || i >= n-1 || j < 1 || j >= n-1 || k < 1 || k >= n-1) continue;

                    long idx_a = (long)k + (long)j * n + (long)i * n * n;
                    // Multi-particella: salta se idx_a è dentro la regione molecolare
                    // (evita di usare eps_s in una zona con eps diversa).
                    if (region != NULL && region[idx_a] != 0) continue;

                    long idx_b;

                    // +x face
                    if ((di+1)*(di+1) + dj*dj + dk*dk >= R2) {
                        idx_b = idx_a + n * n;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = -(phi[idx_b] - phi[idx_a]) / h;
                            Ey = -((phi[idx_a + n] - phi[idx_a - n]) + (phi[idx_b + n] - phi[idx_b - n])) / (4.0 * h);
                            Ez = -((phi[idx_a + 1] - phi[idx_a - 1]) + (phi[idx_b + 1] - phi[idx_b - 1])) / (4.0 * h);
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * eps_s * (Ex*Ex - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * eps_s * Ex*Ey;
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * eps_s * Ex*Ez;
                        }
                    }

                    // -x face
                    if ((di-1)*(di-1) + dj*dj + dk*dk >= R2) {
                        idx_b = idx_a - n * n;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = (phi[idx_b] - phi[idx_a]) / h;
                            Ey = -((phi[idx_a + n] - phi[idx_a - n]) + (phi[idx_b + n] - phi[idx_b - n])) / (4.0 * h);
                            Ez = -((phi[idx_a + 1] - phi[idx_a - 1]) + (phi[idx_b + 1] - phi[idx_b - 1])) / (4.0 * h);
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * (-1.0) * eps_s * (Ex*Ex - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * (-1.0) * eps_s * Ex*Ey;
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * (-1.0) * eps_s * Ex*Ez;
                        }
                    }

                    // +y face
                    if (di*di + (dj+1)*(dj+1) + dk*dk >= R2) {
                        idx_b = idx_a + n;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = -((phi[idx_a + n*n] - phi[idx_a - n*n]) + (phi[idx_b + n*n] - phi[idx_b - n*n])) / (4.0 * h);
                            Ey = -(phi[idx_b] - phi[idx_a]) / h;
                            Ez = -((phi[idx_a + 1] - phi[idx_a - 1]) + (phi[idx_b + 1] - phi[idx_b - 1])) / (4.0 * h);
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * eps_s * Ey*Ex;
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * eps_s * (Ey*Ey - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * eps_s * Ey*Ez;
                        }
                    }

                    // -y face
                    if (di*di + (dj-1)*(dj-1) + dk*dk >= R2) {
                        idx_b = idx_a - n;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = -((phi[idx_a + n*n] - phi[idx_a - n*n]) + (phi[idx_b + n*n] - phi[idx_b - n*n])) / (4.0 * h);
                            Ey = (phi[idx_b] - phi[idx_a]) / h;
                            Ez = -((phi[idx_a + 1] - phi[idx_a - 1]) + (phi[idx_b + 1] - phi[idx_b - 1])) / (4.0 * h);
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * (-1.0) * eps_s * Ey*Ex;
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * (-1.0) * eps_s * (Ey*Ey - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * (-1.0) * eps_s * Ey*Ez;
                        }
                    }

                    // +z face
                    if (di*di + dj*dj + (dk+1)*(dk+1) >= R2) {
                        idx_b = idx_a + 1;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = -((phi[idx_a + n*n] - phi[idx_a - n*n]) + (phi[idx_b + n*n] - phi[idx_b - n*n])) / (4.0 * h);
                            Ey = -((phi[idx_a + n] - phi[idx_a - n]) + (phi[idx_b + n] - phi[idx_b - n])) / (4.0 * h);
                            Ez = -(phi[idx_b] - phi[idx_a]) / h;
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * eps_s * Ez*Ex;
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * eps_s * Ez*Ey;
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * eps_s * (Ez*Ez - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                        }
                    }

                    // -z face
                    if (di*di + dj*dj + (dk-1)*(dk-1) >= R2) {
                        idx_b = idx_a - 1;
                        if (region == NULL || region[idx_b] == 0) {
                            Ex = -((phi[idx_a + n*n] - phi[idx_a - n*n]) + (phi[idx_b + n*n] - phi[idx_b - n*n])) / (4.0 * h);
                            Ey = -((phi[idx_a + n] - phi[idx_a - n]) + (phi[idx_b + n] - phi[idx_b - n])) / (4.0 * h);
                            Ez = (phi[idx_b] - phi[idx_a]) / h;
                            out_forces[p_idx * 3 + 0] += h2 * stress_prefactor * (-1.0) * eps_s * Ez*Ex;
                            out_forces[p_idx * 3 + 1] += h2 * stress_prefactor * (-1.0) * eps_s * Ez*Ey;
                            out_forces[p_idx * 3 + 2] += h2 * stress_prefactor * (-1.0) * eps_s * (Ez*Ez - 0.5*(Ex*Ex + Ey*Ey + Ez*Ez));
                        }
                    }
                }
            }
        }
    }
}

/*
Compute the electrostatic forces by integrating the Maxwell stress tensor on the
closed boundary of the control volume of each ion.

The control volume of ion i is V_i = {nodes with st_owner == i}, i.e. its Voronoi
cell restricted to the union of the integration balls (R = r_solv + 2h). The
boundary of a finite set of cells is closed by construction, whatever the mutual
interpenetration of the balls. Its faces are of two kinds:
  - towards a node with st_owner == ST_OWNER_NONE: the outer surface;
  - towards a node owned by another ion: the wall separating the two ions.
Both reduce to the single test `st_owner[idx_b] != p_idx`.

Wall faces are visited twice, from i and from j, with opposite normals, so their
contributions cancel in the sum: the total force is unchanged, only the single
forces are.

When the owner map was never filled (dielectric maps other than SPHERE it is
ST_OWNER_NONE everywhere) the old purely geometric criterion is used instead.

The stress tensor theorem holds only on a surface at constant eps. When two ions
are closer than ~2 cells the wall crosses the dielectric discontinuity, and a face
evaluated with the mixed eps of its grid edge and with phi read at nodes inside a
cavity attributes the (huge, nearly cancelling) cavity-boundary force of one ion
to the other, with a sign that depends on the grid phase. Every face is therefore
evaluated on the SOLVENT side of the cavity surface:

  - eps on the face is eps_s;
  - the normal field follows from the continuity of D_n along the edge, which is
    the same 1D series model that defines the edge eps (`wha` in grid_general.c):
    E_n = (eps_edge / eps_s) * dphi / h;
  - a reference to phi at a node inside a cavity (region == 1), seen from a solvent
    node along a grid edge, is replaced by the potential at the point where that
    edge crosses the sphere, at the reduced distance (1 - f) h, with f the inside
    fraction of the edge recovered by inverting `wha` from the edge eps;
  - the transverse field of the face is the 4-point average of the two edge
    nodes, but a node inside a cavity does not contribute: only the solvent node's
    (corrected) centred difference is used;
  - if both nodes are inside two different cavities (gap < 1 cell) but the edge
    still crosses a solvent lamina (f < 1), the face is evaluated in the lamina:
    eps_s, E_n as above, E_t = 0 (there is no solvent node on the edge to read it
    from, and the lamina is normal to the edge). If f = 1 (overlapping spheres,
    or both nodes in the same sphere) the face keeps the plain grid formula.

Faces at least one cell away from any cavity are unchanged: this only touches the
faces whose 10-node stencil sees a cavity node.
*/
typedef struct {
    int n, ny, nz;   /* [z-box patch] nz nodes along z; [xy-box patch] ny along y */
    const double *phi;
    const unsigned int *region;
    const double *eps[3];
    double eps_s, eps_m, h;
    double eps_bg[3];  // [slit_dsl patch] uniaxial background: (eps_s, eps_s, eps_perp)
} st_ss_ctx;

static long st_ss_idx(const st_ss_ctx *c, const int q[3]) {
    // q[0] is the local slab index (ghost slices at -1 and n_loc are valid), j
    // and k wrap periodically.
    return grid_index_3d(q[0], pbc_grid_index(q[1], c->ny), pbc_grid_index(q[2], c->nz), c->n);
}

static int st_ss_inside(const st_ss_ctx *c, const int q[3]) {
    return c->region != NULL && c->region[st_ss_idx(c, q)] == 1u;
}

static double st_ss_edge_eps(const st_ss_ctx *c, const int m[3], int ax, int s) {
    // Edge eps is stored on the node with the lower index along the edge.
    int q[3] = {m[0], m[1], m[2]};
    if (s < 0) q[ax] -= 1;
    return c->eps[ax][st_ss_idx(c, q)];
}

static double st_edge_fraction(double eps_e, double eps_s, double eps_m) {
    // Inverse of wha(eps_m, eps_s, f) = 1 / (f / eps_m + (1 - f) / eps_s).
    if (eps_m == eps_s) return 0.0;
    double f = (1.0 / eps_e - 1.0 / eps_s) / (1.0 / eps_m - 1.0 / eps_s);
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    return f;
}

/* Potential seen from solvent node m looking at its neighbour m + s e_ax, and
 * the distance to it in units of h. If the neighbour is inside a cavity the
 * pair (phi, distance) refers to the point where the edge crosses the sphere,
 * with phi_s from the continuity of D_n along the edge. */
static double st_ss_phi_ref(const st_ss_ctx *c, const int m[3], int ax, int s, double *dist) {
    int q[3] = {m[0], m[1], m[2]};
    q[ax] += s;
    const double pc = c->phi[st_ss_idx(c, q)];
    *dist = 1.0;
    if (!st_ss_inside(c, q) || st_ss_inside(c, m)) return pc;
    const double eb = c->eps_bg[ax];  // [slit_dsl patch] background eps of this edge axis
    const double f = st_edge_fraction(st_ss_edge_eps(c, m, ax, s), eb, c->eps_m);
    const double d = 1.0 - f;
    const double pm = c->phi[st_ss_idx(c, m)];
    *dist = d;
    if (d < 1e-9) return pm;
    return (eb * f * pm + c->eps_m * d * pc) / (eb * f + c->eps_m * d);
}

/* -dphi/dx_t at node m: plain centred difference, or the corrected one when
 * `correct` is set and m is a solvent node. */
static double st_ss_dphi_t(const st_ss_ctx *c, const int m[3], int t, int correct) {
    int qp[3] = {m[0], m[1], m[2]}, qm[3] = {m[0], m[1], m[2]};
    qp[t] += 1; qm[t] -= 1;
    const double plain = -(c->phi[st_ss_idx(c, qp)] - c->phi[st_ss_idx(c, qm)]) / (2.0 * c->h);
    if (!correct || st_ss_inside(c, m)) return plain;
    double dp, dm;
    const double pp = st_ss_phi_ref(c, m, t, +1, &dp);
    const double pmn = st_ss_phi_ref(c, m, t, -1, &dm);
    if (dp + dm < 1e-6) return plain;
    return -(pp - pmn) / ((dp + dm) * c->h);
}

int st_wall_active(void);   /* [st wall patch] grid_general.c */
int electrode_active(void);
int slab_bg_layers(const double **sx, const double **sz, double *zc, double *H, double *eps_o);
double electrode_node_charge(double phi, int k, double h, double L);

void compute_stress_tensor_forces_pbc(
    int n, double eps_s, double eps_perp, double eps_int, int n_p,
    double L, double h, double *phi, const unsigned int *region,
    const unsigned int *st_owner,
    double *eps_x, double *eps_y, double *eps_z,
    double *pos, double *solv_radii, double *out_forces
) {
    const double stress_prefactor = 1.0 / (4.0 * M_PI);
    const double h2 = h * h;

    const int n_loc = get_n_loc();
    const int nz = grid_zdim(n);          /* [z-box patch] */
    const double Lz = grid_Lz(L);
    const int n_start = get_n_start();
    // Exchange the top and bottom slices. The dielectric edges are exchanged too
    // because their ghost state is not guaranteed at call time.
    mpi_grid_exchange_bot_top(phi, n_loc, n);
    if (eps_x != NULL) mpi_grid_exchange_bot_top(eps_x, n_loc, n);
    if (eps_y != NULL) mpi_grid_exchange_bot_top(eps_y, n_loc, n);
    if (eps_z != NULL) mpi_grid_exchange_bot_top(eps_z, n_loc, n);

    st_ss_ctx ctx;
    ctx.n = n; ctx.ny = grid_ydim(n); ctx.nz = nz; ctx.phi = phi; ctx.region = region;
    ctx.eps[0] = eps_x; ctx.eps[1] = eps_y; ctx.eps[2] = eps_z;
    ctx.eps_s = eps_s; ctx.eps_m = eps_int; ctx.h = h;
    ctx.eps_bg[0] = eps_s; ctx.eps_bg[1] = eps_s; ctx.eps_bg[2] = eps_perp;
    const int has_eps = eps_x != NULL && eps_y != NULL && eps_z != NULL;
    /* [st wall patch] background eps per layer (x,y edges of plane k: bsx[k]; z edge k -> k+1: bsz[k]) and the barrier closure */
    const double *bsx = NULL, *bsz = NULL; double wzc = 0.0, wH = 0.0, weo = 1.0;
    const int wall_any = st_wall_active() && slab_bg_layers(&bsx, &bsz, &wzc, &wH, &weo) == nz;
    const int wall = wall_any && !electrode_active();
    /* [st wall patch, metal] grounded TF electrode: the control volume includes the owned nodes of the first metal plane
     * (interface plane) and is closed inside the metal; the force on the enclosed induced charge, sum q_ind E (node field), is
     * subtracted (analogue of the dielectric interface patch). */
    const int wallm = wall_any && electrode_active();
    /* With the slab clip the owner map has unowned nodes inside the integration balls (beyond the interface); the old
     * geometric fallback then adds open pieces of ball surface in the barrier. MAZE_ST_SKIP_UNOWNED=1 (implied by
     * MAZE_ST_WALL) skips them. */
    const char *su = getenv("MAZE_ST_SKIP_UNOWNED");
    const int st_skip_unowned = wall_any || (su != NULL && atoi(su) != 0);

    #pragma omp parallel for
    for (int p_idx = 0; p_idx < n_p; p_idx++) {
        const int ip = round(pos[p_idx * 3 + 0] / h);
        const int jp = round(pos[p_idx * 3 + 1] / h);
        const int kp = round(pos[p_idx * 3 + 2] / h);
        const int num_points_min = ceil(solv_radii[p_idx] / h) + 1 + (wall_any ? 1 : 0);   // [st wall patch] barrier plane can lie 1 node beyond the ball
        const int R2 = wall_any ? (num_points_min + 2) * (num_points_min + 2) : (num_points_min + 1) * (num_points_min + 1);

        for (int di = -num_points_min; di <= num_points_min; di++) {
            const int i = pbc_grid_index(ip + di, n) - n_start; // Local index
            if (i < 0 || i >= n_loc) continue;
            for (int dj = -num_points_min; dj <= num_points_min; dj++) {
                const int j = pbc_grid_index(jp + dj, ctx.ny);   /* [xy-box patch] */
                for (int dk = -num_points_min; dk <= num_points_min; dk++) {
                    // V_i is contained in the integration ball of i, so this only
                    // bounds the cost of the loop: it excludes no node of V_i.
                    if (di * di + dj * dj + dk * dk >= R2) continue;
                    const int k = pbc_grid_index(kp + dk, nz);
                    const int a[3] = {i, j, k};
                    const long idx_a = grid_index_3d(i, j, k, n);

                    // ST_OWNER_NONE means the map was never filled (dielectric
                    // maps other than SPHERE): fall back to the old behaviour.
                    const int owned = (st_owner != NULL && st_owner[idx_a] != ST_OWNER_NONE);
                    if (owned) {
                        if (st_owner[idx_a] != (unsigned int)p_idx) continue;
                    } else if (st_skip_unowned) {
                        continue;   // [st wall patch] owner map in use: a node of nobody is outside every control volume
                    } else {
                        if (region != NULL && region[idx_a] == 1) continue;
                    }
                    const int d[3] = {di, dj, dk};
                    if (wallm && owned) {   /* [st wall patch, metal] subtract the force on the enclosed induced charge */
                        double dza = a[2] * h - wzc; dza -= Lz * round(dza / Lz);
                        if (fabs(fabs(dza) - wH) < 1e-6 * h) {
                            const double qn = electrode_node_charge(phi[idx_a], a[2], h, L);
                            for (int t = 0; t < 3; t++) {
                                int bp[3] = {a[0], a[1], a[2]}, bm[3] = {a[0], a[1], a[2]};
                                bp[t] += 1; bm[t] -= 1;
                                const double Et = -(phi[st_ss_idx(&ctx, bp)] - phi[st_ss_idx(&ctx, bm)]) / (2.0 * h);
                                out_forces[p_idx * 3 + t] -= qn * Et;
                            }
                        }
                    }

                    // The six faces of node a: normal along axis `ax`, sign `s`.
                    for (int ax = 0; ax < 3; ax++) {
                        for (int s = -1; s <= 1; s += 2) {
                            int b[3] = {a[0], a[1], a[2]};
                            b[ax] += s;
                            const long idx_b = st_ss_idx(&ctx, b);
                            int keep;
                            double eps_f;
                            double eb = ctx.eps_bg[ax];  // [slit_dsl patch]
                            double ebt[3] = {ctx.eps_bg[0], ctx.eps_bg[1], ctx.eps_bg[2]};
                            if (wall_any) {   // [st wall patch] local background eps of this face (barrier faces: eps_o)
                                const int ka = a[2], kb = pbc_grid_index(a[2] + (ax == 2 ? s : 0), nz);
                                const int klo = (ax == 2) ? (s > 0 ? ka : kb) : ka;
                                if (ax == 2) { eb = bsz[klo]; ebt[0] = ebt[1] = 0.5 * (bsx[ka] + bsx[kb]); ebt[2] = eb; }
                                else { eb = bsx[ka]; ebt[0] = ebt[1] = eb; ebt[2] = 0.5 * (bsz[ka] + bsz[pbc_grid_index(ka - 1, nz)]); }
                            }
                            if (owned) {
                                keep = (st_owner[idx_b] != (unsigned int)p_idx);
                                eps_f = has_eps ? st_ss_edge_eps(&ctx, a, ax, s) : eb;
                            } else {
                                int dd[3] = {d[0], d[1], d[2]};
                                dd[ax] += s;
                                keep = (dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2] >= R2) &&
                                       (region == NULL || region[idx_b] == 0);
                                eps_f = eb;
                            }
                            if (!keep) continue;

                            const int in_a = st_ss_inside(&ctx, a);
                            const int in_b = st_ss_inside(&ctx, b);
                            // Both nodes inside two cavities: the face is evaluated
                            // in the solvent lamina crossed by the edge, if any.
                            const int lamina = in_a && in_b && owned && has_eps &&
                                (1.0 - st_edge_fraction(eps_f, eb, eps_int)) > 1e-9;
                            st_ss_ctx lctx = ctx;   // [st wall patch] local background for the cavity-side corrections
                            if (wall_any) { lctx.eps_bg[0] = ebt[0]; lctx.eps_bg[1] = ebt[1]; lctx.eps_bg[2] = ebt[2]; lctx.eps_bg[ax] = eb; }
                            const int correct = has_eps && (!(in_a && in_b) || lamina);

                            double E[3];
                            E[ax] = -s * (phi[idx_b] - phi[idx_a]) / h;
                            if (correct) {
                                E[ax] *= eps_f / eb;   // D_n continuous along the edge
                                eps_f = eb;
                            }
                            for (int t = 0; t < 3; t++) {
                                if (t == ax) continue;
                                if (lamina) { E[t] = 0.0; continue; }
                                const double da = st_ss_dphi_t(&lctx, a, t, correct);
                                const double db = st_ss_dphi_t(&lctx, b, t, correct);
                                if (correct && (in_a != in_b)) {
                                    E[t] = in_a ? db : da;
                                } else {
                                    E[t] = 0.5 * (da + db);
                                }
                            }
                            /* [slit_dsl patch] anisotropic Maxwell tensor T_ij = E_i D_j - 1/2 delta_ij E.D.
                             * D_ax = eps_f E_ax (eps_f = eb on solvent-side faces); transverse D_t uses the
                             * background eps of axis t on solvent-side faces, eps_f otherwise (inside a
                             * cavity, isotropic). For eps_perp == eps_s this reduces exactly to the original. */
                            double D[3];
                            for (int t = 0; t < 3; t++) {
                                D[t] = (t == ax) ? eps_f * E[t] : (correct ? (wall_any ? ebt[t] : ctx.eps_bg[t]) : eps_f) * E[t];
                            }
                            const double edd = E[0] * D[0] + E[1] * D[1] + E[2] * D[2];
                            const double c0 = h2 * stress_prefactor * s;
                            for (int t = 0; t < 3; t++) {
                                out_forces[p_idx * 3 + t] += c0 * (E[t] * D[ax] - (t == ax ? 0.5 * edd : 0.0));
                            }
                            if (wall && ax == 2) {
                                /* [st wall patch] closing face in the barrier (a in the first barrier plane, b beyond it):
                                 * subtract the force of the enclosed interface patch, int (T_zz^slab - T_zz^barrier) dA with
                                 * D_z, E_t continuous across the interface and read on this face:
                                 * J = 1/2 D_z^2 (1/eps_perp - 1/eps_o) - 1/2 E_t^2 (eps_par - eps_o); bottom: -J dA, top: +J dA. */
                                double dza = a[2] * h - wzc; dza -= Lz * round(dza / Lz);
                                const int a_bar = fabs(fabs(dza) - (wH + h)) < 1e-6 * h, outward = (dza > 0) == (s > 0);
                                if (a_bar && outward) {
                                    const double J = 0.5 * D[2] * D[2] * (1.0 / eps_perp - 1.0 / weo)
                                                   - 0.5 * (E[0] * E[0] + E[1] * E[1]) * (eps_s - weo);
                                    out_forces[p_idx * 3 + 2] += c0 * J;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    allreduce_sum(out_forces, 3 * n_p);
}

void compute_stress_tensor_forces(
    int n, double eps_s, double eps_perp, double eps_int, int n_p,
    double L, double h, double *phi, const unsigned int *region,
    const unsigned int *st_owner,
    double *eps_x, double *eps_y, double *eps_z,
    double *pos, double *solv_radii, double *out_forces, int use_pbc
)
{
    memset(out_forces, 0, n_p * 3 * sizeof(double));

    if (use_pbc) {
        compute_stress_tensor_forces_pbc(n, eps_s, eps_perp, eps_int, n_p, L, h, phi, region, st_owner,
                                         eps_x, eps_y, eps_z, pos, solv_radii, out_forces);
    } else {
        compute_stress_tensor_forces_dbc(n, eps_s, n_p, L, h, phi, region, pos, solv_radii, out_forces);
    }
}
