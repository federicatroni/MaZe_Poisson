#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>

#include "mpi_base.h"

mpi_data *global_mpi_data = NULL;

mpi_data *get_mpi_data() {
    return global_mpi_data;
}

int get_size() {
    return global_mpi_data->size;
}

int get_rank() {
    return global_mpi_data->rank;
}

int get_n_loc() {
    return global_mpi_data->n_loc;
}

int get_n_start() {
    return global_mpi_data->n_start;
}

void mpi_printf(const char *format, ...) {
    if (global_mpi_data->rank == 0) {
        va_list args;
        va_start(args, format);
        vprintf(format, args);
        va_end(args);
    }
}

void mpi_fprintf(FILE *fp, const char *format, ...) {
    if (global_mpi_data->rank == 0) {
        va_list args;
        va_start(args, format);
        vfprintf(fp, format, args);
        va_end(args);
    }
}

#ifdef __MPI

int init_mpi() {
    if (global_mpi_data != NULL) {
        return global_mpi_data->size;
    }
    int rank, size, next_rank, prev_rank;

    MPI_Init(NULL, NULL);

    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);

    next_rank = (rank + 1) % size;
    prev_rank = (rank - 1 + size) % size;

    global_mpi_data = (mpi_data *)malloc(sizeof(mpi_data));

    global_mpi_data->comm = comm;
    global_mpi_data->rank = rank;
    global_mpi_data->size = size;
    global_mpi_data->next_rank = next_rank;
    global_mpi_data->prev_rank = prev_rank;

    global_mpi_data->n_loc_list = (int *)malloc(size * sizeof(int));
    global_mpi_data->n_start_list = (int *)malloc(size * sizeof(int));

    return global_mpi_data->size;
}

void cleanup_mpi() {
    if (global_mpi_data != NULL) {
        if (global_mpi_data->n_loc_list != NULL) {
            free(global_mpi_data->n_loc_list);
        }
        if (global_mpi_data->n_start_list != NULL) {
            free(global_mpi_data->n_start_list);
        }
        free(global_mpi_data);
        global_mpi_data = NULL;
        MPI_Finalize();
    }
}

void mpi_grid_exchange_bot_top(double *grid, int size1, int size2) {
    // Skip loop communication if the processor is holding no data
    if (size1 == 0) {
        return;
    }
    long int n2 = grid_plane(size2);

    double *bot = grid;
    double *top = grid + (size1 - 1) * n2;
    double *bot_recv = bot - n2;
    double *top_recv = top + n2;

    if (global_mpi_data->size == 1) {
        memcpy(top_recv, bot, n2 * sizeof(double));
        memcpy(bot_recv, top, n2 * sizeof(double));
    } else {
        MPI_Sendrecv(
            top, n2, MPI_DOUBLE, global_mpi_data->next_rank, 0,
            bot_recv, n2, MPI_DOUBLE, global_mpi_data->prev_rank, 0,
            global_mpi_data->comm, MPI_STATUS_IGNORE
        );
        MPI_Sendrecv(
            bot, n2, MPI_DOUBLE, global_mpi_data->prev_rank, 0,
            top_recv, n2, MPI_DOUBLE, global_mpi_data->next_rank, 0,
            global_mpi_data->comm, MPI_STATUS_IGNORE
        );
    }
}

void mpi_grid_exchange_bot_top_uint(unsigned int *grid, int size1, int size2) {
    // Skip loop communication if the processor is holding no data
    if (size1 == 0) {
        return;
    }
    long int n2 = grid_plane(size2);

    unsigned int *bot = grid;
    unsigned int *top = grid + (size1 - 1) * n2;
    unsigned int *bot_recv = bot - n2;
    unsigned int *top_recv = top + n2;

    if (global_mpi_data->size == 1) {
        memcpy(top_recv, bot, n2 * sizeof(unsigned int));
        memcpy(bot_recv, top, n2 * sizeof(unsigned int));
    } else {
        MPI_Sendrecv(
            top, n2, MPI_UNSIGNED, global_mpi_data->next_rank, 0,
            bot_recv, n2, MPI_UNSIGNED, global_mpi_data->prev_rank, 0,
            global_mpi_data->comm, MPI_STATUS_IGNORE
        );
        MPI_Sendrecv(
            bot, n2, MPI_UNSIGNED, global_mpi_data->prev_rank, 0,
            top_recv, n2, MPI_UNSIGNED, global_mpi_data->next_rank, 0,
            global_mpi_data->comm, MPI_STATUS_IGNORE
        );
    }
}

void allreduce_sum(double *buffer, long int count) {
    if (global_mpi_data->size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, buffer, count, MPI_DOUBLE, MPI_SUM, global_mpi_data->comm);
    }
}

void allreduce_max(double *buffer, long int count) {
    if (global_mpi_data->size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, buffer, count, MPI_DOUBLE, MPI_MAX, global_mpi_data->comm);
    }
}

void bcast_double(double *buffer, long int size, int root) {
    if (global_mpi_data->size > 1) {
        MPI_Bcast(buffer, size, MPI_DOUBLE, root, global_mpi_data->comm);
    }
}

void barrier() {
    if (global_mpi_data->size > 1) {
        MPI_Barrier(global_mpi_data->comm);
    }
}

void mpi_grid_collect_buffer(double *data, double *recv, int n) {
    int n_loc = global_mpi_data->n_loc;
    int n_loc_start;
    int size = global_mpi_data->size;
    int rank = global_mpi_data->rank;

    long int n2 = grid_plane(n);
    long int n3_loc = n_loc * n2;

    if (rank == 0) {
        memcpy(recv, data, n3_loc * sizeof(double));
        for (int i=1; i<size; i++) {
            n_loc = global_mpi_data->n_loc_list[i];
            n_loc_start = global_mpi_data->n_start_list[i];
            MPI_Recv(recv + n_loc_start * n2, n_loc * n2, MPI_DOUBLE, i, 0, global_mpi_data->comm, MPI_STATUS_IGNORE);
        }
    } else {
        MPI_Send(data, n3_loc, MPI_DOUBLE, 0, 0, global_mpi_data->comm);
    }
}

#else

int init_mpi() {
    if (global_mpi_data == NULL) {
        global_mpi_data = (mpi_data *)malloc(sizeof(mpi_data));
    }
    global_mpi_data->rank = 0;
    global_mpi_data->size = 1;

    return 0;
}

void cleanup_mpi() {
    if (global_mpi_data != NULL) {
        free(global_mpi_data);
        global_mpi_data = NULL;
    }
}

void mpi_grid_exchange_bot_top(double *grid, int size1, int size2) {
    long int n2 = grid_plane(size2);

    double *bot = grid;
    double *top = grid + (size1 - 1) * n2;
    double *bot_recv = bot - n2;
    double *top_recv = top + n2;

    memcpy(top_recv, bot, n2 * sizeof(double));
    memcpy(bot_recv, top, n2 * sizeof(double));

}

void mpi_grid_exchange_bot_top_uint(unsigned int *grid, int size1, int size2) {
    long int n2 = grid_plane(size2);

    unsigned int *bot = grid;
    unsigned int *top = grid + (size1 - 1) * n2;
    unsigned int *bot_recv = bot - n2;
    unsigned int *top_recv = top + n2;

    memcpy(top_recv, bot, n2 * sizeof(unsigned int));
    memcpy(bot_recv, top, n2 * sizeof(unsigned int));
}

void bcast_double(double *buffer, long int size, int root) {
    // Do nothing
}

void allreduce_sum(double *buffer, long int size) {
    // Do nothing
}

void allreduce_max(double *buffer, long int size) {
    // Do nothing (serial build)
}

void barrier() {
    // Do nothing
}

void mpi_grid_collect_buffer(double *data, double *recv, int n) {
    if (data != recv) {
        memcpy(recv, data, (long)n * grid_plane(n) * sizeof(double));
    }
}

#endif

double * mpi_grid_allocate(int size1, int size2) {
    long int n2 = grid_plane(size2);

    double *data = (double *)malloc((size1 + 2) * n2 * sizeof(double));
    if (data == NULL) {
        fprintf(stderr, "Error: Unable to allocate memory for grid data\n");
        exit(EXIT_FAILURE);
    }

    return data + n2;
}

unsigned int * mpi_grid_allocate_uint(int size1, int size2) {
    long int n2 = grid_plane(size2);

    unsigned int *data = (unsigned int *)calloc((size1 + 2) * n2, sizeof(unsigned int));
    if (data == NULL) {
        fprintf(stderr, "Error: Unable to allocate memory for unsigned grid data\n");
        exit(EXIT_FAILURE);
    }

    return data + n2;
}

void mpi_grid_free(double *data, int n) {
    long int n2 = grid_plane(n);
    free(data - n2);
}

void mpi_grid_free_uint(unsigned int *data, int n) {
    long int n2 = grid_plane(n);
    free(data - n2);
}

/* [z-box patch 2026-12] Grid with a different number of nodes along z (nz != n, same spacing h). Layout stays
 * idx = (i * n + j) * nz + k. Only the fine grid of the MaZe multigrid path uses it: grid_zdim(s2) returns nz when s2 is
 * the fine y size and s2 otherwise (coarse cubic grids of the standard multigrid keep their old meaning). */
static int g_zdim_ny = 0, g_zdim_nz = 0;
static double g_zdim_h = 0.0, g_zdim_hz = 0.0;
/* [hz patch 2026-12-16] env MAZE_HZ_FAC = f (>= 1): node spacing along z hz = h / f (h stays the x,y spacing). Only for nz != n.
 * The PB operator is unchanged: an h x h x hz cell has the flux balance of a cubic cell with edge eps scaled by
 * (hz/h, hz/h, h/hz) (grid_hz_scale), which the eps maps apply. Charge assignment and q.E forces use hz along z. */
void grid_set_zdim(int n, int nz, double h) {
    if (nz <= 0 || nz == n) { g_zdim_ny = 0; g_zdim_nz = 0; g_zdim_h = 0.0; g_zdim_hz = 0.0; return; }
    g_zdim_ny = n; g_zdim_nz = nz; g_zdim_h = h;
    const char *f = getenv("MAZE_HZ_FAC");
    const double fac = (f != NULL && atof(f) > 0.0) ? atof(f) : 1.0;
    g_zdim_hz = h / fac;
}
double grid_hz(double h) { return (g_zdim_nz > 0 && fabs(h - g_zdim_h) <= 1e-9 * h) ? g_zdim_hz : h; }
double grid_hz_scale(void) { return (g_zdim_nz > 0) ? g_zdim_hz / g_zdim_h : 1.0; }   /* hz / h */
int grid_zdim_active(void) { return g_zdim_nz > 0; }
int grid_zdim(int s2) { return (g_zdim_nz > 0 && s2 == g_zdim_ny) ? g_zdim_nz : s2; }
double grid_Lz(double L) {
    if (g_zdim_nz > 0 && fabs(L - g_zdim_ny * g_zdim_h) <= 1e-9 * L) return g_zdim_nz * g_zdim_hz;
    return L;
}

/* [xy-box patch 2026-12] Grid with a different number of nodes along y (ny != n, same spacing h): box Lx x Ly x Lz with
 * Lx = n h, Ly = ny h. Layout idx = (i * ny + j) * nz + k; n (= nx) stays the key of the fine grid, as for grid_zdim:
 * grid_ydim(n) = ny, grid_Ly(Lx) = Ly; other sizes are returned unchanged. MPI slabs remain along x. */
static int g_ydim_nx = 0, g_ydim_ny = 0;
static double g_ydim_h = 0.0;
void grid_set_ydim(int n, int ny, double h) {
    if (ny <= 0 || ny == n) { g_ydim_nx = 0; g_ydim_ny = 0; g_ydim_h = 0.0; return; }
    g_ydim_nx = n; g_ydim_ny = ny; g_ydim_h = h;
}
int grid_ydim_active(void) { return g_ydim_ny > 0; }
int grid_ydim(int s2) { return (g_ydim_ny > 0 && s2 == g_ydim_nx) ? g_ydim_ny : s2; }
double grid_Ly(double L) {
    if (g_ydim_ny > 0 && fabs(L - g_ydim_nx * g_ydim_h) <= 1e-9 * L) return g_ydim_ny * g_ydim_h;
    return L;
}
long int grid_plane(int s2) { return (long int)grid_ydim(s2) * grid_zdim(s2); }
