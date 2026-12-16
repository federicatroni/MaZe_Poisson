#ifndef __MYMPI_H
#define __MYMPI_H

#include <stdio.h>

#ifdef __MPI
#include <mpi.h>
#else
typedef int MPI_Comm;
#endif

typedef struct mpi_data {
    MPI_Comm comm;
    int rank;
    int size;

    int n_start;
    int n_loc;

    int *n_loc_list;
    int *n_start_list;

    int next_rank;
    int prev_rank;
} mpi_data;

int init_mpi();
void cleanup_mpi();

mpi_data *get_mpi_data();
int get_size();
int get_rank();
int get_n_loc();
int get_n_start();

void mpi_printf(const char *format, ...);
void mpi_fprintf(FILE *fp, const char *format, ...);

void bcast_double(double *buffer, long int size, int root);
void allreduce_sum(double *buffer, long int size);
void allreduce_max(double *buffer, long int size);
void barrier();

double * mpi_grid_allocate(int size1, int size2);
void mpi_grid_free(double *data, int n);
void mpi_grid_exchange_bot_top(double *grid, int size1, int size2);
unsigned int * mpi_grid_allocate_uint(int size1, int size2);
void mpi_grid_free_uint(unsigned int *data, int n);
void mpi_grid_exchange_bot_top_uint(unsigned int *grid, int size1, int size2);
void mpi_grid_collect_buffer(double *data, double *recv, int n);

/* [z-box patch] nz != n along z (see mpi_base.c) */
void grid_set_zdim(int n, int nz, double h);
double grid_hz(double h);        /* [hz patch] z node spacing (= h unless MAZE_HZ_FAC) */
double grid_hz_scale(void);      /* [hz patch] hz / h */
int grid_zdim_active(void);
int grid_zdim(int s2);
long int grid_plane(int s2);
double grid_Lz(double L);
/* [xy-box patch] ny != n along y (see mpi_base.c) */
void grid_set_ydim(int n, int ny, double h);
int grid_ydim_active(void);
int grid_ydim(int s2);
double grid_Ly(double L);

#endif
