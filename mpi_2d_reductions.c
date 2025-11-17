#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include "mpi.h"

int main(int argc, char **argv) {
    int rank, size;
    int rows, cols;
    int N, div, i;
    int *nums = NULL;
    int *nums_loc;
    int local_sum = 0, total_sum = 0;
    int local_min, local_max, total_min, total_max;
    float avg;
    double local_var_sum = 0.0, total_var_sum = 0.0;

    int dims[2], periods[2] = {0, 0}, reorder = 1;
    int coords[2];
    MPI_Comm comm2D, commRow, commCol;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Input from rank 0
    if (rank == 0) {
        printf("Enter number of rows: ");
        scanf("%d", &rows);
        printf("Enter number of columns: ");
        scanf("%d", &cols);
        while (rows * cols != size) {
            printf("Error: rows * cols must equal total processes (%d). Enter again:\n", size);
            scanf("%d %d", &rows, &cols);
        }

        printf("Enter number of numbers (N): ");
        scanf("%d", &N);

        nums = (int*)malloc(N * sizeof(int));
        printf("Enter %d numbers:\n", N);
        for (i = 0; i < N; i++)
            scanf("%d", &nums[i]);
    }

    // Create 2D Cartesian communicator
    dims[0] = rows;
    dims[1] = cols;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &comm2D);
    MPI_Cart_coords(comm2D, rank, 2, coords);

    // Scatter numbers to processes
    div = N / size;
    nums_loc = (int*)malloc(div * sizeof(int));
    MPI_Scatter(nums, div, MPI_INT, nums_loc, div, MPI_INT, 0, MPI_COMM_WORLD);

    // Create row and column sub-communicators
    int remain_dims_row[2] = {0, 1}; // keep columns
    int remain_dims_col[2] = {1, 0}; // keep rows
    MPI_Cart_sub(comm2D, remain_dims_row, &commRow);
    MPI_Cart_sub(comm2D, remain_dims_col, &commCol);

    // Compute local sum, min, max, variance contribution
    local_sum = 0;
    local_min = INT_MAX;
    local_max = INT_MIN;
    for (i = 0; i < div; i++) {
        local_sum += nums_loc[i];
        if (nums_loc[i] < local_min) local_min = nums_loc[i];
        if (nums_loc[i] > local_max) local_max = nums_loc[i];
    }

    // Column-wise reduction
    int col_sum = 0, col_min = INT_MAX, col_max = INT_MIN;
    MPI_Reduce(&local_sum, &col_sum, 1, MPI_INT, MPI_SUM, 0, commCol);
    MPI_Reduce(&local_min, &col_min, 1, MPI_INT, MPI_MIN, 0, commCol);
    MPI_Reduce(&local_max, &col_max, 1, MPI_INT, MPI_MAX, 0, commCol);

    // Row-wise reduction on the first row
    if (coords[0] == 0) {
        MPI_Reduce(&col_sum, &total_sum, 1, MPI_INT, MPI_SUM, 0, commRow);
        MPI_Reduce(&col_min, &total_min, 1, MPI_INT, MPI_MIN, 0, commRow);
        MPI_Reduce(&col_max, &total_max, 1, MPI_INT, MPI_MAX, 0, commRow);
    }

    // Compute global average
    if (rank == 0) {
        avg = (float)total_sum / N;
        printf("\nStatistics of all elements:\n");
        printf("Total sum = %d\n", total_sum);
        printf("Minimum value = %d\n", total_min);
        printf("Maximum value = %d\n", total_max);
        printf("Average value = %.2f\n", avg);
    }

    // Compute local variance contribution
    for (i = 0; i < div; i++) {
        local_var_sum += ((double)nums_loc[i] - avg) * ((double)nums_loc[i] - avg);
    }

    // Reduce variance contributions across all processes
    MPI_Reduce(&local_var_sum, &total_var_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double variance = total_var_sum / N;
        printf("Variance = %.2f\n", variance);
    }

    // Compute 1D prefix sums for each process
    int *prefix = (int*)malloc(div * sizeof(int));
    prefix[0] = nums_loc[0];
    for (i = 1; i < div; i++)
        prefix[i] = prefix[i - 1] + nums_loc[i];

    // Compute global prefix sums using MPI_Scan
    int *global_prefix = (int*)malloc(div * sizeof(int));
    MPI_Scan(prefix, global_prefix, div, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Prefix sums of elements:\n");
        for (i = 0; i < div; i++)
            printf("%d ", global_prefix[i]);
        printf("\n");
    }

    free(nums_loc);
    free(prefix);
    free(global_prefix);
    if (rank == 0) free(nums);

    MPI_Finalize();
    return 0;
}