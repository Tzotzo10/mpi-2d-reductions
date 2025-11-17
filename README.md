# 2D MPI Reductions and Statistics

## Description
This project demonstrates parallel computations using **MPI** with a **2D Cartesian topology**. It performs the following tasks across multiple processes:

- Scatter a sequence of integers to processes.
- Compute **sum, minimum, maximum, and average** using 2D reductions.
- Calculate **variance (dispersion)** of all elements.
- Compute **prefix sums** for each process and combine globally using `MPI_Scan`.
- Uses **row and column sub-communicators** for efficient 2D reductions.

All results are displayed by the top-left process (rank 0).

## Features
- Dynamic 2D Cartesian grid creation (user-defined rows × columns of processes).
- Efficient 2D reductions with `MPI_Reduce`.
- Local and global computations of statistical measures.
- Demonstrates MPI collective operations like `MPI_Scatter`, `MPI_Reduce`, `MPI_Scan`, and `MPI_Cart_sub`.

## Requirements
- C compiler (e.g., `gcc`) with **MPI library** installed (e.g., OpenMPI or MPICH).
- MPI runtime for execution.

## Compilation
```bash
mpicc -o mpi_2d_statistics mpi_2d_statistics.c

Execution
mpirun -np <num_processes> ./mpi_2d_statistics


<num_processes> should match rows * columns you enter at runtime.

Example: mpirun -np 4 ./mpi_2d_statistics for a 2×2 grid.

Input

Number of rows and columns (process grid dimensions).

Total number of integers (N) to distribute.

The integers themselves (manually input by rank 0 process).

Output

Total sum, minimum, maximum, average, variance.

Prefix sums of all elements.

Author

Georgia Papapanagiotou

Notes

This project demonstrates the use of 2D MPI collective operations and is suitable for educational purposes on parallel computations.