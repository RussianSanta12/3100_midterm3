// Write an MPI program in C that does the following:
// 1. Reads a matrix A (size N×N), and a vector x (size N) on process 0.
// 2. Broadcasts the size N to all processes (using MPI_Bcast).
// 3. Scatters rows of the matrix A among all processes and broadcasts vector x to all.
// 4. Each process computes its local part of the product y = Ax.
// 5. Gather the complete result vector y to process 0 and print it.
// 6. Sort the gathered result vector in parallel using Odd-Even Transposition Sort so that all elements are sorted on process 0.

// Note: Yes, you can use the mpi_mat_vect_mult.c and mpi_odd_even.c (or any other source codes we’ve covered in class under lecture notes/sources on HuskyCT). And, yes, the reading of matrix/vector data as done in the former code is sufficient as well.

// 7. Evaluate and print the speedup and efficiency of your parallel implementation (timing for serial and parallel). For parallel part few runs are sufficient. Write a short paragraph of your observation as a comment in the main source code file.


// Specific Requirements
// • Use MPI_Scatterv to distribute rows of A.
// • Use MPI_Bcast to broadcast vector x.
// • Use MPI_Gatherv to collect final vector y.
// • Implement odd-even transposition sort after gathering, using safe MPI communication (MPI_Sendrecv).
// • Time both serial and parallel sections using MPI_Wtime. On rank 0, time a purely serial version for speedup calculations.
// • Use MPI_Sendrecv during odd-even sorting stage.
// • Print (on rank 0):
//  - The original matrix A and vector x
//  - The result vector y
//  - The sorted result
//  - Parallel time, serial time, speedup, and efficiency

//for all suggested code use code from text.c in this folder
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

//parallel odd even sort
void oddeven_sort(int rank, int size, int *local_val, int active_procs, MPI_Comm comm) {
    for (int phase =0, phase < active_procs; phase++) {
        int partner = MPI_PROC_NULL;
        if (phase % 2== 0) {
            if (rank % 2 == 0 && rank +1 <active_procs) partner = rank +1;
            if (rank % 2 == 1) partner = rank -1;
        } else { //odd phase below even above 
            if (rank % 2 == 1 && rank +1 < active_procs) partner = rank +1;
            if (rank % 2 == 0) partner = rank -1;
        }
        if (rank < active_procs && partner >= 0 && partner < active_procs) {
            int received = *local_val;
            //use MPI_Sendrecv to exchange values safely
            MPI_Sendrecv(local_val, 1, MPI_INT, partner, 0, &received, 1, MPI_INT, partner, 0, comm, MPI_STATUS_IGNORE);
            //lower rank keeps smaller value higher rank keeps larger value
            if (rank < partner) {
                if (*local_val > received) *local_val = received;
            } else {
                if (*local_val < received) *local_val = received;
            }
        }
        //ensure all ranks sync before next phase
        MPI_Barrier(comm);
    }
}
//main function
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    //initialize matrix A and vector x only on rank 0
    if (rank == 0) {
        printf("Enter matrix size (N): ");
        fflush(stdout);
        if (scanf("%d", &N) != 1) N = 1;
        if (N < 1) N = 1;

        int A[N][N];
        int x[N];
        int y[N];
        int y_sorted[N];
        int c;
        while ((c = getchar()) != '\n' && c != EOF) {}

        printf("Enter comma-separated numbers to fill A (row-major) then x.\n");
        fflush(stdout);

        char line[4096];
        if (!fgets(line, sizeof(line), stdin)) line[0] = '\0';
        int vals[4096];
        int val_count = 0;
        char *tok = strtok(line, ", \t\n");
        while (tok != NULL && val_count < (int)(sizeof(vals)/sizeof(vals[0]))) {
            vals[val_count++] = (int)strtol(tok, NULL, 10);
            tok = strtok(NULL, ", \t\n");
        }

        //fill A row-major with provided values, rest zeros
        int idx = 0;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                if (idx < val_count) A[i][j] = vals[idx++];
                else A[i][j] = 0;
            }
        }
        //next N values for x, rest zeros
        for (int i = 0; i < N; i++) {
            if (idx < val_count) x[i] = vals[idx++];
            else x[i] = 0;
        }
    }
    
    //broadcasts the size N to all processes
    int n_size = N;
    MPI_Bcast(&n_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    //distribute rows of matrix A among processes using MPI_Scatterv
    int base_rows = n_size / size;
    int extra_rows = n_size % size;
    int *sendcounts = (int *)malloc(size * sizeof(int));
    int *disp = (int *)malloc(size *sizeof(int));
    int offset = 0;
    for (int p = 0; p < size; p++){
        int rows = base_rows +(p <extra_rows ? 1 : 0);
        sendcounts[p] = rows * N;
        disp[p] = offset * N;
        offset += rows;
    }
    int local_rows_count = base_rows + (rank < extra_rows ? 1 : 0);
    int *local_rows = (int *)malloc(local_rows_count * N * sizeof(int));
    int *local_y = (int *)malloc(local_rows_count * sizeof(int));
    //Use MPI_Scatterv to distribute rows of A.
    MPI_Scatterv(rank == 0 ? (int *)A : NULL, sendcounts, disp, MPI_INT, local_rows, sendcounts[rank], MPI_INT, 0, MPI_COMM_WORLD);
    //Use MPI_Bcast to broadcast vector x.
    MPI_Bcast(x, n_size, MPI_INT, 0, MPI_COMM_WORLD);

    //each process computes its local part of y = Ax
    for (int i = 0; i < local_rows_count; i++) {
        int sum = 0;
        for (int j = 0; j < n_size; j++) {
            sum += local_rows[i *n_size +j] * x[j];
        }
        local_y[i] = sum;
    }
    //gather the complete result vector y to process 0 using MPI_Gatherv
    MPI_Gatherv(local_y, local_rows_count, MPI_INT, y, sendcounts, disp, MPI_INT, 0, MPI_COMM_WORLD);
    
    
    //sort the vector in parallel odd even sort
    int active_procs = (size < n_size) ? size : n_size;
    int my_elem = 0;
    if (rank < active_procs) {
        int *elem_counts = (int *)malloc(size * sizeof(int));
        int *elem_disp = (int *)malloc(size * sizeof(int));
        for (int p = 0; p < size; p++) {
            elem_counts[p] = (p < active_procs) ? 1 : 0;
            elem_disp[p] = p;
        }
        MPI_Scatterv(rank == 0 ? y : NULL, elem_counts, elem_disp, MPI_INT, &my_elem, 1, MPI_INT, 0, MPI_COMM_WORLD);
        free(elem_counts);
        free(elem_disp);
    }else {
        //idle receives nothing
        int dummy;
        MPI_Scatterv(NULL, NULL, NULL, MPI_INT, &dummy, 0, MPI_INT, 0, MPI_COMM_WORLD);
    }
    oddeven_sort(rank, size, &my_elem, active_procs, MPI_COMM_WORLD);

    //gather sorted values back to rank 0
    if (rank < active_procs) {
        int *elem_counts = (int *)malloc(size * sizeof(int));
        int *elem_disp = (int *)malloc(size * sizeof(int));
        for (int p = 0; p < size; p++) {
            elem_counts[p] = (p < active_procs) ? 1 : 0;
            elem_disp[p] = p;
        }
        MPI_Gatherv(&my_elem, 1, MPI_INT, y_sorted, elem_counts, elem_disp, MPI_INT, 0, MPI_COMM_WORLD);
        free(elem_counts);
        free(elem_disp);
    } else {
        int dummy = 0;
        MPI_Gatherv(&dummy, 0, MPI_INT, NULL, NULL, NULL, MPI_INT, 0, MPI_COMM_WORLD);
    }
    double start_time = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();
    double parallel_time = end_time - start_time;

    //serial code
    double serial_time = 0.0;
    if (rank == 0) {
        int y_serial[N];
        double serial_start = MPI_Wtime();
        for (int i = 0; i < N; i++) {
            int sum = 0;
            for (int j = 0; j < N; j++) {
                sum += A[i][j] * x[j];
            }
            y_serial[i] = sum;
        }
        //sort using simple bubble sort
        for (int i = 0; i < N - 1; i++) {
            for (int j = 0; j < N - i - 1; j++) {
                if (y_serial[j] > y_serial[j + 1]) {
                    int temp = y_serial[j];
                    y_serial[j] = y_serial[j + 1];
                    y_serial[j + 1] = temp;
                }
            }
        }
        double serial_end = MPI_Wtime();
        serial_time = serial_end - serial_start;
    }
    //print
    if (rank == 0) {
        printf("starter matrix A:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%d ", A[i][j]);
            }
            printf("\n");
        }
        printf("vector x:\n");
        for (int i = 0; i < N; i++) {
            printf("%d ", x[i]);
        }
        printf("\n");
        printf("result vector y:\n");
        for (int i = 0; i < N; i++) {
            printf("%d ", y[i]);
        }
        printf("\n");
        printf("sorted vector y:\n");
        for (int i = 0; i < N; i++) {
            printf("%d ", y_sorted[i]);
        }
        printf("\n");
        printf("parallel time: %f\n", parallel_time);
        printf("serial time: %f\n", serial_time);
    }
    //free memory
    free(A);
    free(x);
    free(y);
    free(y_sorted);
    MPI_Finalize();
    return 0;
}