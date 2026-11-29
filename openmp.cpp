#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <random>
#include <omp.h>

constexpr int MAX_THREADS = 16;
constexpr int NUM_RUNS = 3;
constexpr int SCALABILITY_N = 2048;

int matrix_sizes[] = { 256, 512, 1024, 2048, 4096 };
int thread_counts[] = { 1, 2, 4, 8, 16 };

// sequential

void generate_system(double* A_orig, double* x_true, int n) {

	int m = n + 1;
	std::mt19937 gen(100);
	std::uniform_real_distribution<double> dist(-10.0, 10.0);

	for (int i = 0; i < n; i++) {
		x_true[i] = 1.0 + (i % 10);
	}

	for (int i = 0; i < n; i++) {
		double b = 0.0;
		for (int j = 0; j < n; j++) {
			A_orig[i * m + j] = dist(gen);
			b += A_orig[i * m + j] * x_true[j];
		}
		A_orig[i * m + n] = b;
	}
}

double residual(double* A_orig, double* x, int n) {

	int m = n + 1;
	double max_r = 0.0;

	for (int i = 0; i < n; i++) {
		double sum = 0.0;
		for (int j = 0; j < n; j++) {
			sum += A_orig[i * m + j] * x[j];
		}
		double r = fabs(sum - A_orig[i * m + n]);
		if (r > max_r) max_r = r;
	}
	return max_r;
}

double max_difference(double* x1, double* x2, int n) {

	double max_d = 0.0;

	for (int i = 0; i < n; i++) {
		double d = fabs(x1[i] - x2[i]);
		if (d > max_d) max_d = d;
	}
	return max_d;
}

void swap_rows(double* A, int m, int n, int k, int p) {

	double* row_k = &A[(size_t)k * m];
	double* row_p = &A[(size_t)p * m];

	for (int j = k; j <= n; j++) {
		double temp = row_k[j];
		row_k[j] = row_p[j];
		row_p[j] = temp;
	}
}

void eliminate_row(double* A, int m, int n, int k, int i) {

	double* row_i = &A[(size_t)i * m];
	const double* row_k = &A[(size_t)k * m];
	double factor = row_i[k] / row_k[k];

	for (int j = k; j <= n; j++) {
		row_i[j] -= factor * row_k[j];
	}
}

double gaussian_serial(double* A, double* x, int n) {

	int m = n + 1;
	double time = omp_get_wtime();

	for (int k = 0; k < n; k++) {

		int pivot_row = k;
		double max_val = fabs(A[k * m + k]);

		for (int i = k + 1; i < n; i++) {
			if (fabs(A[i * m + k]) > max_val) {
				max_val = fabs(A[i * m + k]);
				pivot_row = i;
			}
		}

		if (pivot_row != k) {
			swap_rows(A, m, n, k, pivot_row);
		}

		for (int i = k + 1; i < n; i++) {
			eliminate_row(A, m, n, k, i);
		}
	}

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}

	time = omp_get_wtime() - time;
	return time;
}

////// openmp

double gaussian_openmp_spmd(double* A, double* x, int n, int threads) {

	int m = n + 1;
	double pivot_val[MAX_THREADS][64] = {};
	int pivot_idx[MAX_THREADS][64] = {};

	double time = omp_get_wtime();

	#pragma omp parallel num_threads(threads) shared(A, x, n, m, pivot_val, pivot_idx)
	{
		int tid = omp_get_thread_num();
		int total = omp_get_num_threads();

		for (int k = 0; k < n; k++) {

			double local_max = -1.0;
			int local_row = k;

			for (int i = k + tid; i < n; i += total) {
				if (fabs(A[i * m + k]) > local_max) {
					local_max = fabs(A[i * m + k]);
					local_row = i;
				}
			}
			pivot_val[tid][0] = local_max;
			pivot_idx[tid][0] = local_row;

			#pragma omp barrier

			#pragma omp single
			{
				int pivot_row = pivot_idx[0][0];
				double max_val = pivot_val[0][0];

				for (int t = 1; t < total; t++) {
					if (pivot_val[t][0] > max_val ||
						(pivot_val[t][0] == max_val && pivot_idx[t][0] < pivot_row)) {
						max_val = pivot_val[t][0];
						pivot_row = pivot_idx[t][0];
					}
				}

				if (pivot_row != k) {
					swap_rows(A, m, n, k, pivot_row);
				}
			}

			for (int i = k + 1 + tid; i < n; i += total) {
				eliminate_row(A, m, n, k, i);
			}

			#pragma omp barrier
		}

		for (int k = n - 1; k >= 0; k--) {

			#pragma omp single
			{
				x[k] = A[k * m + n] / A[k * m + k];
			}

			for (int i = tid; i < k; i += total) {
				A[i * m + n] -= A[i * m + k] * x[k];
			}

			#pragma omp barrier
		}
	}

	time = omp_get_wtime() - time;
	return time;
}

double gaussian_openmp_sectioned(double* A, double* x, int n, int threads) {

	int m = n + 1;
	int pivot_row = 0;
	double max_val = 0.0;

	double time = omp_get_wtime();

	#pragma omp parallel num_threads(threads) shared(A, x, n, m, pivot_row, max_val)
	{
		for (int k = 0; k < n; k++) {

			#pragma omp single
			{
				max_val = -1.0;
				pivot_row = k;
			}

			double local_max = -1.0;
			int local_row = k;

			#pragma omp for schedule(static) nowait
			for (int i = k; i < n; i++) {
				if (fabs(A[i * m + k]) > local_max) {
					local_max = fabs(A[i * m + k]);
					local_row = i;
				}
			}

			#pragma omp critical
			{
				if (local_max > max_val || (local_max == max_val && local_row < pivot_row)) {
					max_val = local_max;
					pivot_row = local_row;
				}
			}

			#pragma omp barrier

			#pragma omp single
			{
				if (pivot_row != k) {
					swap_rows(A, m, n, k, pivot_row);
				}
			}

			#pragma omp for schedule(static)
			for (int i = k + 1; i < n; i++) {
				eliminate_row(A, m, n, k, i);
			}
		}

		for (int k = n - 1; k >= 0; k--) {

			#pragma omp single
			{
				x[k] = A[k * m + n] / A[k * m + k];
			}

			#pragma omp for schedule(static)
			for (int i = 0; i < k; i++) {
				A[i * m + n] -= A[i * m + k] * x[k];
			}
		}
	}

	time = omp_get_wtime() - time;
	return time;
}

double gaussian_openmp_interleaved(double* A, double* x, int n, int threads) {

	int m = n + 1;
	int pivot_row = 0;
	double max_val = 0.0;

	double time = omp_get_wtime();

	#pragma omp parallel num_threads(threads) shared(A, x, n, m, pivot_row, max_val)
	{
		for (int k = 0; k < n; k++) {

			#pragma omp single
			{
				max_val = -1.0;
				pivot_row = k;
			}

			double local_max = -1.0;
			int local_row = k;

			#pragma omp for schedule(static, 1) nowait
			for (int i = k; i < n; i++) {
				if (fabs(A[i * m + k]) > local_max) {
					local_max = fabs(A[i * m + k]);
					local_row = i;
				}
			}

			#pragma omp critical
			{
				if (local_max > max_val || (local_max == max_val && local_row < pivot_row)) {
					max_val = local_max;
					pivot_row = local_row;
				}
			}

			#pragma omp barrier

			#pragma omp single
			{
				if (pivot_row != k) {
					swap_rows(A, m, n, k, pivot_row);
				}
			}

			#pragma omp for schedule(static, 1)
			for (int i = k + 1; i < n; i++) {
				eliminate_row(A, m, n, k, i);
			}
		}

		for (int k = n - 1; k >= 0; k--) {

			#pragma omp single
			{
				x[k] = A[k * m + n] / A[k * m + k];
			}

			#pragma omp for schedule(static, 1)
			for (int i = 0; i < k; i++) {
				A[i * m + n] -= A[i * m + k] * x[k];
			}
		}
	}

	time = omp_get_wtime() - time;
	return time;
}

////// main

typedef double (*openmp_func)(double*, double*, int, int);

const char* version_names[] = { "SPMD (tid stride)", "omp for static", "omp for static,1" };
openmp_func versions[] = { gaussian_openmp_spmd, gaussian_openmp_sectioned, gaussian_openmp_interleaved };

double run_serial(double* A_orig, double* A, double* x, int n) {

	size_t bytes = (size_t)n * (n + 1) * sizeof(double);
	double total = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		memcpy(A, A_orig, bytes);
		total += gaussian_serial(A, x, n);
	}
	return total / NUM_RUNS;
}

double run_openmp(int v, double* A_orig, double* A, double* x, int n, int threads) {

	size_t bytes = (size_t)n * (n + 1) * sizeof(double);
	double total = 0.0;

	for (int r = 0; r < NUM_RUNS; r++) {
		memcpy(A, A_orig, bytes);
		total += versions[v](A, x, n, threads);
	}
	return total / NUM_RUNS;
}

int main() {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);
	int num_thread_counts = sizeof(thread_counts) / sizeof(thread_counts[0]);
	int num_versions = sizeof(versions) / sizeof(versions[0]);

	FILE* csv = nullptr;
	fopen_s(&csv, "results_openmp.csv", "w");
	if (csv) fprintf(csv, "test,n,version,threads,time,speedup,efficiency,max_diff_vs_serial,residual\n");

	printf("=====================================================================================\n");
	printf("  Gaussian Elimination with Partial Pivoting : Sequential vs OpenMP\n");
	printf("  Max threads = %d, logical processors = %d, average of %d runs\n",
		MAX_THREADS, omp_get_num_procs(), NUM_RUNS);
	printf("=====================================================================================\n");

	printf("\n[Test 1] Different matrix sizes, %d threads\n", MAX_THREADS);

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];
		size_t elems = (size_t)n * (n + 1);

		double* A_orig = new double[elems];
		double* A = new double[elems];
		double* x_true = new double[n];
		double* x_serial = new double[n];
		double* x_par = new double[n];

		generate_system(A_orig, x_true, n);

		double ts = run_serial(A_orig, A, x_serial, n);

		printf("\n-------------------------------------------------------------------------------------\n");
		printf(" n = %d\n", n);
		printf("-------------------------------------------------------------------------------------\n");
		printf(" %-20s %8s %12s %10s %11s %14s %12s\n",
			"Version", "Threads", "Time (s)", "Speedup", "Efficiency", "Diff vs serial", "Residual");
		printf(" %-20s %8d %12.6f %10s %11s %14s %12.3e\n",
			"Sequential", 1, ts, "1.000", "-", "-", residual(A_orig, x_serial, n));
		printf("   (error vs exact solution = %.3e)\n", max_difference(x_serial, x_true, n));

		if (csv) fprintf(csv, "size,%d,Sequential,1,%f,1,1,0,%e\n", n, ts, residual(A_orig, x_serial, n));

		for (int v = 0; v < num_versions; v++) {

			double tp = run_openmp(v, A_orig, A, x_par, n, MAX_THREADS);
			double S = ts / tp;
			double E = S / MAX_THREADS;
			double diff = max_difference(x_serial, x_par, n);
			double res = residual(A_orig, x_par, n);

			printf(" %-20s %8d %12.6f %10.3f %10.1f%% %14.3e %12.3e\n",
				version_names[v], MAX_THREADS, tp, S, E * 100, diff, res);

			if (csv) fprintf(csv, "size,%d,%s,%d,%f,%f,%f,%e,%e\n",
				n, version_names[v], MAX_THREADS, tp, S, E, diff, res);
		}

		delete[] A_orig;
		delete[] A;
		delete[] x_true;
		delete[] x_serial;
		delete[] x_par;
	}

	int n = SCALABILITY_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_par = new double[n];

	generate_system(A_orig, x_true, n);
	double ts = run_serial(A_orig, A, x_serial, n);

	printf("\n\n[Test 2] Scalability: n = %d, different number of threads (sequential time = %.6f s)\n", n, ts);
	printf("-------------------------------------------------------------------------------------\n");
	printf(" %-20s %8s %12s %10s %11s %14s\n",
		"Version", "Threads", "Time (s)", "Speedup", "Efficiency", "Diff vs serial");

	for (int v = 0; v < num_versions; v++) {
		for (int t = 0; t < num_thread_counts; t++) {

			int P = thread_counts[t];
			double tp = run_openmp(v, A_orig, A, x_par, n, P);
			double S = ts / tp;
			double E = S / P;
			double diff = max_difference(x_serial, x_par, n);

			printf(" %-20s %8d %12.6f %10.3f %10.1f%% %14.3e\n",
				version_names[v], P, tp, S, E * 100, diff);

			if (csv) fprintf(csv, "threads,%d,%s,%d,%f,%f,%f,%e,%e\n",
				n, version_names[v], P, tp, S, E, diff, residual(A_orig, x_par, n));
		}
		printf("\n");
	}

	if (csv) {
		fclose(csv);
		printf("Results saved to results_openmp.csv\n");
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_par;

	return 0;
}
