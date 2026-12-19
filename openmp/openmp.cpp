#include <iostream>
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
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

void forward_elimination(double* A, int n) {

	int m = n + 1;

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
}

void back_substitution(double* A, double* x, int n) {

	int m = n + 1;

	for (int k = n - 1; k >= 0; k--) {
		x[k] = A[k * m + n] / A[k * m + k];
		for (int i = 0; i < k; i++) {
			A[i * m + n] -= A[i * m + k] * x[k];
		}
	}
}

double gaussian_serial(double* A, double* x, int n) {

	double time = omp_get_wtime();

	forward_elimination(A, n);
	back_substitution(A, x, n);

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

constexpr int LINE_WIDTH = 128;
constexpr int DEMO_N = 4;
constexpr double TOLERANCE = 1e-6;

typedef double (*openmp_func)(double*, double*, int, int);

const char* version_names[] = { "SPMD (tid stride)", "omp for static", "omp for static,1" };
openmp_func versions[] = { gaussian_openmp_spmd, gaussian_openmp_sectioned, gaussian_openmp_interleaved };
int num_versions = sizeof(versions) / sizeof(versions[0]);

FILE* csv = nullptr;

struct Summary {
	int total_checks;
	int passed_checks;
	double best_size_speedup;
	const char* best_size_version;
	int best_size_n;
	double best_scal_speedup;
	const char* best_scal_version;
	int best_scal_threads;
};

void print_line(char c) {

	for (int i = 0; i < LINE_WIDTH; i++) putchar(c);
	putchar('\n');
}

void print_center(const char* text) {

	int pad = (LINE_WIDTH - (int)strlen(text)) / 2;
	if (pad < 0) pad = 0;
	printf("%*s%s\n", pad, "", text);
}

void print_title(const char* text) {

	printf("\n");
	print_line('=');
	print_center(text);
	print_line('=');
}

void print_subtitle(const char* text) {

	printf("\n %s\n", text);
	print_line('-');
}

void print_progress(const char* text) {

	printf(" Running %-40s\r", text);
	fflush(stdout);
}

const char* pass_fail(double error) {
	return error < TOLERANCE ? "PASS" : "FAIL";
}

void record_check(Summary& sum, double error) {

	sum.total_checks++;
	if (error < TOLERANCE) sum.passed_checks++;
}

void print_equations(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   ");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			if (j == 0) printf("%8.3f x%d", v, j + 1);
			else printf("  %c %7.3f x%d", v < 0 ? '-' : '+', fabs(v), j + 1);
		}
		printf("  = %9.3f\n", A[i * m + n]);
	}
}

void print_matrix(double* A, int n) {

	int m = n + 1;

	for (int i = 0; i < n; i++) {
		printf("   [");
		for (int j = 0; j < n; j++) {
			double v = A[i * m + j];
			printf(" %9.3f", fabs(v) < 1e-12 ? 0.0 : v);
		}
		printf("   | %10.3f ]\n", A[i * m + n]);
	}
}

void print_solution(const char* name, double* x, double* x_true, int n, bool show_check) {

	printf("   %-24s x = [", name);
	for (int i = 0; i < n; i++) printf(" %10.6f", x[i]);
	printf(" ]");
	if (show_check) printf("   %s", pass_fail(max_difference(x, x_true, n)));
	printf("\n");
}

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

void run_demo(Summary& sum) {

	int n = DEMO_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_par = new double[n];

	generate_system(A_orig, x_true, n);

	print_title("PART 1 : SMALL EXAMPLE (4 x 4 SYSTEM OF LINEAR EQUATIONS)");

	printf("\n Solve the following system of linear equations:\n\n");
	print_equations(A_orig, n);

	print_subtitle("Augmented matrix [ A | b ]");
	print_matrix(A_orig, n);

	memcpy(A, A_orig, elems * sizeof(double));
	forward_elimination(A, n);

	print_subtitle("After forward elimination with partial pivoting (upper triangular matrix)");
	print_matrix(A, n);

	back_substitution(A, x_serial, n);

	print_subtitle("Solution after back substitution");
	print_solution("Exact solution", x_true, x_true, n, false);
	print_solution("Sequential", x_serial, x_true, n, true);
	record_check(sum, max_difference(x_serial, x_true, n));

	for (int v = 0; v < num_versions; v++) {
		memcpy(A, A_orig, elems * sizeof(double));
		versions[v](A, x_par, n, MAX_THREADS);

		char name[64];
		sprintf_s(name, "OpenMP %s", version_names[v]);
		print_solution(name, x_par, x_true, n, true);
		record_check(sum, max_difference(x_par, x_true, n));
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_par;
}

void run_size_test(Summary& sum) {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	char title[128];
	sprintf_s(title, "PART 2 : PERFORMANCE TEST - DIFFERENT MATRIX SIZES (%d THREADS)", MAX_THREADS);
	print_title(title);

	for (int s = 0; s < num_sizes; s++) {

		int n = matrix_sizes[s];
		size_t elems = (size_t)n * (n + 1);

		double* A_orig = new double[elems];
		double* A = new double[elems];
		double* x_true = new double[n];
		double* x_serial = new double[n];
		double* x_par = new double[n];

		generate_system(A_orig, x_true, n);

		char subtitle[64];
		sprintf_s(subtitle, "Matrix size : %d x %d", n, n);
		print_subtitle(subtitle);
		printf(" %-24s %8s %12s %10s %11s %12s %12s %7s\n",
			"Version", "Threads", "Time (s)", "Speedup", "Efficiency", "Max error", "Residual", "Check");
		print_line('-');

		print_progress("Sequential ...");
		double ts = run_serial(A_orig, A, x_serial, n);
		double err = max_difference(x_serial, x_true, n);
		double res = residual(A_orig, x_serial, n);

		printf(" %-24s %8d %12.6f %10s %11s %12.3e %12.3e %7s\n",
			"Sequential", 1, ts, "1.000", "-", err, res, pass_fail(err));
		record_check(sum, err);

		if (csv) fprintf(csv, "size,%d,Sequential,1,%f,1,1,%e,%e\n", n, ts, err, res);

		for (int v = 0; v < num_versions; v++) {

			char progress[64];
			sprintf_s(progress, "%s ...", version_names[v]);
			print_progress(progress);

			double tp = run_openmp(v, A_orig, A, x_par, n, MAX_THREADS);
			double S = ts / tp;
			double E = S / MAX_THREADS;
			double diff = max_difference(x_serial, x_par, n);
			res = residual(A_orig, x_par, n);

			printf(" %-24s %8d %12.6f %10.3f %10.1f%% %12.3e %12.3e %7s\n",
				version_names[v], MAX_THREADS, tp, S, E * 100, diff, res, pass_fail(diff));
			record_check(sum, diff);

			if (S > sum.best_size_speedup) {
				sum.best_size_speedup = S;
				sum.best_size_version = version_names[v];
				sum.best_size_n = n;
			}

			if (csv) fprintf(csv, "size,%d,%s,%d,%f,%f,%f,%e,%e\n",
				n, version_names[v], MAX_THREADS, tp, S, E, diff, res);
		}

		delete[] A_orig;
		delete[] A;
		delete[] x_true;
		delete[] x_serial;
		delete[] x_par;
	}

	printf("\n Max error : Sequential is compared with the exact solution, OpenMP versions are compared with Sequential.\n");
}

void run_scalability_test(Summary& sum) {

	int num_thread_counts = sizeof(thread_counts) / sizeof(thread_counts[0]);
	int n = SCALABILITY_N;
	size_t elems = (size_t)n * (n + 1);

	double* A_orig = new double[elems];
	double* A = new double[elems];
	double* x_true = new double[n];
	double* x_serial = new double[n];
	double* x_par = new double[n];

	generate_system(A_orig, x_true, n);

	char title[128];
	sprintf_s(title, "PART 3 : SCALABILITY TEST - DIFFERENT NUMBER OF THREADS (n = %d)", n);
	print_title(title);

	print_progress("Sequential ...");
	double ts = run_serial(A_orig, A, x_serial, n);
	printf(" Sequential time (baseline) : %.6f s%40s\n", ts, "");

	for (int v = 0; v < num_versions; v++) {

		char subtitle[64];
		sprintf_s(subtitle, "Version : %s", version_names[v]);
		print_subtitle(subtitle);
		printf(" %-24s %8s %12s %10s %11s %12s %7s\n",
			"Version", "Threads", "Time (s)", "Speedup", "Efficiency", "Max error", "Check");
		print_line('-');

		for (int t = 0; t < num_thread_counts; t++) {

			int P = thread_counts[t];
			char progress[64];
			sprintf_s(progress, "%s with %d threads ...", version_names[v], P);
			print_progress(progress);

			double tp = run_openmp(v, A_orig, A, x_par, n, P);
			double S = ts / tp;
			double E = S / P;
			double diff = max_difference(x_serial, x_par, n);

			printf(" %-24s %8d %12.6f %10.3f %10.1f%% %12.3e %7s\n",
				version_names[v], P, tp, S, E * 100, diff, pass_fail(diff));
			record_check(sum, diff);

			if (S > sum.best_scal_speedup) {
				sum.best_scal_speedup = S;
				sum.best_scal_version = version_names[v];
				sum.best_scal_threads = P;
			}

			if (csv) fprintf(csv, "threads,%d,%s,%d,%f,%f,%f,%e,%e\n",
				n, version_names[v], P, tp, S, E, diff, residual(A_orig, x_par, n));
		}
	}

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x_serial;
	delete[] x_par;
}

void print_summary(Summary& sum, double total_time) {

	print_title("SUMMARY");

	printf("\n   %-32s : %.3fx  (%s, n = %d, %d threads)\n",
		"Highest speedup (Part 2)", sum.best_size_speedup, sum.best_size_version, sum.best_size_n, MAX_THREADS);
	printf("   %-32s : %d threads  (%s, n = %d, speedup %.3fx)\n",
		"Best number of threads (Part 3)", sum.best_scal_threads, sum.best_scal_version, SCALABILITY_N, sum.best_scal_speedup);
	printf("   %-32s : %s  (%d / %d results correct)\n",
		"Verification", sum.passed_checks == sum.total_checks ? "ALL PASS" : "SOME FAILED",
		sum.passed_checks, sum.total_checks);
	printf("   %-32s : results_openmp.csv\n", "Results saved to");
	printf("   %-32s : %.1f s\n", "Total running time", total_time);

	print_title("COMPUTATION COMPLETED");
}

void run_gaussian_openmp() {

	Summary sum = { 0, 0, 0.0, "-", 0, 0.0, "-", 0 };
	double start = omp_get_wtime();

	fopen_s(&csv, "results_openmp.csv", "w");
	if (csv) fprintf(csv, "test,n,version,threads,time,speedup,efficiency,max_error,residual\n");

	run_demo(sum);
	run_size_test(sum);
	run_scalability_test(sum);

	if (csv) {
		fclose(csv);
		csv = nullptr;
	}

	print_summary(sum, omp_get_wtime() - start);
}

void print_banner() {

	int num_sizes = sizeof(matrix_sizes) / sizeof(matrix_sizes[0]);

	printf("\n");
	print_line('=');
	print_center("GAUSSIAN ELIMINATION SYSTEM");
	print_center("Sequential vs OpenMP  |  Gaussian Elimination with Partial Pivoting");
	print_line('=');

	printf(" System information\n");
	printf("   %-22s : %d\n", "Logical processors", omp_get_num_procs());
	printf("   %-22s : %d\n", "Max OpenMP threads", MAX_THREADS);
	printf("   %-22s :", "Matrix sizes");
	for (int s = 0; s < num_sizes; s++) printf(" %d", matrix_sizes[s]);
	printf("\n");
	printf("   %-22s : %d (average time is reported)\n", "Runs per result", NUM_RUNS);
	print_line('=');
}

int show_menu() {

	int choice = 0;

	printf("\n");
	print_line('-');
	print_center("MAIN MENU");
	print_line('-');
	printf("   [1] START DEMO\n");
	printf("   [2] RUN 100 DATASETS (OPENMP ONLY)\n");
	printf("   [3] END\n");
	print_line('-');
	printf(" Enter your choice: ");
	fflush(stdout);

	int result = scanf_s("%d", &choice);

	if (result == EOF) {
		return 3;
	}
	if (result != 1) {
		int c;
		while ((c = getchar()) != '\n' && c != EOF);
		return 0;
	}
	return choice;
}

////// dataset mode (used by scripts/run_experiments.py)

bool read_dataset(const char* path, double*& A_orig, double*& x_true, int& n) {

	FILE* f = nullptr;
	if (fopen_s(&f, path, "rb") != 0 || !f) return false;

	if (fread(&n, sizeof(int), 1, f) != 1 || n <= 0) {
		fclose(f);
		return false;
	}

	size_t elems = (size_t)n * (n + 1);
	A_orig = new double[elems];
	x_true = new double[n];

	bool ok = fread(A_orig, sizeof(double), elems, f) == elems &&
		fread(x_true, sizeof(double), n, f) == (size_t)n;

	fclose(f);
	return ok;
}

// openmp.exe <dataset> <seq|spmd|static|static1> <threads> <runs>
int run_dataset(int argc, char* argv[]) {

	if (argc != 5) {
		printf("Usage: openmp.exe <dataset> <seq|spmd|static|static1> <threads> <runs>\n");
		return 1;
	}

	const char* method = argv[2];
	int threads = atoi(argv[3]);
	int runs = atoi(argv[4]);

	int v = -1;
	if (strcmp(method, "spmd") == 0) v = 0;
	else if (strcmp(method, "static") == 0) v = 1;
	else if (strcmp(method, "static1") == 0) v = 2;
	else if (strcmp(method, "seq") != 0) {
		printf("ERROR: unknown method %s\n", method);
		return 1;
	}
	if (threads < 1 || threads > MAX_THREADS || runs < 1) {
		printf("ERROR: threads must be 1 to %d and runs at least 1\n", MAX_THREADS);
		return 1;
	}

	int n = 0;
	double* A_orig = nullptr;
	double* x_true = nullptr;

	if (!read_dataset(argv[1], A_orig, x_true, n)) {
		printf("ERROR: cannot read dataset %s\n", argv[1]);
		return 1;
	}

	size_t bytes = (size_t)n * (n + 1) * sizeof(double);
	double* A = new double[(size_t)n * (n + 1)];
	double* x = new double[n];
	double total = 0.0;

	for (int r = 0; r < runs; r++) {
		memcpy(A, A_orig, bytes);
		if (v < 0) total += gaussian_serial(A, x, n);
		else total += versions[v](A, x, n, threads);
	}

	printf("RESULT,%.9e,%.6e,%.6e\n", total / runs, max_difference(x, x_true, n), residual(A_orig, x, n));

	delete[] A_orig;
	delete[] A;
	delete[] x_true;
	delete[] x;
	return 0;
}

int main(int argc, char* argv[]) {

	if (argc > 1) {
		return run_dataset(argc, argv);
	}

	int choice = 0;

	print_banner();

	do {
		choice = show_menu();

		if (choice == 1) {
			run_gaussian_openmp();
		}
		else if (choice == 2) {
			print_title("100 DATASETS BENCHMARK");
			printf(" Running Sequential + OpenMP only...\n");
			printf(" Dataset files and benchmark settings are managed by scripts/run_experiments.py.\n\n");
			int result = system("run_100_datasets.bat");
			if (result != 0) {
				printf("\n100 Dataset benchmark returned an error. Check Python, MPI and executable paths.\n");
			}
			printf("\nPress Enter to return to the menu...");
			int c; while ((c = getchar()) != '\n' && c != EOF) {}
			getchar();
		}
		else if (choice == 3) {
			print_title("PROGRAM ENDED");
		}
		else {
			printf(" Invalid choice, please enter 1, 2 or 3.\n");
		}

	} while (choice != 3);

	return 0;
}
