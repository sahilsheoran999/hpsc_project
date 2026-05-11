/*
 * ============================================================
 *  Parallel Monte Carlo Simulation for Heat Transfer
 *  PARALLEL VERSION — OpenMP
 *  Author: [Your Name] | IIT Mandi | HPC Project
 * ============================================================
 *
 * Parallelization Strategy:
 *   The outer loop over NUM_RAYS is embarrassingly parallel —
 *   each ray trace is independent of all others.
 *   We use #pragma omp parallel for with a reduction on 'hits'
 *   so each thread accumulates its own count, then they are
 *   summed at the end. Thread-local RNG avoids data races.
 *
 * Compile:  g++ -O2 -fopenmp -o parallel monte_carlo_parallel.cpp
 * Run:      OMP_NUM_THREADS=4 ./parallel
 *       or: ./parallel   (uses all available cores)
 * ============================================================
 */

#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <omp.h>

// --------------- Simulation Parameters ---------------
const int    NUM_RAYS   = 5000000;
const double ABSORPTION = 0.1;
const int    MAX_BOUNCES= 200;
const double PI         = 3.14159265358979323846;

// --------------- Thread-local random number (avoid race conditions) ---------------
// Each thread gets its own seed via thread id
inline double rand_local(unsigned int* seed) {
    return (double)rand_r(seed) / ((double)RAND_MAX + 1.0);
}

// --------------- Single ray trace (same logic as serial) ---------------
int trace_ray(double x0, double y0, double angle, unsigned int* seed) {
    double x  = x0;
    double y  = y0;
    double dx = cos(angle);
    double dy = sin(angle);

    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {

        double t_left   = (dx < 0) ? (-x / dx)         : 1e18;
        double t_right  = (dx > 0) ? ((1.0 - x) / dx)  : 1e18;
        double t_bottom = (dy < 0) ? (-y / dy)          : 1e18;
        double t_top    = (dy > 0) ? ((1.0 - y) / dy)  : 1e18;

        double t_min = std::min(std::min(t_left, t_right), std::min(t_bottom, t_top));

        x += dx * t_min;
        y += dy * t_min;

        if (x < 0.0) x = 0.0;  if (x > 1.0) x = 1.0;
        if (y < 0.0) y = 0.0;  if (y > 1.0) y = 1.0;

        // TOP wall → hit detected
        if (t_min == t_top && y >= 1.0 - 1e-9) {
            return 1;
        }

        // BOTTOM wall
        if (t_min == t_bottom && y <= 1e-9) {
            if (rand_local(seed) < ABSORPTION) return 0;
            double theta = rand_local(seed) * PI;
            dx = cos(theta);
            dy = sin(theta);
            continue;
        }

        // SIDE walls
        if (rand_local(seed) < ABSORPTION) return 0;
        if (t_min == t_left  || t_min == t_right)  dx = -dx;
        if (t_min == t_bottom|| t_min == t_top)    dy = -dy;
    }

    return 0;
}

// --------------- Main ---------------
int main() {
    int num_threads = omp_get_max_threads();

    std::cout << "=== Monte Carlo Heat Transfer Simulation (PARALLEL - OpenMP) ===\n";
    std::cout << "Rays: " << NUM_RAYS
              << "  |  Threads: " << num_threads
              << "  |  Absorption: " << ABSORPTION << "\n\n";

    auto t_start = std::chrono::high_resolution_clock::now();

    long long hits = 0;

    // -------------------------------------------------------
    // KEY PARALLELISM: OpenMP parallel for with reduction
    // - 'reduction(+:hits)' safely accumulates across threads
    // - Each thread has its own RNG seed (thread_id * prime)
    // -------------------------------------------------------
    #pragma omp parallel reduction(+:hits)
    {
        int tid = omp_get_thread_num();
        unsigned int seed = (unsigned int)(42 + tid * 1000003);  // unique seed per thread

        #pragma omp for schedule(dynamic, 1000)
        for (int i = 0; i < NUM_RAYS; i++) {
            double x0    = rand_local(&seed);
            double angle = rand_local(&seed) * PI;
            hits += trace_ray(x0, 0.0, angle, &seed);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();

    double heat_transfer = (double)hits / NUM_RAYS;

    std::cout << "Threads used           : " << num_threads << "\n";
    std::cout << "Rays reaching top wall : " << hits << "\n";
    std::cout << "Heat transfer factor   : " << heat_transfer << "\n";
    std::cout << "Execution time         : " << elapsed << " seconds\n";

    return 0;
}
