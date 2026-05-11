/*
 * ============================================================
 *  Parallel Monte Carlo Simulation for Heat Transfer
 *  SERIAL VERSION
 *  Author: [Your Name] | IIT Mandi | HPC Project
 * ============================================================
 *
 * Physical Problem:
 *   A 2D unit square enclosure [0,1] x [0,1].
 *   Rays (energy bundles) are emitted randomly from the
 *   bottom boundary (y=0, the "hot" wall).
 *   Each ray travels in a random direction and bounces off
 *   walls with partial absorption at each hit.
 *   We count how many rays eventually reach the TOP wall
 *   (y=1, the "target/cold" wall) to estimate heat transfer.
 *
 * Compile:  g++ -O2 -o serial monte_carlo_serial.cpp
 * Run:      ./serial
 * ============================================================
 */

#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <chrono>

// --------------- Simulation Parameters ---------------
const int    NUM_RAYS       = 5000000;  // Total rays to simulate
const double ABSORPTION     = 0.1;     // Absorption probability per wall hit
const int    MAX_BOUNCES    = 200;     // Safety limit on bounces per ray
const double PI             = 3.14159265358979323846;

// --------------- Random number in [0, 1) ---------------
inline double rand01() {
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

// --------------- Single ray trace ---------------
// Returns 1 if ray hits the TOP wall (y=1), else 0
int trace_ray(double x0, double y0, double angle) {
    double x = x0;
    double y = y0;
    double dx = cos(angle);   // x-component of direction
    double dy = sin(angle);   // y-component of direction

    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {

        // --- Compute time-to-hit each boundary ---
        double t_left   = (dx < 0) ? (-x / dx)          : 1e18;
        double t_right  = (dx > 0) ? ((1.0 - x) / dx)   : 1e18;
        double t_bottom = (dy < 0) ? (-y / dy)           : 1e18;
        double t_top    = (dy > 0) ? ((1.0 - y) / dy)   : 1e18;

        // Find the nearest wall
        double t_min = std::min(std::min(t_left, t_right), std::min(t_bottom, t_top));

        // Move ray to hit point
        x += dx * t_min;
        y += dy * t_min;

        // Clamp to [0,1] to avoid floating-point drift
        if (x < 0.0) x = 0.0;
        if (x > 1.0) x = 1.0;
        if (y < 0.0) y = 0.0;
        if (y > 1.0) y = 1.0;

        // --- Check which wall was hit ---

        // TOP wall hit → ray reaches cold wall → count it
        if (t_min == t_top && y >= 1.0 - 1e-9) {
            return 1;
        }

        // BOTTOM wall hit → re-emit or absorb
        if (t_min == t_bottom && y <= 1e-9) {
            if (rand01() < ABSORPTION) return 0;  // absorbed
            // Reflect upward (diffuse)
            double theta = rand01() * PI;          // angle in (0, pi) → upward
            dx = cos(theta);
            dy = sin(theta);
            continue;
        }

        // LEFT or RIGHT wall → absorb with probability, else reflect
        if (rand01() < ABSORPTION) return 0;

        if (t_min == t_left  || t_min == t_right)  dx = -dx;  // flip x
        if (t_min == t_bottom|| t_min == t_top)    dy = -dy;  // flip y
    }

    return 0;  // Ray didn't reach top within bounce limit
}

// --------------- Main ---------------
int main() {
    srand(42);   // Fixed seed for reproducibility

    std::cout << "=== Monte Carlo Heat Transfer Simulation (SERIAL) ===\n";
    std::cout << "Rays: " << NUM_RAYS << "  |  Absorption: " << ABSORPTION << "\n\n";

    // Start timer
    auto t_start = std::chrono::high_resolution_clock::now();

    long long hits = 0;

    for (int i = 0; i < NUM_RAYS; i++) {
        // Emit ray from random point on bottom wall (y=0)
        double x0    = rand01();          // random x in [0,1]
        double angle = rand01() * PI;    // upward direction (0 to π)

        hits += trace_ray(x0, 0.0, angle);
    }

    // Stop timer
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();

    double heat_transfer = (double)hits / NUM_RAYS;

    std::cout << "Rays reaching top wall : " << hits << "\n";
    std::cout << "Heat transfer factor   : " << heat_transfer << "\n";
    std::cout << "Execution time         : " << elapsed << " seconds\n";

    return 0;
}
