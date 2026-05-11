#!/bin/bash
# ============================================================
#  Benchmark Script: Run serial + parallel and collect times
#  Usage: bash run_benchmark.sh
# ============================================================

echo "============================================"
echo " Monte Carlo Heat Transfer — Benchmark Run"
echo "============================================"

# --- Compile ---
echo ""
echo "[1/3] Compiling serial version..."
g++ -O2 -o serial monte_carlo_serial.cpp
echo "      Done: ./serial"

echo ""
echo "[2/3] Compiling parallel (OpenMP) version..."
g++ -O2 -fopenmp -o parallel monte_carlo_parallel.cpp
echo "      Done: ./parallel"

echo ""
echo "[3/3] Running benchmarks..."
echo ""

# Output CSV for Python visualization
CSV="speedup_data.csv"
echo "threads,time,speedup" > $CSV

# Run serial first to get T1
echo "--- SERIAL (1 thread baseline) ---"
T1=$(OMP_NUM_THREADS=1 ./serial | grep "Execution time" | awk '{print $4}')
echo "  T1 = $T1 seconds"
echo "1,$T1,1.0" >> $CSV

# Run parallel with increasing threads
for THREADS in 2 4 8; do
    echo ""
    echo "--- PARALLEL ($THREADS threads) ---"
    TN=$(OMP_NUM_THREADS=$THREADS ./parallel | grep "Execution time" | awk '{print $4}')
    
    # Compute speedup = T1 / TN
    SPEEDUP=$(echo "scale=4; $T1 / $TN" | bc)
    echo "  T$THREADS = $TN seconds  |  Speedup = $SPEEDUP x"
    echo "$THREADS,$TN,$SPEEDUP" >> $CSV
done

echo ""
echo "============================================"
echo " Benchmark complete! Results in: $CSV"
echo " Run: python3 visualize.py  to plot graphs"
echo "============================================"
