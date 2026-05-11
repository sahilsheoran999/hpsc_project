"""
============================================================
 Visualization Script for Monte Carlo Heat Transfer Project
 Author: [Your Name] | IIT Mandi | HPC Project
============================================================
 Generates:
   1. Speedup vs Threads plot
   2. Efficiency vs Threads plot
   3. Sample ray paths in the 2D enclosure
============================================================
 Requirements: pip install matplotlib numpy
 Usage:        python3 visualize.py
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, csv

# ──────────────────────────────────────────────
# 1.  SPEEDUP & EFFICIENCY PLOTS
# ──────────────────────────────────────────────

def plot_speedup(csv_file="speedup_data.csv"):
    """Read benchmark CSV and plot speedup + efficiency."""

    # ── Use sample data if CSV doesn't exist yet ──
    if os.path.exists(csv_file):
        threads, times, speedups = [], [], []
        with open(csv_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                threads.append(int(row["threads"]))
                times.append(float(row["time"]))
                speedups.append(float(row["speedup"]))
    else:
        print(f"[INFO] '{csv_file}' not found — using sample data for demo.")
        # Realistic sample data (typical OpenMP results)
        threads  = [1,   2,    4,    8   ]
        times    = [28.4, 14.6, 7.8, 4.5 ]   # seconds
        speedups = [1.0,  1.94, 3.64, 6.31]

    efficiency = [s / t for s, t in zip(speedups, threads)]
    ideal_speedup = threads  # perfect linear scaling

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Monte Carlo Heat Transfer — Parallel Performance", fontsize=14, fontweight='bold')

    # --- Speedup plot ---
    ax1 = axes[0]
    ax1.plot(threads, ideal_speedup, 'k--', label='Ideal (linear)', linewidth=1.5)
    ax1.plot(threads, speedups, 'bo-', label='Measured speedup', linewidth=2, markersize=8)
    for t, s in zip(threads, speedups):
        ax1.annotate(f"{s:.2f}x", xy=(t, s), xytext=(t + 0.1, s + 0.1), fontsize=9)
    ax1.set_xlabel("Number of Threads", fontsize=12)
    ax1.set_ylabel("Speedup (T₁ / Tₙ)", fontsize=12)
    ax1.set_title("Speedup vs Threads")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(threads)

    # --- Efficiency plot ---
    ax2 = axes[1]
    ax2.bar(threads, [e * 100 for e in efficiency], color='steelblue', width=0.6, edgecolor='black')
    ax2.axhline(100, color='red', linestyle='--', linewidth=1.5, label='100% efficiency')
    for t, e in zip(threads, efficiency):
        ax2.text(t, e * 100 + 1.5, f"{e*100:.1f}%", ha='center', fontsize=9)
    ax2.set_xlabel("Number of Threads", fontsize=12)
    ax2.set_ylabel("Parallel Efficiency (%)", fontsize=12)
    ax2.set_title("Efficiency vs Threads")
    ax2.set_ylim(0, 115)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_xticks(threads)

    plt.tight_layout()
    plt.savefig("speedup_plot.png", dpi=150, bbox_inches='tight')
    print("Saved: speedup_plot.png")
    plt.show()

    # Print table
    print("\n{'─'*55}")
    print(f"{'Threads':>8} {'Time (s)':>12} {'Speedup':>10} {'Efficiency':>12}")
    print("─" * 47)
    for t, tm, sp, ef in zip(threads, times, speedups, efficiency):
        print(f"{t:>8} {tm:>12.2f} {sp:>10.2f}x {ef*100:>11.1f}%")
    print("─" * 47)


# ──────────────────────────────────────────────
# 2.  RAY PATH VISUALIZATION (Python simulation)
# ──────────────────────────────────────────────

def simulate_ray(x0, y0, angle, seed=None, max_bounces=100, absorption=0.1):
    """Simulate a single ray and return its path as list of (x,y) points."""
    rng = np.random.default_rng(seed)
    path = [(x0, y0)]
    x, y = x0, y0
    dx, dy = np.cos(angle), np.sin(angle)

    for _ in range(max_bounces):
        t_left   = (-x / dx)      if dx < 0 else 1e18
        t_right  = ((1-x) / dx)   if dx > 0 else 1e18
        t_bottom = (-y / dy)      if dy < 0 else 1e18
        t_top    = ((1-y) / dy)   if dy > 0 else 1e18

        t_min = min(t_left, t_right, t_bottom, t_top)
        x += dx * t_min
        y += dy * t_min
        x = np.clip(x, 0, 1)
        y = np.clip(y, 0, 1)
        path.append((x, y))

        if y >= 1.0 - 1e-9:          # hit TOP
            return path, "top"
        if y <= 1e-9:                 # hit BOTTOM
            if rng.random() < absorption:
                return path, "absorbed"
            theta = rng.random() * np.pi
            dx, dy = np.cos(theta), np.sin(theta)
            continue
        # side wall
        if rng.random() < absorption:
            return path, "absorbed"
        if abs(x - 0) < 1e-9 or abs(x - 1) < 1e-9:
            dx = -dx
        if abs(y - 0) < 1e-9 or abs(y - 1) < 1e-9:
            dy = -dy

    return path, "lost"


def plot_ray_paths(n_rays=15):
    """Visualize ray paths inside the 2D enclosure."""
    fig, ax = plt.subplots(figsize=(7, 7))

    # Draw enclosure
    rect = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='black', linewidth=2)
    ax.add_patch(rect)

    # Color the walls
    ax.fill_between([0, 1], [0, 0], [-0.02, -0.02], color='red',   alpha=0.4, label='Hot wall (source)')
    ax.fill_between([0, 1], [1, 1], [1.02, 1.02],   color='blue',  alpha=0.4, label='Cold wall (target)')

    colors = {'top': 'blue', 'absorbed': 'orange', 'lost': 'gray'}
    labels = {'top': 'Reached cold wall', 'absorbed': 'Absorbed', 'lost': 'Max bounces'}
    seen = set()

    rng = np.random.default_rng(0)
    for i in range(n_rays):
        x0    = rng.random()
        angle = rng.random() * np.pi
        path, outcome = simulate_ray(x0, 0.0, angle, seed=i, max_bounces=80)

        xs = [p[0] for p in path]
        ys = [p[1] for p in path]

        label = labels[outcome] if outcome not in seen else None
        ax.plot(xs, ys, color=colors[outcome], alpha=0.6, linewidth=0.9, label=label)
        ax.plot(xs[0], ys[0], 'r.', markersize=4)  # start
        seen.add(outcome)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title(f"Ray Paths in 2D Square Enclosure (n={n_rays})", fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig("ray_paths.png", dpi=150, bbox_inches='tight')
    print("Saved: ray_paths.png")
    plt.show()


# ──────────────────────────────────────────────
# 3.  MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Visualization Script ===\n")
    print("Generating speedup plots...")
    plot_speedup()
    print("\nGenerating ray path visualization...")
    plot_ray_paths(n_rays=20)
    print("\nAll plots saved!")
