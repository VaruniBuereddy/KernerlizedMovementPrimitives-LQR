#!/usr/bin/env python3
"""
Compare KMP and STT end-effector trajectories in 3D.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_trajectory(csv_path):
    """Load trajectory CSV and extract x, y, z positions."""
    df = pd.read_csv(csv_path)

    # Try different possible column names
    if 'x' in df.columns:
        x, y, z = df['x'].values, df['y'].values, df['z'].values
    elif 'ee_x' in df.columns:
        x, y, z = df['ee_x'].values, df['ee_y'].values, df['ee_z'].values
    elif df.shape[1] >= 4:  # Assume t, x, y, z if no headers
        x, y, z = df.iloc[:, 1].values, df.iloc[:, 2].values, df.iloc[:, 3].values
    else:
        raise ValueError(f"Cannot determine position columns in {csv_path}")

    return x, y, z


def main():
    # Paths
    kmp_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/plots_with_mass/ee_pose_tf.csv"
    dmp_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/plots_with_mass/ee_pose_tf.csv"
    stt_path = "/home/iisc-hiro-lab-phd-2/Documents/STT_outputs/plots_with_mass/end_effector_stt.csv"
    #stt_tube_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory.csv"
    stt_tube_adjusted_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory_adjusted.csv"

    print("Loading trajectories...")

    # Load KMP trajectory
    x_kmp, y_kmp, z_kmp = load_trajectory(kmp_path)
    print(f"KMP trajectory: {len(x_kmp)} points")
    print(f"  X: [{x_kmp.min():.4f}, {x_kmp.max():.4f}] m")
    print(f"  Y: [{y_kmp.min():.4f}, {y_kmp.max():.4f}] m")
    print(f"  Z: [{z_kmp.min():.4f}, {z_kmp.max():.4f}] m")

    # Load DMP trajectory
    x_dmp, y_dmp, z_dmp = load_trajectory(dmp_path)
    print(f"\nDMP trajectory: {len(x_dmp)} points")
    print(f"  X: [{x_dmp.min():.4f}, {x_dmp.max():.4f}] m")
    print(f"  Y: [{y_dmp.min():.4f}, {y_dmp.max():.4f}] m")
    print(f"  Z: [{z_dmp.min():.4f}, {z_dmp.max():.4f}] m")

    # Load STT trajectory
    x_stt, y_stt, z_stt = load_trajectory(stt_path)
    print(f"\nSTT trajectory: {len(x_stt)} points")
    print(f"  X: [{x_stt.min():.4f}, {x_stt.max():.4f}] m")
    print(f"  Y: [{y_stt.min():.4f}, {y_stt.max():.4f}] m")
    print(f"  Z: [{z_stt.min():.4f}, {z_stt.max():.4f}] m")

    # Load STT Tube Adjusted trajectory (z-shifted to match STT start)
    x_tube_adj, y_tube_adj, z_tube_adj = load_trajectory(stt_tube_adjusted_path)
    print(f"\nSTT Tube Adjusted (z-shifted) trajectory: {len(x_tube_adj)} points")
    print(f"  X: [{x_tube_adj.min():.4f}, {x_tube_adj.max():.4f}] m")
    print(f"  Y: [{y_tube_adj.min():.4f}, {y_tube_adj.max():.4f}] m")
    print(f"  Z: [{z_tube_adj.min():.4f}, {z_tube_adj.max():.4f}] m")

    # Create 3D plot
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot KMP trajectory
    ax.plot(x_kmp, y_kmp, z_kmp, 'b-', linewidth=2.5, label='KMP', alpha=0.8)
    ax.scatter(x_kmp[0], y_kmp[0], z_kmp[0], c='blue', s=120, marker='o',
               edgecolors='black', linewidths=2)
    ax.scatter(x_kmp[-1], y_kmp[-1], z_kmp[-1], c='blue', s=120, marker='X',
               edgecolors='black', linewidths=2)

    # Plot DMP trajectory
    ax.plot(x_dmp, y_dmp, z_dmp, 'm-', linewidth=2.5, label='DMP', alpha=0.8)
    ax.scatter(x_dmp[0], y_dmp[0], z_dmp[0], c='magenta', s=120, marker='o',
               edgecolors='black', linewidths=2)
    ax.scatter(x_dmp[-1], y_dmp[-1], z_dmp[-1], c='magenta', s=120, marker='X',
               edgecolors='black', linewidths=2)

    # Plot STT trajectory
    ax.plot(x_stt, y_stt, z_stt, 'r-', linewidth=2.5, label='STT', alpha=0.8)
    ax.scatter(x_stt[0], y_stt[0], z_stt[0], c='red', s=120, marker='o',
               edgecolors='black', linewidths=2)
    ax.scatter(x_stt[-1], y_stt[-1], z_stt[-1], c='red', s=120, marker='X',
               edgecolors='black', linewidths=2)

    # Plot STT Tube Adjusted trajectory (z-shifted)
    ax.plot(x_tube_adj, y_tube_adj, z_tube_adj, 'orange', linewidth=2.5,
            label='STT Tube (z-adjusted)', alpha=0.8)
    ax.scatter(x_tube_adj[0], y_tube_adj[0], z_tube_adj[0], c='orange', s=120, marker='o',
               edgecolors='black', linewidths=2)
    ax.scatter(x_tube_adj[-1], y_tube_adj[-1], z_tube_adj[-1], c='orange', s=120, marker='X',
               edgecolors='black', linewidths=2)

    # Set labels
    ax.set_xlabel('X [m]', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y [m]', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z [m]', fontsize=12, fontweight='bold')
    ax.set_title('End-Effector Trajectory Comparison: KMP vs DMP vs STT vs STT Tube',
                 fontsize=14, fontweight='bold', pad=20)

    # Calculate combined ranges for equal aspect ratio (all 4 trajectories)
    all_x = np.concatenate([x_kmp, x_stt, x_dmp, x_tube_adj])
    all_y = np.concatenate([y_kmp, y_stt, y_dmp, y_tube_adj])
    all_z = np.concatenate([z_kmp, z_stt, z_dmp, z_tube_adj])

    x_range = [all_x.min(), all_x.max()]
    y_range = [all_y.min(), all_y.max()]
    z_range = [all_z.min(), all_z.max()]

    # Calculate max range for equal aspect
    max_range = np.array([
        x_range[1] - x_range[0],
        y_range[1] - y_range[0],
        z_range[1] - z_range[0]
    ]).max() / 2.0

    # Set equal aspect ratio
    mid_x = np.mean(x_range)
    mid_y = np.mean(y_range)
    mid_z = np.mean(z_range)

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    # Set box aspect ratio
    try:
        ax.set_box_aspect([1, 1, 1])
    except:
        pass

    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    save_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/kmp_vs_stt_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Figure saved to: {save_path}")

    plt.show()


if __name__ == "__main__":
    main()
