#!/usr/bin/env python3
"""
Publication-quality combined trajectory comparison: With Mass vs Without Mass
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


def plot_trajectories(ax, x_demo, y_demo, z_demo, x_stt, y_stt, z_stt,
                      x_kmp, y_kmp, z_kmp, x_dmp, y_dmp, z_dmp,
                      title, show_legend=False):
    """Plot all trajectories on a given axis."""

    # Plot Demonstration (dotted black line)
    ax.plot(x_demo, y_demo, z_demo, 'k:', linewidth=2.5,
            label='Demonstration', alpha=0.9)

    # Plot STT-LfD (orange solid line)
    ax.plot(x_stt, y_stt, z_stt, color='#FF6B35', linestyle='-',
            linewidth=2.5, label='STT-LfD', alpha=0.9)

    # Plot KMP+LQR (yellow/gold solid line)
    ax.plot(x_kmp, y_kmp, z_kmp, color='#F7B801', linestyle='-',
            linewidth=2.5, label='KMP+LQR', alpha=0.9)

    # Plot DMP+MPC (purple/magenta solid line)
    ax.plot(x_dmp, y_dmp, z_dmp, color='#9D4EDD', linestyle='-',
            linewidth=2.5, label='DMP+MPC', alpha=0.9)

    # Set labels with publication-quality font
    ax.set_xlabel('x (m)', fontsize=14, labelpad=10)
    ax.set_ylabel('y (m)', fontsize=14, labelpad=10)
    ax.set_zlabel('z (m)', fontsize=14, labelpad=10)

    # Set title
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)

    # Grid with subtle styling
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # Tick parameters
    ax.tick_params(axis='both', which='major', labelsize=11)

    # Set viewing angle for better visualization
    ax.view_init(elev=20, azim=45)


def main():
    print("Loading trajectories...")

    # ==================== WITHOUT MASS ====================
    # Paths for without mass
    kmp_nomass_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/plots/ee_pose_tf.csv"
    dmp_nomass_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/plots/ee_pose_tf.csv"
    stt_nomass_path = "/home/iisc-hiro-lab-phd-2/Documents/STT_outputs/plots/end_effector_stt.csv"

    # Load without mass trajectories
    x_kmp_nomass, y_kmp_nomass, z_kmp_nomass = load_trajectory(kmp_nomass_path)
    x_dmp_nomass, y_dmp_nomass, z_dmp_nomass = load_trajectory(dmp_nomass_path)
    x_stt_nomass, y_stt_nomass, z_stt_nomass = load_trajectory(stt_nomass_path)

    print(f"✓ Without Mass - KMP: {len(x_kmp_nomass)} points")
    print(f"✓ Without Mass - DMP: {len(x_dmp_nomass)} points")
    print(f"✓ Without Mass - STT: {len(x_stt_nomass)} points")

    # ==================== WITH MASS ====================
    # Paths for with mass
    kmp_mass_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/plots_with_mass/ee_pose_tf.csv"
    dmp_mass_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/plots_with_mass/ee_pose_tf.csv"
    stt_mass_path = "/home/iisc-hiro-lab-phd-2/Documents/STT_outputs/plots_with_mass/end_effector_stt.csv"

    # Load with mass trajectories
    x_kmp_mass, y_kmp_mass, z_kmp_mass = load_trajectory(kmp_mass_path)
    x_dmp_mass, y_dmp_mass, z_dmp_mass = load_trajectory(dmp_mass_path)
    x_stt_mass, y_stt_mass, z_stt_mass = load_trajectory(stt_mass_path)

    print(f"✓ With Mass - KMP: {len(x_kmp_mass)} points")
    print(f"✓ With Mass - DMP: {len(x_dmp_mass)} points")
    print(f"✓ With Mass - STT: {len(x_stt_mass)} points")

    # ==================== DEMONSTRATION (same for both) ====================
    demo_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory_adjusted.csv"
    x_demo, y_demo, z_demo = load_trajectory(demo_path)
    print(f"✓ Demonstration: {len(x_demo)} points")

    # ==================== CALCULATE COMMON AXIS LIMITS ====================
    # Combine all data from both conditions
    all_x = np.concatenate([
        x_kmp_nomass, x_dmp_nomass, x_stt_nomass,
        x_kmp_mass, x_dmp_mass, x_stt_mass, x_demo
    ])
    all_y = np.concatenate([
        y_kmp_nomass, y_dmp_nomass, y_stt_nomass,
        y_kmp_mass, y_dmp_mass, y_stt_mass, y_demo
    ])
    all_z = np.concatenate([
        z_kmp_nomass, z_dmp_nomass, z_stt_nomass,
        z_kmp_mass, z_dmp_mass, z_stt_mass, z_demo
    ])

    # Calculate ranges
    x_range = [all_x.min(), all_x.max()]
    y_range = [all_y.min(), all_y.max()]
    z_range = [all_z.min(), all_z.max()]

    # Calculate max range for equal aspect ratio
    max_range = np.array([
        x_range[1] - x_range[0],
        y_range[1] - y_range[0],
        z_range[1] - z_range[0]
    ]).max() / 2.0

    # Calculate midpoints
    mid_x = np.mean(x_range)
    mid_y = np.mean(y_range)
    mid_z = np.mean(z_range)

    print(f"\nAxis ranges:")
    print(f"  X: [{x_range[0]:.4f}, {x_range[1]:.4f}] m")
    print(f"  Y: [{y_range[0]:.4f}, {y_range[1]:.4f}] m")
    print(f"  Z: [{z_range[0]:.4f}, {z_range[1]:.4f}] m")

    # ==================== CREATE FIGURE WITH SUBPLOTS ====================
    fig = plt.figure(figsize=(18, 8))

    # Create subplots
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    # Plot WITHOUT MASS (left subplot)
    plot_trajectories(ax1, x_demo, y_demo, z_demo,
                     x_stt_nomass, y_stt_nomass, z_stt_nomass,
                     x_kmp_nomass, y_kmp_nomass, z_kmp_nomass,
                     x_dmp_nomass, y_dmp_nomass, z_dmp_nomass,
                     title='Without Mass')

    # Plot WITH MASS (right subplot)
    plot_trajectories(ax2, x_demo, y_demo, z_demo,
                     x_stt_mass, y_stt_mass, z_stt_mass,
                     x_kmp_mass, y_kmp_mass, z_kmp_mass,
                     x_dmp_mass, y_dmp_mass, z_dmp_mass,
                     title='With Mass')

    # Set same axis limits for both subplots
    for ax in [ax1, ax2]:
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        # Set box aspect ratio for equal scaling
        try:
            ax.set_box_aspect([1, 1, 1])
        except:
            pass

    # ==================== CREATE LEGEND AT TOP CENTER ====================
    # Get handles and labels from first subplot
    handles, labels = ax1.get_legend_handles_labels()

    # Create horizontal legend at top center of figure
    fig.legend(handles, labels,
              loc='upper center',
              ncol=4,
              fontsize=14,
              frameon=True,
              fancybox=True,
              shadow=True,
              bbox_to_anchor=(0.5, 0.98))

    # Adjust layout to make room for legend
    plt.subplots_adjust(top=0.90, bottom=0.05, left=0.05, right=0.95, wspace=0.15)

    # ==================== SAVE FIGURE ====================
    save_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/final_trajectory_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Publication-quality figure saved to: {save_path}")

    # Also save as PDF for paper submission
    pdf_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/final_trajectory_comparison.pdf"
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='white')
    print(f"✓ PDF version saved to: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
