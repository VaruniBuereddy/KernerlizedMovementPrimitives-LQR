#!/usr/bin/env python3
"""
Read STT_tube.csv file, compute the center of the tube (average of min/max joint angles),
compute forward kinematics to get end-effector trajectory, and plot it.

Uses direct DH parameters for FR3 forward kinematics (no mesh files needed).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import pinocchio as pin


def load_stt_tube(csv_path):
    """
    Load STT_tube.csv file.

    Format:
    - Column 0: time
    - Columns 1-2: joint 1 min and max
    - Columns 3-4: joint 2 min and max
    - ...
    - Columns 13-14: joint 7 min and max

    Returns:
    - time: (N,) array of timestamps
    - joint_centers: (N, 7) array of joint angles (center of min/max tube)
    - joint_mins: (N, 7) array of minimum joint angles
    - joint_maxs: (N, 7) array of maximum joint angles
    """
    # Load CSV (no header)
    data = pd.read_csv(csv_path, header=None).values

    print(f"Loaded STT_tube.csv: shape = {data.shape}")

    # Extract time
    time = data[:, 0]

    # Extract joint angles (7 joints, each with min and max)
    joint_mins = np.zeros((len(time), 7))
    joint_maxs = np.zeros((len(time), 7))
    joint_centers = np.zeros((len(time), 7))

    for j in range(7):
        col_min = 1 + 2*j
        col_max = 1 + 2*j + 1

        joint_mins[:, j] = data[:, col_min]
        joint_maxs[:, j] = data[:, col_max]
        joint_centers[:, j] = (joint_mins[:, j] + joint_maxs[:, j]) / 2.0

    print(f"Time range: [{time[0]:.3f}, {time[-1]:.3f}] s")
    print(f"Number of timesteps: {len(time)}")
    print(f"\nJoint center ranges:")
    for j in range(7):
        print(f"  Joint {j+1}: [{joint_centers[:, j].min():.4f}, {joint_centers[:, j].max():.4f}] rad")

    return time, joint_centers, joint_mins, joint_maxs


def load_robot_model(urdf_path):
    """
    Load robot model using Pinocchio.

    Parameters:
    - urdf_path: path to URDF file

    Returns:
    - model: Pinocchio robot model
    - data: Pinocchio data structure for computations
    - ee_frame_id: ID of the end-effector frame
    """
    # Load the URDF model
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    # Find the end-effector frame (fr3_link8 is the flange)
    ee_frame_name = 'fr3_link8'

    # Check if frame exists, otherwise use the last frame
    if model.existFrame(ee_frame_name):
        ee_frame_id = model.getFrameId(ee_frame_name)
    else:
        # Use the last frame
        ee_frame_id = len(model.frames) - 1
        print(f"WARNING: Frame '{ee_frame_name}' not found, using last frame: {model.frames[ee_frame_id].name}")

    print(f"Robot model loaded: {model.name}")
    print(f"Number of joints: {model.nq}")
    print(f"End-effector frame: {model.frames[ee_frame_id].name} (ID: {ee_frame_id})")

    return model, data, ee_frame_id


def compute_fk_pinocchio(model, data, ee_frame_id, q):
    """
    Compute forward kinematics using Pinocchio.

    Parameters:
    - model: Pinocchio robot model
    - data: Pinocchio data structure
    - ee_frame_id: ID of the end-effector frame
    - q: (7,) array of joint angles [q1, q2, ..., q7] in radians

    Returns:
    - T: 4x4 homogeneous transformation matrix from base to end-effector
    - ee_pos: (3,) end-effector position [x, y, z]
    """
    # Pad configuration to match model.nq (includes gripper joints)
    # FR3 has 7 arm joints + 2 gripper joints (fr3_finger_joint1, fr3_finger_joint2)
    q_full = np.zeros(model.nq)
    q_full[:7] = q  # Set the first 7 joints (arm)
    # Gripper joints default to 0 (closed or neutral position)

    # Compute forward kinematics
    pin.forwardKinematics(model, data, q_full)

    # Update frame placements
    pin.updateFramePlacements(model, data)

    # Get the end-effector transform
    T = data.oMf[ee_frame_id].homogeneous

    # Extract position
    ee_pos = T[:3, 3]

    return T, ee_pos


def compute_fk_trajectory(joint_trajectory, urdf_path):
    """
    Compute forward kinematics for a trajectory of joint angles using Pinocchio.

    Parameters:
    - joint_trajectory: (N, 7) array of joint angles
    - urdf_path: path to URDF file

    Returns:
    - ee_positions: (N, 3) array of end-effector positions [x, y, z]
    """
    N = joint_trajectory.shape[0]
    ee_positions = np.zeros((N, 3))

    # Load robot model using Pinocchio
    print(f"Loading URDF from: {urdf_path}")
    model, data, ee_frame_id = load_robot_model(urdf_path)

    print(f"\nComputing forward kinematics for {N} timesteps...")

    for i in range(N):
        _, ee_pos = compute_fk_pinocchio(model, data, ee_frame_id, joint_trajectory[i])
        ee_positions[i] = ee_pos

        if i % 50 == 0:
            print(f"  Processed {i}/{N} timesteps...")

    print(f"Forward kinematics complete!")
    print(f"\nEnd-effector position range:")
    print(f"  X: [{ee_positions[:, 0].min():.4f}, {ee_positions[:, 0].max():.4f}] m")
    print(f"  Y: [{ee_positions[:, 1].min():.4f}, {ee_positions[:, 1].max():.4f}] m")
    print(f"  Z: [{ee_positions[:, 2].min():.4f}, {ee_positions[:, 2].max():.4f}] m")

    return ee_positions


def plot_ee_trajectory(time, ee_positions, joint_centers=None, save_path=None):
    """
    Plot the end-effector trajectory in 3D and 2D projections.

    Parameters:
    - time: (N,) array of timestamps
    - ee_positions: (N, 3) array of end-effector positions
    - joint_centers: (N, 7) optional array of joint angles for additional plots
    - save_path: optional path to save the figure
    """
    # Create figure with 3D plot
    fig = plt.figure(figsize=(16, 10))

    # 3D trajectory plot
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')

    # Plot trajectory with color gradient based on time
    colors = plt.cm.viridis(np.linspace(0, 1, len(time)))

    for i in range(len(time) - 1):
        ax1.plot(ee_positions[i:i+2, 0], ee_positions[i:i+2, 1], ee_positions[i:i+2, 2],
                color=colors[i], linewidth=2)

    # Mark start and end points
    ax1.scatter(ee_positions[0, 0], ee_positions[0, 1], ee_positions[0, 2],
               c='green', s=200, marker='o', label='Start', edgecolors='black', linewidths=2)
    ax1.scatter(ee_positions[-1, 0], ee_positions[-1, 1], ee_positions[-1, 2],
               c='red', s=200, marker='X', label='End', edgecolors='black', linewidths=2)

    ax1.set_xlabel('X [m]', fontsize=12)
    ax1.set_ylabel('Y [m]', fontsize=12)
    ax1.set_zlabel('Z [m]', fontsize=12)
    ax1.set_title('End-Effector Trajectory (3D)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True)

    # Set equal aspect ratio
    x_range = [ee_positions[:, 0].min(), ee_positions[:, 0].max()]
    y_range = [ee_positions[:, 1].min(), ee_positions[:, 1].max()]
    z_range = [ee_positions[:, 2].min(), ee_positions[:, 2].max()]

    max_range = np.array([x_range[1]-x_range[0], y_range[1]-y_range[0], z_range[1]-z_range[0]]).max() / 2.0
    mid_x = np.mean(x_range)
    mid_y = np.mean(y_range)
    mid_z = np.mean(z_range)

    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_zlim(mid_z - max_range, mid_z + max_range)

    try:
        ax1.set_box_aspect([1, 1, 1])
    except:
        pass

    # 2D projections
    # XY projection
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.scatter(ee_positions[:, 0], ee_positions[:, 1], c=time, cmap='viridis', s=10)
    ax2.plot(ee_positions[:, 0], ee_positions[:, 1], 'k-', alpha=0.3, linewidth=0.5)
    ax2.scatter(ee_positions[0, 0], ee_positions[0, 1], c='green', s=100, marker='o', label='Start', edgecolors='black')
    ax2.scatter(ee_positions[-1, 0], ee_positions[-1, 1], c='red', s=100, marker='X', label='End', edgecolors='black')
    ax2.set_xlabel('X [m]')
    ax2.set_ylabel('Y [m]')
    ax2.set_title('XY Projection')
    ax2.grid(True)
    ax2.legend()
    ax2.axis('equal')

    # XZ projection
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.scatter(ee_positions[:, 0], ee_positions[:, 2], c=time, cmap='viridis', s=10)
    ax3.plot(ee_positions[:, 0], ee_positions[:, 2], 'k-', alpha=0.3, linewidth=0.5)
    ax3.scatter(ee_positions[0, 0], ee_positions[0, 2], c='green', s=100, marker='o', label='Start', edgecolors='black')
    ax3.scatter(ee_positions[-1, 0], ee_positions[-1, 2], c='red', s=100, marker='X', label='End', edgecolors='black')
    ax3.set_xlabel('X [m]')
    ax3.set_ylabel('Z [m]')
    ax3.set_title('XZ Projection')
    ax3.grid(True)
    ax3.legend()
    ax3.axis('equal')

    # YZ projection
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.scatter(ee_positions[:, 1], ee_positions[:, 2], c=time, cmap='viridis', s=10)
    ax4.plot(ee_positions[:, 1], ee_positions[:, 2], 'k-', alpha=0.3, linewidth=0.5)
    ax4.scatter(ee_positions[0, 1], ee_positions[0, 2], c='green', s=100, marker='o', label='Start', edgecolors='black')
    ax4.scatter(ee_positions[-1, 1], ee_positions[-1, 2], c='red', s=100, marker='X', label='End', edgecolors='black')
    ax4.set_xlabel('Y [m]')
    ax4.set_ylabel('Z [m]')
    ax4.set_title('YZ Projection')
    ax4.grid(True)
    ax4.legend()
    ax4.axis('equal')

    # Time series of positions
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(time, ee_positions[:, 0], label='X', linewidth=2)
    ax5.plot(time, ee_positions[:, 1], label='Y', linewidth=2)
    ax5.plot(time, ee_positions[:, 2], label='Z', linewidth=2)
    ax5.set_xlabel('Time [s]')
    ax5.set_ylabel('Position [m]')
    ax5.set_title('End-Effector Position vs Time')
    ax5.legend()
    ax5.grid(True)

    # Joint angles over time (if provided)
    if joint_centers is not None:
        ax6 = fig.add_subplot(2, 3, 6)
        for j in range(7):
            ax6.plot(time, joint_centers[:, j], label=f'Joint {j+1}', linewidth=1.5)
        ax6.set_xlabel('Time [s]')
        ax6.set_ylabel('Joint Angle [rad]')
        ax6.set_title('Joint Angles vs Time (Tube Centers)')
        ax6.legend(loc='best', ncol=2, fontsize=8)
        ax6.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")

    plt.show()


def main():
    """
    Main function to:
    1. Load STT_tube.csv
    2. Compute center of tube (average of min/max)
    3. Compute forward kinematics
    4. Plot end-effector trajectory
    """
    # Paths
    csv_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube.csv"
    urdf_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/urdf/fr3.urdf"
    save_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory.png"

    # Check if file exists
    if not os.path.exists(csv_path):
        print(f"ERROR: STT_tube.csv not found at {csv_path}")
        return

    print("=" * 80)
    print("STT Tube End-Effector Trajectory Computation (FR3 Robot)")
    print("=" * 80)

    # Step 1: Load STT tube data
    print("\n[1/3] Loading STT_tube.csv...")
    time, joint_centers, joint_mins, joint_maxs = load_stt_tube(csv_path)

    # Step 2: Compute forward kinematics using URDF (or DH as fallback)
    print("\n[2/3] Computing forward kinematics...")
    ee_positions = compute_fk_trajectory(joint_centers, urdf_path=urdf_path)

    # Step 3: Plot results
    print("\n[3/3] Plotting results...")
    plot_ee_trajectory(time, ee_positions, joint_centers, save_path)

    print("\n" + "=" * 80)
    print("Done!")
    print("=" * 80)

    # Save results to CSV
    csv_output_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory.csv"
    output_data = np.hstack([
        time.reshape(-1, 1),
        ee_positions
    ])
    header = "t,ee_x,ee_y,ee_z"
    np.savetxt(csv_output_path, output_data, delimiter=",", header=header, comments="")
    print(f"\nEnd-effector trajectory saved to: {csv_output_path}")


if __name__ == "__main__":
    main()
