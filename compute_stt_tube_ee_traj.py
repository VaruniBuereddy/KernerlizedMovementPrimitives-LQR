#!/usr/bin/env python3
"""
Read STT_tube.csv, compute FK using Pinocchio, and save end-effector trajectory.
"""

import numpy as np
import pandas as pd
import pinocchio as pin
import os


def load_stt_tube(csv_path):
    """Load STT_tube.csv with joint min/max values."""
    data = pd.read_csv(csv_path, header=None).values

    time = data[:, 0]
    joint_mins = np.zeros((len(time), 7))
    joint_maxs = np.zeros((len(time), 7))
    joint_centers = np.zeros((len(time), 7))

    for j in range(7):
        col_min = 1 + 2*j
        col_max = 1 + 2*j + 1
        joint_mins[:, j] = data[:, col_min]
        joint_maxs[:, j] = data[:, col_max]
        joint_centers[:, j] = (joint_mins[:, j] + joint_maxs[:, j]) / 2.0

    print(f"Loaded STT_tube.csv: {len(time)} timesteps")
    print(f"Time range: [{time[0]:.3f}, {time[-1]:.3f}] s")

    return time, joint_centers


def compute_ee_trajectory(urdf_path, joint_trajectory):
    """Compute end-effector trajectory using Pinocchio FK."""
    # Load robot model
    print(f"Loading URDF: {urdf_path}")
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    # Find end-effector frame
    ee_frame_name = 'fr3_link8'
    if model.existFrame(ee_frame_name):
        ee_frame_id = model.getFrameId(ee_frame_name)
    else:
        ee_frame_id = len(model.frames) - 1

    print(f"Using frame: {model.frames[ee_frame_id].name}")
    print(f"Computing FK for {len(joint_trajectory)} timesteps...")

    # Compute FK for each timestep
    ee_positions = np.zeros((len(joint_trajectory), 3))

    for i, q in enumerate(joint_trajectory):
        # Pad to match model.nq (includes gripper joints)
        q_full = np.zeros(model.nq)
        q_full[:7] = q

        # Compute FK
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)

        # Get EE position
        T = data.oMf[ee_frame_id].homogeneous
        ee_positions[i] = T[:3, 3]

        if i % 50 == 0:
            print(f"  Processed {i}/{len(joint_trajectory)}")

    print("FK computation complete!")
    print(f"EE position range:")
    print(f"  X: [{ee_positions[:, 0].min():.4f}, {ee_positions[:, 0].max():.4f}] m")
    print(f"  Y: [{ee_positions[:, 1].min():.4f}, {ee_positions[:, 1].max():.4f}] m")
    print(f"  Z: [{ee_positions[:, 2].min():.4f}, {ee_positions[:, 2].max():.4f}] m")

    return ee_positions


def main():
    # Paths
    csv_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube.csv"
    urdf_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/urdf/fr3.urdf"
    output_csv = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory.csv"

    print("=" * 80)
    print("Computing STT Tube End-Effector Trajectory with Pinocchio")
    print("=" * 80)

    # Load joint angles
    print("\n[1/3] Loading STT_tube.csv...")
    time, joint_centers = load_stt_tube(csv_path)

    # Compute FK
    print("\n[2/3] Computing forward kinematics...")
    ee_positions = compute_ee_trajectory(urdf_path, joint_centers)

    # Save CSV
    print("\n[3/3] Saving results...")
    data_csv = np.hstack([
        time.reshape(-1, 1),
        ee_positions
    ])
    header = "t,ee_x,ee_y,ee_z"
    np.savetxt(output_csv, data_csv, delimiter=",", header=header, comments="")

    print(f"\n✓ Saved to: {output_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()
