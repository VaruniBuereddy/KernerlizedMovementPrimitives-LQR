#!/usr/bin/env python3
"""
Adjust STT tube trajectory to start at same z as STT trajectory.
"""

import numpy as np
import pandas as pd


def main():
    # Paths
    stt_path = "/home/iisc-hiro-lab-phd-2/Documents/STT_outputs/plots/end_effector_stt.csv"
    stt_tube_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory.csv"
    output_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/STT_tube_ee_trajectory_adjusted.csv"

    # Load trajectories
    df_stt = pd.read_csv(stt_path)
    df_tube = pd.read_csv(stt_tube_path)

    # Get starting z values
    z_stt_start = df_stt['z'].values[0]
    z_tube_start = df_tube['ee_z'].values[0]

    # Calculate z offset
    z_offset = z_stt_start - z_tube_start

    print(f"STT starting z: {z_stt_start:.6f} m")
    print(f"STT Tube starting z: {z_tube_start:.6f} m")
    print(f"Z offset to apply: {z_offset:.6f} m")

    # Apply z offset
    df_tube_adjusted = df_tube.copy()
    df_tube_adjusted['ee_z'] = df_tube['ee_z'] + z_offset

    # Verify
    print(f"\nAdjusted STT Tube starting z: {df_tube_adjusted['ee_z'].values[0]:.6f} m")
    print(f"Adjusted STT Tube ending z: {df_tube_adjusted['ee_z'].values[-1]:.6f} m")
    print(f"Z range: [{df_tube_adjusted['ee_z'].min():.4f}, {df_tube_adjusted['ee_z'].max():.4f}] m")

    # Save adjusted trajectory
    df_tube_adjusted.to_csv(output_path, index=False)
    print(f"\n✓ Saved adjusted trajectory to: {output_path}")


if __name__ == "__main__":
    main()
