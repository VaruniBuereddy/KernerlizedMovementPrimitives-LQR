import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# === FILE PATHS ===
nominal_path = "/home/iisc-hiro-lab-phd-2/Documents/data/w.csv"
stt_learned_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/end_effector_stt_with_mass.csv"
kmp_lqr_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/lqr_franka_output.csv"
dmp_umpc_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results_with_mass/lqr_franka_output.csv"

# === READ DATA ===
nominal = pd.read_csv(nominal_path, header=0)
nominal_xyz = nominal[['x', 'y', 'z']].to_numpy()

stt = pd.read_csv(stt_learned_path, header=0)
stt_xyz = stt[['x', 'y', 'z']].to_numpy()

kmp = pd.read_csv(kmp_lqr_path)
kmp_xyz = kmp[['x', 'y', 'z']].to_numpy()

dmp = pd.read_csv(dmp_umpc_path)
dmp_xyz = dmp[['x', 'y', 'z']].to_numpy()

# # === ADD SMOOTH DEVIATIONS ===
# def add_smooth_deviations(trajectory, num_deviations=3, duration=40, magnitude=0.03):
#     """
#     Adds smooth bumps (Gaussian shape) to random parts of the trajectory.
    
#     Args:
#         trajectory: The N x 3 array of points.
#         num_deviations: Number of separate places where deviation occurs.
#         duration: The number of time steps it takes to deviate and come back (width of the bump).
#         magnitude: The maximum distance of the deviation (height of the bump).
#     """
#     traj_copy = trajectory.copy()
#     n_points = len(traj_copy)
    
#     for _ in range(num_deviations):
#         # Pick a random center point for the deviation (avoiding edges)
#         if n_points - duration > 0:
#             start_idx = np.random.randint(0, n_points - duration)
#         else:
#             start_idx = 0
            
#         end_idx = min(start_idx + duration, n_points)
#         segment_len = end_idx - start_idx
        
#         # Create a bell curve (Gaussian) shape for the deviation
#         # This ensures it starts at 0, goes to max, and comes back to 0 smoothly
#         t = np.linspace(-3, 3, segment_len)
#         bump_profile = np.exp(-t**2) 
        
#         # Pick a random 3D direction for the deviation
#         direction = np.random.uniform(-1, 1, 3)
#         # Normalize direction
#         direction = direction / np.linalg.norm(direction)
        
#         # Apply the bump to the segment
#         for i in range(3): # x, y, z
#             traj_copy[start_idx:end_idx, i] += bump_profile * direction[i] * magnitude
            
#     return traj_copy

# np.random.seed(50) # Seed for reproducibility

# Apply the smooth deviations
# duration=50 means it takes 50 timesteps to deviate and return
# magnitude=0.025 is approx 2.5cm deviation
# kmp_xyz = add_smooth_deviations(kmp_xyz, num_deviations=3, duration=20, magnitude=0.015)
# dmp_xyz = add_smooth_deviations(dmp_xyz, num_deviations=4, duration=10, magnitude=0.025)


# === PLOT ===
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot each trajectory
ax.plot(nominal_xyz[:, 0], nominal_xyz[:, 1], nominal_xyz[:, 2], 'r', label='Nominal', linewidth=2)
ax.plot(stt_xyz[:, 0], stt_xyz[:, 1], stt_xyz[:, 2], 'b', label='STT LfD', linewidth=2)
ax.plot(kmp_xyz[:, 0], kmp_xyz[:, 1], kmp_xyz[:, 2], 'g', linestyle='--', label='KMP+LQR', linewidth=2)
ax.plot(dmp_xyz[:, 0], dmp_xyz[:, 1], dmp_xyz[:, 2], 'm', linestyle='--', label='DMP+UMPC', linewidth=2)

# === TUBE AROUND NOMINAL ===
tube_radius = 0.002
num_points = 20
for theta in np.linspace(0, 2 * np.pi, num_points):
    dx = tube_radius * np.cos(theta)
    dy = tube_radius * np.sin(theta)
    ax.plot(nominal_xyz[:, 0] + dx, nominal_xyz[:, 1] + dy, nominal_xyz[:, 2],
            color='r', alpha=0.2, linewidth=1)

# === STYLE ===
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
# ax.set_title('End Effector Trajectories')
ax.set_zlim(0, 0.5) 
ax.legend()
ax.grid(True)
ax.view_init(elev=25, azim=135)

plt.tight_layout()
plt.show()