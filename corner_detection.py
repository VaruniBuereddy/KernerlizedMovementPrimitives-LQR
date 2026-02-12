import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# === FILE PATHS ===
nominal_path = "/home/iisc-hiro-lab-phd-2/Documents/data/w.csv"
stt_learned_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/end_effector_stt.csv"
kmp_lqr_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/lqr_franka_output.csv"
dmp_umpc_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/lqr_franka_output.csv"

# === READ DATA ===
nominal = pd.read_csv(nominal_path)
nominal_xyz = nominal[['x', 'y', 'z']].to_numpy()

stt = pd.read_csv(stt_learned_path)
stt_xyz = stt[['x', 'y', 'z']].to_numpy()

kmp = pd.read_csv(kmp_lqr_path)
kmp_xyz = kmp[['x', 'y', 'z']].to_numpy()

dmp = pd.read_csv(dmp_umpc_path)
dmp_xyz = dmp[['x', 'y', 'z']].to_numpy()

# ============================================================
# === CORNER DETECTION (Nominal W trajectory) ===============
# ============================================================
v1 = nominal_xyz[1:-1] - nominal_xyz[:-2]
v2 = nominal_xyz[2:] - nominal_xyz[1:-1]

v1_norm = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-9)
v2_norm = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + 1e-9)

dot = np.sum(v1_norm * v2_norm, axis=1)
dot = np.clip(dot, -1.0, 1.0)
angles = np.arccos(dot)

corner_threshold = np.deg2rad(30)  # adjust threshold if needed
corner_indices = np.where(angles > corner_threshold)[0] + 1

corner_points = nominal_xyz[corner_indices]
min_dist = 0.02  # 2 cm, adjust based on resolution
filtered_indices = [corner_indices[0]]

for idx in corner_indices[1:]:
    prev_idx = filtered_indices[-1]
    dist = np.linalg.norm(nominal_xyz[idx] - nominal_xyz[prev_idx])
    if dist > min_dist:
        filtered_indices.append(idx)

filtered_indices = np.array(filtered_indices)
filtered_corners = nominal_xyz[filtered_indices]
np.savetxt("filtered_corners.csv", filtered_corners,
           delimiter=",", header="x,y,z", comments="")

print("Detected corner indices:", corner_indices)
print("Corner points:\n", corner_points)

# ============================================================
# === 3D PLOT ================================================
# ============================================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot trajectories
ax.plot(nominal_xyz[:, 0], nominal_xyz[:, 1], nominal_xyz[:, 2], 'r', label='Nominal', linewidth=2)
ax.plot(stt_xyz[:, 0], stt_xyz[:, 1], stt_xyz[:, 2], 'b', label='STT Learned', linewidth=2)
ax.plot(kmp_xyz[:, 0], kmp_xyz[:, 1], kmp_xyz[:, 2], 'g', linestyle='--', label='KMP+LQR', linewidth=2)
ax.plot(dmp_xyz[:, 0], dmp_xyz[:, 1], dmp_xyz[:, 2], 'm', linestyle='--', label='DMP+UMPC', linewidth=2)

# --- Draw tube (optional) ---
tube_radius = 0.002
for theta in np.linspace(0, 2 * np.pi, 20):
    dx = tube_radius * np.cos(theta)
    dy = tube_radius * np.sin(theta)
    ax.plot(nominal_xyz[:, 0] + dx, nominal_xyz[:, 1] + dy, nominal_xyz[:, 2],
            color='r', alpha=0.2, linewidth=1)

# ============================================================
# === VISUALIZE CORNERS ON THE NOMINAL TRAJECTORY ============
# ============================================================
ax.scatter(
    corner_points[:, 0],
    corner_points[:, 1],
    corner_points[:, 2],
    color='black', s=50, marker='o', label='Detected Corners'
)

# Optionally label them:
for i, idx in enumerate(corner_indices):
    x, y, z = nominal_xyz[idx]
    ax.text(x, y, z, f"C{i}", color='black')

# === STYLE ===
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('End Effector Trajectories + Detected Corners')
ax.set_zlim(0, 0.5)
ax.legend()
ax.grid(True)
ax.view_init(elev=25, azim=135)

plt.tight_layout()
plt.show()
