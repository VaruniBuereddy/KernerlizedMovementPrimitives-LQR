import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D



NOMINAL_PATH = "/home/iisc-hiro-lab-phd-2/Documents/data/w.csv"
STT_PATH     = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/end_effector_stt.csv"
KMP_PATH     = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/lqr_franka_output.csv"
DMP_PATH     = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results_with_mass/lqr_franka_output.csv"

FILTERED_CORNERS_OUT = "/home/iisc-hiro-lab-phd-2/Documents/KMP/filtered_corners.csv"
CORNER_TIMES_OUT     = "/home/iisc-hiro-lab-phd-2/Documents/KMP/corner_times.csv"

DIST_THRESHOLD = 0.02   # min distance between corners (meters)
CORNER_ANGLE_THRESHOLD = 45  # sharper corner detection


print("=== Loading CSVs ===")

nominal = pd.read_csv(NOMINAL_PATH)
stt     = pd.read_csv(STT_PATH)
kmp     = pd.read_csv(KMP_PATH)
dmp     = pd.read_csv(DMP_PATH)

nominal_xyz = nominal[['x','y','z']].to_numpy()
stt_xyz     = stt[['x','y','z']].to_numpy()
kmp_xyz     = kmp[['x','y','z']].to_numpy()
dmp_xyz     = dmp[['x','y','z']].to_numpy()

print(f"Nominal samples: {len(nominal_xyz)}")
print(f"STT samples:     {len(stt_xyz)}")
print(f"KMP samples:     {len(kmp_xyz)}")
print(f"DMP samples:     {len(dmp_xyz)}")



print("\n=== Detecting corners in nominal trajectory ===")

v1 = nominal_xyz[2:] - nominal_xyz[1:-1]
v2 = nominal_xyz[1:-1] - nominal_xyz[:-2]

norms = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
norms[norms == 0] = 1e-9

angles = np.arccos(np.sum(v1 * v2, axis=1) / norms)
angles_deg = np.degrees(angles)

corner_indices = np.where(angles_deg > CORNER_ANGLE_THRESHOLD)[0] + 1

print(f"Detected {len(corner_indices)} raw corners")
print("Corner indices:", corner_indices.tolist())


print("\n=== Filtering corner points (removing nearby duplicates) ===")

filtered_indices = [corner_indices[0]]

for idx in corner_indices[1:]:
    if np.linalg.norm(nominal_xyz[idx] - nominal_xyz[filtered_indices[-1]]) > DIST_THRESHOLD:
        filtered_indices.append(idx)

filtered_indices = np.array(filtered_indices)
filtered_corners = nominal_xyz[filtered_indices]

print(f"After filtering: {len(filtered_corners)} corners remain")
for i, p in enumerate(filtered_corners):
    print(f"Corner {i}: {p}")

# Save filtered corners
pd.DataFrame(filtered_corners, columns=["x","y","z"]).to_csv(FILTERED_CORNERS_OUT, index=False)
print(f"Saved filtered corners → {FILTERED_CORNERS_OUT}")


print("\n=== Computing time-of-arrival at each corner ===")

stt_time = stt.iloc[:,0].to_numpy()
kmp_time = kmp['time'].to_numpy()
dmp_time = dmp['time'].to_numpy()

corner_results = []

for i, C in enumerate(filtered_corners):
    print(f"\n--- Corner {i} at {C} ---")

    dist_stt = np.linalg.norm(stt_xyz - C, axis=1)
    dist_kmp = np.linalg.norm(kmp_xyz - C, axis=1)
    dist_dmp = np.linalg.norm(dmp_xyz - C, axis=1)

    idx_stt = np.argmin(dist_stt)
    idx_kmp = np.argmin(dist_kmp)
    idx_dmp = np.argmin(dist_dmp)

    print(f"Closest STT index={idx_stt}, time={stt_time[idx_stt]:.4f}, dist={dist_stt[idx_stt]:.4f}")
    print(f"Closest KMP index={idx_kmp}, time={kmp_time[idx_kmp]:.4f}, dist={dist_kmp[idx_kmp]:.4f}")
    print(f"Closest DMP index={idx_dmp}, time={dmp_time[idx_dmp]:.4f}, dist={dist_dmp[idx_dmp]:.4f}")

    corner_results.append([
        i,
        stt_time[idx_stt],
        kmp_time[idx_kmp],
        dmp_time[idx_dmp]
    ])

corner_df = pd.DataFrame(corner_results, columns=["corner_id","t_STT","t_KMP","t_DMP"])
corner_df.to_csv(CORNER_TIMES_OUT, index=False)
print(f"\nSaved corner times → {CORNER_TIMES_OUT}")


print("\n=== Plotting Trajectories + Corners ===")

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot trajectories
ax.plot(nominal_xyz[:,0], nominal_xyz[:,1], nominal_xyz[:,2], 'r', lw=2, label='Nominal')
ax.plot(stt_xyz[:,0],     stt_xyz[:,1],     stt_xyz[:,2], 'b', lw=2, label='STT')
ax.plot(kmp_xyz[:,0],     kmp_xyz[:,1],     kmp_xyz[:,2], 'g--', lw=2, label='KMP+LQR')
ax.plot(dmp_xyz[:,0],     dmp_xyz[:,1],     dmp_xyz[:,2], 'm--', lw=2, label='DMP+UMPC')

# Plot corners
ax.scatter(filtered_corners[:,0],
           filtered_corners[:,1],
           filtered_corners[:,2],
           s=70, color='k', marker='o', label='Corners')

for i, p in enumerate(filtered_corners):
    ax.text(p[0], p[1], p[2], f"C{i}", color="k")

# Style
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_zlim(0, 0.5)
ax.set_title("End Effector Trajectories + Detected Corners")
ax.legend()
ax.grid(True)
ax.view_init(elev=30, azim=140)
plt.tight_layout()
plt.show()
