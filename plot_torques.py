# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.interpolate import interp1d

# # === FILE PATHS ===
# stt_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/w_tau_d_stt.csv"
# kmp_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/lqr_franka_torques.csv"
# dmp_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/lqr_franka_torques.csv"


# # STT: no header, format:
# # t, tau1, tau2, tau3, tau4, tau5, tau6, tau7
# stt_cols = ["time", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]
# stt_df = pd.read_csv(stt_path, header=None, names=stt_cols)

# # KMP & DMP: have headers already matching (time,tau1,...,tau7)
# kmp_df = pd.read_csv(kmp_path)
# dmp_df = pd.read_csv(dmp_path)

# # Convert to numpy
# t_stt = stt_df["time"].to_numpy()
# t_kmp = kmp_df["time"].to_numpy()
# t_dmp = dmp_df["time"].to_numpy()

# tau_stt = stt_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
# tau_kmp = kmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
# tau_dmp = dmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()

# # Use only the overlapping time region among all three methods
# t_min = max(t_stt.min(), t_kmp.min(), t_dmp.min())
# t_max = min(t_stt.max(), t_kmp.max(), t_dmp.max())

# # Safety check (in case trajectories don't overlap)
# if t_max <= t_min:
#     raise RuntimeError(f"No overlapping time window: t_min={t_min}, t_max={t_max}")

# # 1000 samples uniformly over overlapping time
# num_samples = 1000
# t_grid = np.linspace(t_min, t_max, num_samples)

# # We interpolate *each joint* across time.
# # tau_* have shape (N, 7). We interpolate along axis=0 (time), for each joint.
# interp_stt = interp1d(t_stt, tau_stt, axis=0, kind="linear", fill_value="extrapolate")
# interp_kmp = interp1d(t_kmp, tau_kmp, axis=0, kind="linear", fill_value="extrapolate")
# interp_dmp = interp1d(t_dmp, tau_dmp, axis=0, kind="linear", fill_value="extrapolate")

# tau_stt_res = interp_stt(t_grid)  # shape: (1000, 7)
# tau_kmp_res = interp_kmp(t_grid)
# tau_dmp_res = interp_dmp(t_grid)

# # If you want *fewer* than 1000 points later, you can downsample here, e.g.:
# # step = 2
# # t_grid = t_grid[::step]
# # tau_stt_res = tau_stt_res[::step]
# # tau_kmp_res = tau_kmp_res[::step]
# # tau_dmp_res = tau_dmp_res[::step]

# # ======================
# # 4) PLOT 7 JOINTS (SUBPLOTS)
# # ======================

# joint_labels = [f"Joint {i+1}" for i in range(7)]

# fig, axes = plt.subplots(7, 1, figsize=(10, 16), sharex=True)

# for j in range(7):
#     ax = axes[j]

#     # Plot resampled torques
#     ax.plot(t_grid, tau_stt_res[:, j], label="STT", linewidth=1.5)
#     ax.plot(t_grid, tau_kmp_res[:, j], linestyle="--", label="KMP+LQR", linewidth=1.2)
#     ax.plot(t_grid, tau_dmp_res[:, j], linestyle=":", label="DMP+UMPC", linewidth=1.2)

#     ax.set_ylabel(joint_labels[j])
#     ax.grid(True, linestyle=":", linewidth=0.5)

#     # Optionally, keep same y-limits across controllers for this joint
#     y_min = min(tau_stt_res[:, j].min(), tau_kmp_res[:, j].min(), tau_dmp_res[:, j].min())
#     y_max = max(tau_stt_res[:, j].max(), tau_kmp_res[:, j].max(), tau_dmp_res[:, j].max())
#     pad = 0.1 * (y_max - y_min + 1e-6)
#     ax.set_ylim(y_min - pad, y_max + pad)

#     if j == 0:
#         ax.set_title("Joint Torques vs Time")

#     # Put legend only once, on the top subplot or last subplot:
#     if j == 0:
#         ax.legend(loc="upper right")

# axes[-1].set_xlabel("Time (s)")

# plt.tight_layout()
# plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ==========================================
# === MANUAL Y-AXIS LIMITS CONFIGURATION ===
# ==========================================
# Replace 'None' with (min, max) values for specific joints.
# Example: 0: (-50, 50),
# If left as None, the plot will auto-scale based on the data.

MANUAL_Y_LIMITS = {
    0: (-4,4),   # Joint 1 Limits (e.g., (-80, 80))
    1: (-3,3),   # Joint 2 Limits
    2: (-0.75, 0.75),   # Joint 3 Limits
    3: (-4, 4),   # Joint 4 Limits
    4: (-1,5),   # Joint 5 Limits
    5: (-0.5, 2),   # Joint 6 Limits
    6: (0, 10)    # Joint 7 Limits
}

# === FILE PATHS ===
stt_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/w_tau_d_stt.csv"
kmp_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/lqr_franka_torques.csv"
dmp_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/lqr_franka_torques.csv"

# ======================
# 1) LOAD CSVs
# ======================

# STT: no header
stt_cols = ["time", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]
stt_df = pd.read_csv(stt_path, header=None, names=stt_cols)

# KMP & DMP: have headers
kmp_df = pd.read_csv(kmp_path)
dmp_df = pd.read_csv(dmp_path)

# Convert to numpy
t_stt = stt_df["time"].to_numpy()
t_kmp = kmp_df["time"].to_numpy()
t_dmp = dmp_df["time"].to_numpy()

tau_stt = stt_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
tau_kmp = kmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
tau_dmp = dmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()

# ======================
# 2) BUILD COMMON TIME GRID
# ======================

t_min = max(t_stt.min(), t_kmp.min(), t_dmp.min())
t_max = min(t_stt.max(), t_kmp.max(), t_dmp.max())

if t_max <= t_min:
    raise RuntimeError(f"No overlapping time window: t_min={t_min}, t_max={t_max}")

num_samples = 1000
t_grid = np.linspace(t_min, t_max, num_samples)

# ======================
# 3) RESAMPLE
# ======================

interp_stt = interp1d(t_stt, tau_stt, axis=0, kind="linear", fill_value="extrapolate")
interp_kmp = interp1d(t_kmp, tau_kmp, axis=0, kind="linear", fill_value="extrapolate")
interp_dmp = interp1d(t_dmp, tau_dmp, axis=0, kind="linear", fill_value="extrapolate")

tau_stt_res = interp_stt(t_grid)
tau_kmp_res = interp_kmp(t_grid)
tau_dmp_res = interp_dmp(t_grid)

# ======================
# 4) PLOT
# ======================

joint_labels = [f"Joint {i+1}" for i in range(7)]

fig, axes = plt.subplots(7, 1, figsize=(10, 16), sharex=True)

for j in range(7):
    ax = axes[j]

    # Plot resampled torques
    ax.plot(t_grid, tau_stt_res[:, j], label="STT", linewidth=1.5)
    ax.plot(t_grid, tau_kmp_res[:, j], linestyle="--", label="KMP+LQR", linewidth=1.2)
    ax.plot(t_grid, tau_dmp_res[:, j], linestyle=":", label="DMP+UMPC", linewidth=1.2)

    ax.set_ylabel(joint_labels[j])
    ax.grid(True, linestyle=":", linewidth=0.5)

    # === APPLY LIMITS ===
    # Check if a manual limit is set for this joint
    if MANUAL_Y_LIMITS[j] is not None:
        ax.set_ylim(MANUAL_Y_LIMITS[j])
    else:
        # Default auto-scaling with padding if no manual limit is provided
        y_min = min(tau_stt_res[:, j].min(), tau_kmp_res[:, j].min(), tau_dmp_res[:, j].min())
        y_max = max(tau_stt_res[:, j].max(), tau_kmp_res[:, j].max(), tau_dmp_res[:, j].max())
        pad = 0.1 * (y_max - y_min + 1e-6)
        ax.set_ylim(y_min - pad, y_max + pad)

    if j == 0:
        ax.set_title("Joint Torques vs Time")
        ax.legend(loc="upper right")

axes[-1].set_xlabel("Time (s)")

plt.tight_layout()
plt.show()