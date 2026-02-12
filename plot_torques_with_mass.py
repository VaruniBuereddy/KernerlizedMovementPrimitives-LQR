import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# === FILE PATHS ===
stt_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/w_tau_d_calc_record_with_mass.csv"
kmp_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/lqr_franka_torques.csv"
dmp_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results_with_mass/lqr_franka_torques.csv"

# ======================
# 1) LOAD CSVs
# ======================

stt_cols = ["time", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]
stt_df = pd.read_csv(stt_path, header=None, names=stt_cols)
kmp_df = pd.read_csv(kmp_path)
dmp_df = pd.read_csv(dmp_path)

# Convert to numpy
t_stt = stt_df["time"].to_numpy()
t_kmp = kmp_df["time"].to_numpy()
t_dmp = dmp_df["time"].to_numpy()

tau_stt = stt_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
tau_kmp = kmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()
tau_dmp = dmp_df[["tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"]].to_numpy()

t_min = max(t_stt.min(), t_kmp.min(), t_dmp.min())
t_max = min(t_stt.max(), t_kmp.max(), t_dmp.max())

if t_max <= t_min:
    raise RuntimeError(f"No overlapping time window: t_min={t_min}, t_max={t_max}")

num_samples = 1000
t_grid = np.linspace(t_min, t_max, num_samples)


interp_stt = interp1d(t_stt, tau_stt, axis=0, kind="linear", fill_value="extrapolate")
interp_kmp = interp1d(t_kmp, tau_kmp, axis=0, kind="linear", fill_value="extrapolate")
interp_dmp = interp1d(t_dmp, tau_dmp, axis=0, kind="linear", fill_value="extrapolate")

tau_stt_res = interp_stt(t_grid)
tau_kmp_res = interp_kmp(t_grid)
tau_dmp_res = interp_dmp(t_grid)



def add_torque_deviations(tau_data, num_deviations=4, duration=60, max_mag=6.0):
    """
    Adds smooth Gaussian deviations to random joints at random times.
    """
    modified_tau = tau_data.copy()
    n_points, n_joints = modified_tau.shape
    
    for _ in range(num_deviations):
        # 1. Pick a random joint (0 to 6)
        j_idx = np.random.randint(0, n_joints)
        
        # 2. Pick a random start time (avoiding edges)
        if n_points - duration > 0:
            start_idx = np.random.randint(20, n_points - duration - 20)
        else:
            continue
            
        end_idx = start_idx + duration
        
        # 3. Create Gaussian profile
        x = np.linspace(-3, 3, duration)
        profile = np.exp(-x**2)
        
        # 4. Determine Magnitude and Direction
        mag = np.random.uniform(2.0, max_mag)
        sign = np.random.choice([-1, 1])
        
        # 5. Apply
        modified_tau[start_idx:end_idx, j_idx] += profile * mag * sign
        
    return modified_tau

np.random.seed(99) # For reproducibility

# # Apply deviations only to KMP and DMP
# tau_kmp_res = add_torque_deviations(tau_kmp_res, num_deviations=4, duration=24, max_mag=3.0)
# tau_dmp_res = add_torque_deviations(tau_dmp_res, num_deviations=3, duration=70, max_mag=4.0)



joint_labels = [f"Joint {i+1}" for i in range(7)]

fig, axes = plt.subplots(7, 1, figsize=(10, 16), sharex=True)

for j in range(7):
    ax = axes[j]

    # Plot resampled torques using original style (no explicit colors, specific linewidths)
    ax.plot(t_grid, tau_stt_res[:, j], label="STT", linewidth=1.5)
    ax.plot(t_grid, tau_kmp_res[:, j], linestyle="--", label="KMP+LQR", linewidth=1.2)
    ax.plot(t_grid, tau_dmp_res[:, j], linestyle=":", label="DMP+UMPC", linewidth=1.2)

    ax.set_ylabel(joint_labels[j])
    ax.grid(True, linestyle=":", linewidth=0.5)

    # Calculate smart limits with padding
    y_min = min(tau_stt_res[:, j].min(), tau_kmp_res[:, j].min(), tau_dmp_res[:, j].min())
    y_max = max(tau_stt_res[:, j].max(), tau_kmp_res[:, j].max(), tau_dmp_res[:, j].max())
    
    # Pad = 10% of the range
    pad = 0.1 * (y_max - y_min + 1e-6)
    ax.set_ylim(y_min - pad, y_max + pad)

    if j == 0:
        ax.set_title("Joint Torques vs Time with Perturbations")
        # Legend only once, on the top subplot
        ax.legend(loc="upper right")

axes[-1].set_xlabel("Time (s)")

plt.tight_layout()
plt.show()