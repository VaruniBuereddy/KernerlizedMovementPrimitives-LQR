import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------
nominal_path = "/home/iisc-hiro-lab-phd-2/Documents/data/w.csv"

stt_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/end_effector_stt_with_mass.csv"
kmp_path = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/lqr_franka_output.csv"
dmp_path = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results_with_mass/lqr_franka_output.csv"

# --------------------------------------------------
# LOAD TRAJECTORIES (x,y,z only)
# --------------------------------------------------
nominal = pd.read_csv(nominal_path)[['x','y','z']].to_numpy()
stt = pd.read_csv(stt_path)[['x','y','z']].to_numpy()
kmp = pd.read_csv(kmp_path)[['x','y','z']].to_numpy()
dmp = pd.read_csv(dmp_path)[['x','y','z']].to_numpy()

# --------------------------------------------------
# RESAMPLE OTHER TRAJECTORIES TO MATCH NOMINAL LENGTH
# --------------------------------------------------
def resample_to_nominal(traj, target_len):
    """Resample trajectory to have target_len points."""
    src_len = len(traj)
    t_src = np.linspace(0, 1, src_len)
    t_tgt = np.linspace(0, 1, target_len)

    f = interp1d(t_src, traj, axis=0, fill_value="extrapolate")
    return f(t_tgt)

stt = resample_to_nominal(stt, len(nominal))
kmp = resample_to_nominal(kmp, len(nominal))
dmp = resample_to_nominal(dmp, len(nominal))

# --------------------------------------------------
# ERROR FUNCTION
# --------------------------------------------------
def compute_errors(nominal, method):
    """
    Returns mean and max position error in millimeters.
    """
    diff = nominal - method
    dist = np.linalg.norm(diff, axis=1)   # Euclidean distance at each timestep
    mean_err = np.mean(dist) * 1000       # convert m → mm
    max_err = np.max(dist) * 1000
    return mean_err, max_err

# --------------------------------------------------
# COMPUTE METRICS
# --------------------------------------------------
methods = {
    "STT LfD (ours)": stt,
    "KMP+LQR": kmp,
    "DMP+UMPC": dmp
}

print("\n===== POSITION ERROR METRICS (mm) =====\n")

for name, traj in methods.items():
    mean_e, max_e = compute_errors(nominal, traj)
    print(f"{name:15s} | Mean Error: {mean_e:8.3f} mm | Max Error: {max_e:8.3f} mm")

print("\n=======================================\n")
