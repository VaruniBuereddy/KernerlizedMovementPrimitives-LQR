import numpy as np
from scipy.linalg import block_diag, expm
from initialize_KMP import *
import matplotlib.pyplot as plt
import  os

def squared_exponential_kernel(X1, X2, sigma_f=1.0, l=0.05):
    """
    Squared-Exponential (RBF) kernel between X1 and X2.
    X1: (N1, d)
    X2: (N2, d)
    returns (N1, N2)
    """
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    dists = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2)
    K = sigma_f**2 * np.exp(-0.5 / l**2 * dists)
    return K

def kmp_predict(Mu_ref, Sigma_ref, X_train, X_query, kmp_params):
    """
    Kernelized Movement Primitives (KMP) prediction.
    
    Parameters
    ----------
    Mu_ref : (T, D_out) mean trajectory from GMR
    Sigma_ref : (T, D_out, D_out) covariance trajectory from GMR
    X_train : (T, d) training input (e.g., time)
    X_query : (M, d) query input (e.g., new times)
    kmp_params : dict with keys ['sigma_f', 'l', 'lambda1', 'lambda2']
    
    Returns
    -------
    mu_star : (M, D_out) predicted mean
    Sigma_star : (M, D_out, D_out) predicted covariance
    """
    sigma_f = kmp_params.get("sigma_f", 1.0)
    l = kmp_params.get("l", 0.05)
    lambda1 = kmp_params.get("lambda1", 1e-4)
    lambda2 = kmp_params.get("lambda2", 1e-3)
    
    T, D_out = Mu_ref.shape
    M = X_query.shape[0]

    # 1) Flatten trajectory
    mu_flat = Mu_ref.flatten()  # shape (T*D_out,)
    Sigma_block = block_diag(*[Sigma_ref[t] for t in range(T)])  # shape (T*D_out, T*D_out)

    # 2) Construct block kernel K (T*D_out x T*D_out)
    K_blocks = np.zeros((T*D_out, T*D_out))
    for i in range(T):
        for j in range(T):
            K_ij = squared_exponential_kernel(X_train[i:i+1], X_train[j:j+1], sigma_f, l) * np.eye(D_out)
            K_blocks[i*D_out:(i+1)*D_out, j*D_out:(j+1)*D_out] = K_ij

    # 3) Construct k_star and k_star_star for queries
    k_star = np.zeros((M*D_out, T*D_out))
    k_star_star = np.zeros((M*D_out, M*D_out))
    for i in range(M):
        for j in range(T):
            k_ij = squared_exponential_kernel(X_query[i:i+1], X_train[j:j+1], sigma_f, l) * np.eye(D_out)
            k_star[i*D_out:(i+1)*D_out, j*D_out:(j+1)*D_out] = k_ij
        k_star_star[i*D_out:(i+1)*D_out, i*D_out:(i+1)*D_out] = sigma_f**2 * np.eye(D_out)

    # 4) Mean prediction
    mu_star_flat = k_star @ np.linalg.solve(K_blocks + lambda1 * Sigma_block, mu_flat)

    # 5) Covariance prediction
    Sigma_star_flat = k_star_star - k_star @ np.linalg.solve(K_blocks + lambda2 * Sigma_block, k_star.T)

    # 6) Reshape to (M, D_out) and (M, D_out, D_out)
    mu_star = mu_star_flat.reshape(M, D_out)
    Sigma_star = np.zeros((M, D_out, D_out))
    for i in range(M):
        Sigma_star[i] = Sigma_star_flat[i*D_out:(i+1)*D_out, i*D_out:(i+1)*D_out]

    return mu_star, Sigma_star

def plot_kmp_results(t_train, Mu_ref, Sigma_ref, t_query, mu_star, Sigma_star, n_states):
    fig, axs = plt.subplots(n_states, 1, figsize=(10, 3*n_states), sharex=True)

    for i in range(n_states):
        # Reference mean + variance
        ref_mean = Mu_ref[:, i]
        ref_std = np.sqrt(Sigma_ref[:, i, i])

        # KMP mean + variance
        pred_mean = mu_star[:, i]
        pred_std = np.sqrt(Sigma_star[:, i, i])

        # Plot reference trajectory
        axs[i].plot(t_train, ref_mean, "b-", label="GMR reference mean")
        axs[i].fill_between(
            t_train, ref_mean - 2*ref_std, ref_mean + 2*ref_std,
            color="b", alpha=0.2, label="Ref ±2σ" if i == 0 else None
        )

        # Plot KMP prediction
        axs[i].plot(t_query, pred_mean, "r--", label="KMP prediction mean")
        axs[i].fill_between(
            t_query, pred_mean - 2*pred_std, pred_mean + 2*pred_std,
            color="r", alpha=0.2, label="KMP ±2σ" if i == 0 else None
        )

        axs[i].set_ylabel(f"pos[{i}]")
        axs[i].grid(True)

    axs[-1].set_xlabel("time [s]")
    axs[0].legend()
    plt.tight_layout()
    plt.show()

def auto_kmp_hyperparams(df, Sigma_ref, factor_l=3.0, sigma_f_scale=1.0):
    # median spacing in training timestamps
    t_train = df["t"].values
    dt_med = np.median(np.diff(t_train))
    l = factor_l * dt_med
    # set sigma_f to match scale of Mu_ref variance (roughly)
    ref_diag = np.array([np.diag(Sigma_ref[t]) for t in range(Sigma_ref.shape[0])])  # (T, D)
    # typical variance magnitude across output dims
    var_mean = np.mean(ref_diag)
    # set sigma_f relative to this
    sigma_f = max(1e-6, np.sqrt(sigma_f_scale * var_mean))
    return l, sigma_f


def compute_QR_from_kmp(Sigma_star, R_scale=1e-2, w_vel=0.3, eps=1e-6):
    """
    Sigma_star: (T, 6, 6) over [pos(3), vel(3)]
    Returns Q_list (T x 6x6), R_list (T x 3x3) for double integrator on 3 pos dims.
    """
    T, n, _ = Sigma_star.shape
    assert n == 6, "Expected 6D output [pos(3), vel(3)]"

    Q_list, R_list = [], []
    for t in range(T):
        S = Sigma_star[t]
        # regularize & invert
        S = 0.5*(S + S.T) + eps*np.eye(6)
        S_inv = np.linalg.inv(S)

        # Optional: downweight velocity block inside Q
        # Extract blocks to scale velocities
        Q_pospos = S_inv[:3, :3]
        Q_posvel = S_inv[:3, 3:]
        Q_velpos = S_inv[3:, :3]
        Q_velvel = S_inv[3:, 3:] * w_vel

        Q_t = np.block([
            [Q_pospos, Q_posvel],
            [Q_velpos, Q_velvel]
        ])
        # symmetrize
        Q_t = 0.5*(Q_t + Q_t.T)
        Q_list.append(Q_t)

        # R corresponds to inputs (accelerations) of size 3
        R_t = R_scale * np.eye(3)
        R_list.append(R_t)
    return Q_list, R_list


def discretize_double_integrator(dt):
    """
    3D double integrator:
    state = [x y z xdot ydot zdot]
    control = [xddot yddot zddot]
    """
    I = np.eye(3)
    Z = np.zeros((3, 3))

    Ad = np.block([
        [I, dt * I],
        [Z, I]
    ])

    Bd = np.block([
        [0.5 * dt**2 * I],
        [dt * I]
    ])

    return Ad, Bd


def solve_time_varying_lqr(Ad, Bd, Q_list, R_list):
    T = len(Q_list)
    N = Ad.shape[0]
    M = Bd.shape[1]
    P_list = [np.zeros((N, N)) for _ in range(T + 1)]
    K_list = [np.zeros((M, N)) for _ in range(T)]
    P_list[T] = Q_list[-1].copy()

    for t in range(T - 1, -1, -1):
        Q = Q_list[t]
        R = R_list[t]
        P_next = P_list[t + 1]
        S = R + Bd.T @ P_next @ Bd
        eps = 1e-9
        S = 0.5 * (S + S.T) + eps * np.eye(M)
        K_t = np.linalg.solve(S, Bd.T @ P_next @ Ad)
        K_list[t] = K_t

        P_t = Q + Ad.T @ P_next @ (Ad - Bd @ K_t)
        P_list[t] = 0.5 * (P_t + P_t.T)  # symmetrize

    return K_list, P_list

def simulate_closed_loop(Ad, Bd, K_list, xi0, xi_hat_seq, u_ff_seq=None):
    T = len(K_list)
    N = Ad.shape[0]
    M = Bd.shape[1]
    assert xi_hat_seq.shape[0] >= T, "Need at least T reference states"

    xi = xi0.copy()
    xi_traj = np.zeros((T + 1, N))
    u_traj = np.zeros((T, M))
    xi_traj[0] = xi

    for t in range(T):
        xi_hat = xi_hat_seq[t]
        Kt = K_list[t]
        u_fb = Kt @ (xi_hat - xi)
        u_ff = u_ff_seq[t] if (u_ff_seq is not None) else  np.zeros(M)
        u = u_ff + u_fb
        xi = Ad @ xi + Bd @ u
        xi_traj[t+1] = xi
    
        u_traj[t] = u
    return xi_traj, u_traj

def load_multiple_demos(demo_dir, num_demos, ee_cols=(8,9,10)):
    import glob, os
    demo_files = sorted(glob.glob(os.path.join(demo_dir, "demo_*.csv")))
    demo_files = demo_files[:num_demos]

    demo_dfs = []
    for f in demo_files:
        df = load_and_compute_velocities(f, ee_cols)
        demo_dfs.append(df)

    return demo_dfs


def dtw_align_demos(demo_dfs, ref_idx=0):
    from dtw import dtw
    from scipy.spatial.distance import cdist
    import pandas as pd
    import numpy as np

    ref = demo_dfs[ref_idx]
    t_ref = ref["t"].values

    # 👉 DTW on POSITION ONLY (important!)
    Y_ref = ref.iloc[:, 1:4].values

    aligned_dfs = []

    for df in demo_dfs:
        Y = df.iloc[:, 1:4].values

        D = cdist(Y, Y_ref, metric="euclidean")
        alignment = dtw(D)

        # aligned_full = df.iloc[alignment.index1].values

        # aligned_df = pd.DataFrame(
        #     np.column_stack([t_ref, aligned_full[:, 1:]]),
        #     columns=df.columns
        # )
        # Build aligned demo with SAME length as reference
        aligned_vals = np.zeros_like(ref.values)

        for i_ref, i_demo in zip(alignment.index2, alignment.index1):
            aligned_vals[i_ref] = df.iloc[i_demo].values

        aligned_df = pd.DataFrame(aligned_vals, columns=ref.columns)


        aligned_dfs.append(aligned_df)

    return aligned_dfs


def run_controller(xi0=None):
    import numpy as np
    import pandas as pd
    import os
    import matplotlib.pyplot as plt

    # --------------------------------------------------
    # 1) Load demos
    # --------------------------------------------------
    demo_dir = "/home/iisc-hiro-lab-phd-2/Documents/KMP/demonstrations"
    num_demos = 15
    demo_dfs = load_multiple_demos(demo_dir, num_demos)

    print(f"DEBUG: Loaded {len(demo_dfs)} demonstrations")
    for i, df in enumerate(demo_dfs):
        pos = df[["s1", "s2", "s3"]].values
        print(f"  Demo {i}: shape={df.shape}, duration={df['t'].max() - df['t'].min():.3f}s")
        print(f"    BEFORE DTW - Position range: X=[{pos[:, 0].min():.4f}, {pos[:, 0].max():.4f}], "
              f"Y=[{pos[:, 1].min():.4f}, {pos[:, 1].max():.4f}], "
              f"Z=[{pos[:, 2].min():.4f}, {pos[:, 2].max():.4f}]")

    # --------------------------------------------------
    # 2) DTW alignment (position only)
    # --------------------------------------------------
    aligned_demos = dtw_align_demos(demo_dfs)
    print(f"\nDEBUG: DTW alignment complete, all demos aligned to {len(aligned_demos[0])} timesteps")
    print("DEBUG: AFTER DTW alignment - Position ranges:")
    for i, df in enumerate(aligned_demos):
        pos = df[["s1", "s2", "s3"]].values
        print(f"  Demo {i}: X=[{pos[:, 0].min():.4f}, {pos[:, 0].max():.4f}], "
              f"Y=[{pos[:, 1].min():.4f}, {pos[:, 1].max():.4f}], "
              f"Z=[{pos[:, 2].min():.4f}, {pos[:, 2].max():.4f}]")

    df_ref = aligned_demos[0]
    t_ref = df_ref["t"].values.astype(float)
    dt_ref = np.median(np.diff(t_ref))

    print("Loaded demo, timesteps:", len(t_ref), "dt:", dt_ref)

    # --------------------------------------------------
    # 3) Position = columns s1, s2, s3 (NOT the last 3 which are velocities!)
    # --------------------------------------------------
    pos_cols = ["s1", "s2", "s3"]  # Position columns
    vel_cols = ["s1_dot", "s2_dot", "s3_dot"]  # Velocity columns

    # --------------------------------------------------
    # 4) Recompute velocities AFTER DTW (with smoothing to avoid spikes)
    # --------------------------------------------------
    from scipy.ndimage import gaussian_filter1d

    print("\nDEBUG: Recomputing velocities after DTW alignment...")
    for df in aligned_demos:
        for c in pos_cols:
            # Option 1: Smooth positions first, then compute gradient
            pos_smoothed = gaussian_filter1d(df[c].values, sigma=2)
            df[f"{c}_dot"] = np.gradient(pos_smoothed, dt_ref)

            # Option 2 (commented): Use finite differences with smoothing
            # vel_raw = np.gradient(df[c].values, dt_ref)
            # df[f"{c}_dot"] = gaussian_filter1d(vel_raw, sigma=3)

    # --------------------------------------------------
    # 4b) Statistical summary of aligned demonstrations
    # --------------------------------------------------
    print("\nDEBUG: Statistical Summary of Aligned Demonstrations:")
    print("=" * 80)
    for i, df in enumerate(aligned_demos):
        pos = df[pos_cols].values
        vel = np.array([df[f"{c}_dot"].values for c in pos_cols]).T

        print(f"\nDemo {i}:")
        print(f"  Position range: X=[{pos[:, 0].min():.4f}, {pos[:, 0].max():.4f}], "
              f"Y=[{pos[:, 1].min():.4f}, {pos[:, 1].max():.4f}], "
              f"Z=[{pos[:, 2].min():.4f}, {pos[:, 2].max():.4f}]")
        print(f"  Velocity range: Vx=[{vel[:, 0].min():.4f}, {vel[:, 0].max():.4f}], "
              f"Vy=[{vel[:, 1].min():.4f}, {vel[:, 1].max():.4f}], "
              f"Vz=[{vel[:, 2].min():.4f}, {vel[:, 2].max():.4f}]")
        print(f"  Velocity mean: Vx={vel[:, 0].mean():.4f}, Vy={vel[:, 1].mean():.4f}, Vz={vel[:, 2].mean():.4f}")

        # Check for any NaN or Inf values
        if np.any(np.isnan(pos)) or np.any(np.isinf(pos)):
            print(f"  ⚠️  WARNING: Demo {i} contains NaN or Inf in positions!")
        if np.any(np.isnan(vel)) or np.any(np.isinf(vel)):
            print(f"  ⚠️  WARNING: Demo {i} contains NaN or Inf in velocities!")

    print("=" * 80)

    # --------------------------------------------------
    # 5) Prepare data for GMM: [t, x, x_dot]
    # --------------------------------------------------
    data_list = []
    for i, df in enumerate(aligned_demos):
        t = df["t"].values.reshape(-1, 1)
        x = df[pos_cols].values
        x_dot = df[vel_cols].values
        demo_data = np.hstack([t, x, x_dot])
        data_list.append(demo_data)
        print(f"DEBUG: Demo {i} GMM data shape: {demo_data.shape}")

    data_sklearn = np.vstack(data_list)

    # --------------------------------------------------
    # 6) Fit GMM
    # --------------------------------------------------
    nbStates = 10
    print(f"DEBUG: Stacked data for GMM: {data_sklearn.shape} (should be {len(aligned_demos)*len(aligned_demos[0])} x 7)")
    print("Fitting GMM with", nbStates, "components on data shape:", data_sklearn.shape)
    gmm = fit_gmm(data_sklearn, n_components=nbStates)
    print("Fitted GMM with", nbStates, "components on data shape:", data_sklearn.shape)

    # --------------------------------------------------
    # 7) GMR → reference mean & covariance
    # --------------------------------------------------
    print("Computing GMR reference trajectory...")
    Mu_ref, Sigma_ref = compute_reference_trajectory(
        gmm,
        time_query=t_ref,
        in_idx=[0],             # time
        out_idx=None            # [x, x_dot]
    )
    # Mu_ref: (T, 6)
    # Sigma_ref: (T, 6, 6)
    print("GMR reference trajectory shape:", Mu_ref.shape, Sigma_ref.shape)
    # --------------------------------------------------
    # 8) KMP (SUBSAMPLED for speed)
    # --------------------------------------------------
    N_kmp = 150
    idx = np.linspace(0, len(t_ref) - 1, N_kmp).astype(int)

    X_train = t_ref[idx].reshape(-1, 1)
    Mu_train = Mu_ref[idx]
    Sigma_train = Sigma_ref[idx]

    print(f"DEBUG: KMP training points: {N_kmp}, X_train shape: {X_train.shape}")
    print(f"DEBUG: Mu_train shape: {Mu_train.shape}, Sigma_train shape: {Sigma_train.shape}")

    X_query = np.linspace(
        t_ref.min(), t_ref.max(), len(t_ref)
    ).reshape(-1, 1)

    dt_query = np.median(np.diff(X_query.squeeze()))

    print(f"DEBUG: X_query shape: {X_query.shape}, dt_query: {dt_query:.6f}")

    kmp_params = {
        "sigma_f": 0.1,
        "l": 0.1,
        "lambda1": 1e-4,
        "lambda2": 1e-3
    }

    mu_star, Sigma_star = kmp_predict(
        Mu_train, Sigma_train, X_train, X_query, kmp_params
    )
    print("KMP prediction shape:", mu_star.shape, Sigma_star.shape)

    # --------------------------------------------------
    # 9) LQR tracking
    # --------------------------------------------------
    pos_ref = mu_star[:, :3]
    vel_ref = mu_star[:, 3:]
    acc_ref = np.gradient(vel_ref, axis=0) / dt_query

    print(f"DEBUG: Reference trajectories - pos_ref: {pos_ref.shape}, vel_ref: {vel_ref.shape}, acc_ref: {acc_ref.shape}")

    Ad, Bd = discretize_double_integrator(dt=dt_query)
    print(f"DEBUG: Discretized system - Ad: {Ad.shape}, Bd: {Bd.shape}, dt: {dt_query:.6f}")

    Q_list, R_list = compute_QR_from_kmp(Sigma_star)
    print(f"DEBUG: Q_list length: {len(Q_list)}, R_list length: {len(R_list)}")

    K_list, _ = solve_time_varying_lqr(Ad, Bd, Q_list, R_list)
    print(f"DEBUG: LQR gains computed, K_list length: {len(K_list)}")

    xi_hat_seq = np.hstack([pos_ref, vel_ref])
    print(f"DEBUG: Reference state sequence: {xi_hat_seq.shape}")

    if xi0 is None:
        xi0 = xi_hat_seq[0]
        print(f"DEBUG: Initial state xi0: {xi0}")

    xi_traj, u_traj = simulate_closed_loop(
        Ad, Bd, K_list, xi0, xi_hat_seq, u_ff_seq=acc_ref
    )
    print("Simulated closed-loop trajectory shape:", xi_traj.shape, "Control trajectory shape:", u_traj.shape)

    # --------------------------------------------------
    # 10) Save trajectory CSV
    # --------------------------------------------------
    save_dir = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results"
    os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.join(save_dir, "lqr_kmp_trajectory.csv")

    # DEBUG: Print shapes before hstack
    T = xi_hat_seq.shape[0]
    print(f"DEBUG: T={T}, xi_hat_seq.shape={xi_hat_seq.shape}, xi_traj.shape={xi_traj.shape}")
    print(f"DEBUG: pos_ref.shape={pos_ref.shape}, vel_ref.shape={vel_ref.shape}, acc_ref.shape={acc_ref.shape}")

    # Create time vectors
    # t_ref_new: for reference trajectory (T timesteps)
    # t_act: for actual simulated trajectory (T+1 timesteps)
    t_min, t_max = t_ref.min(), t_ref.max()
    t_ref_new = np.linspace(t_min, t_max, T)
    t_act = np.linspace(t_min, t_max, T + 1)

    print(f"DEBUG: t_ref_new.shape={t_ref_new.shape}, t_act.shape={t_act.shape}")

    # Save REFERENCE trajectory (not simulated) to match dimensions
    # All reference quantities have T timesteps
    data_csv = np.hstack([
        t_ref_new.reshape(-1, 1),   # (T, 1)
        pos_ref,                    # (T, 3)
        vel_ref,                    # (T, 3)
        acc_ref                     # (T, 3)
    ])

    header = "t,x,y,z,xdot,ydot,zdot,xddot,yddot,zddot"
    np.savetxt(csv_path, data_csv, delimiter=",", header=header, comments="")

    print(f"DEBUG: Saved CSV shape: {data_csv.shape}")
    print(f"Saved trajectory CSV to {csv_path}")
    print(f"DEBUG: CSV contains reference trajectory with {data_csv.shape[0]} timesteps")

    # --------------------------------------------------
    # 11) Plot EE trajectory
    # --------------------------------------------------
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot 2-3 demonstration trajectories for visual inspection
    num_demos_to_plot = min(3, len(aligned_demos))
    colors = ['cyan', 'magenta', 'yellow', 'orange', 'purple']

    print(f"DEBUG: Plotting {num_demos_to_plot} demonstrations for visual inspection")
    for i in range(num_demos_to_plot):
        demo_pos = aligned_demos[i][pos_cols].values
        print(f"DEBUG: Demo {i} position range - X:[{demo_pos[:, 0].min():.4f}, {demo_pos[:, 0].max():.4f}], "
              f"Y:[{demo_pos[:, 1].min():.4f}, {demo_pos[:, 1].max():.4f}], "
              f"Z:[{demo_pos[:, 2].min():.4f}, {demo_pos[:, 2].max():.4f}]")
        ax.plot(
            demo_pos[:, 0], demo_pos[:, 1], demo_pos[:, 2],
            color=colors[i], alpha=0.3, linewidth=1.5,
            label=f"Demo {i+1}"
        )

    # Plot KMP reference trajectory
    ax.plot(
        xi_hat_seq[:, 0], xi_hat_seq[:, 1], xi_hat_seq[:, 2],
        "k--", linewidth=2.5, label="Reference (KMP)", alpha=0.8
    )

    # Plot executed trajectory
    ax.plot(
        xi_traj[:, 0], xi_traj[:, 1], xi_traj[:, 2],
        "r", linewidth=2, label="Executed (LQR)"
    )

    # Mark start and end points
    ax.scatter(xi_hat_seq[0, 0], xi_hat_seq[0, 1], xi_hat_seq[0, 2],
               c='green', s=100, marker='o', label='Start')
    ax.scatter(xi_hat_seq[-1, 0], xi_hat_seq[-1, 1], xi_hat_seq[-1, 2],
               c='red', s=100, marker='X', label='End')

    ax.set_title("End-Effector Trajectory Comparison")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")

    # Set equal aspect ratio for all axes
    # Get the range of each axis
    all_pos = np.vstack([aligned_demos[i][pos_cols].values for i in range(num_demos_to_plot)])
    x_range = [all_pos[:, 0].min(), all_pos[:, 0].max()]
    y_range = [all_pos[:, 1].min(), all_pos[:, 1].max()]
    z_range = [all_pos[:, 2].min(), all_pos[:, 2].max()]

    print(f"\nDEBUG: Plot axis ranges:")
    print(f"  X: [{x_range[0]:.4f}, {x_range[1]:.4f}] (span: {x_range[1]-x_range[0]:.4f})")
    print(f"  Y: [{y_range[0]:.4f}, {y_range[1]:.4f}] (span: {y_range[1]-y_range[0]:.4f})")
    print(f"  Z: [{z_range[0]:.4f}, {z_range[1]:.4f}] (span: {z_range[1]-z_range[0]:.4f})")

    # Calculate the maximum range
    max_range = np.array([x_range[1]-x_range[0], y_range[1]-y_range[0], z_range[1]-z_range[0]]).max() / 2.0
    print(f"  Max range for equal aspect: {max_range:.4f}")

    # Set the plot limits to have equal aspect ratio
    mid_x = np.mean(x_range)
    mid_y = np.mean(y_range)
    mid_z = np.mean(z_range)

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    # Try to set equal aspect ratio (note: this may not work in all matplotlib versions)
    try:
        ax.set_box_aspect([1,1,1])
    except:
        pass

    ax.legend(loc='best')
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 11b) Plot 2D projections of demonstrations for detailed inspection
    # --------------------------------------------------
    fig2, axs2 = plt.subplots(1, 3, figsize=(15, 5))

    for i in range(num_demos_to_plot):
        demo_pos = aligned_demos[i][pos_cols].values

        # XY projection
        axs2[0].plot(demo_pos[:, 0], demo_pos[:, 1],
                     color=colors[i], alpha=0.5, label=f"Demo {i+1}")
        # XZ projection
        axs2[1].plot(demo_pos[:, 0], demo_pos[:, 2],
                     color=colors[i], alpha=0.5, label=f"Demo {i+1}")
        # YZ projection
        axs2[2].plot(demo_pos[:, 1], demo_pos[:, 2],
                     color=colors[i], alpha=0.5, label=f"Demo {i+1}")

    # Plot reference trajectory on all projections
    axs2[0].plot(xi_hat_seq[:, 0], xi_hat_seq[:, 1], 'k--', linewidth=2, label='KMP Ref')
    axs2[1].plot(xi_hat_seq[:, 0], xi_hat_seq[:, 2], 'k--', linewidth=2, label='KMP Ref')
    axs2[2].plot(xi_hat_seq[:, 1], xi_hat_seq[:, 2], 'k--', linewidth=2, label='KMP Ref')

    # Labels and formatting
    axs2[0].set_xlabel("X [m]"); axs2[0].set_ylabel("Y [m]")
    axs2[0].set_title("XY Projection"); axs2[0].grid(True); axs2[0].legend()

    axs2[1].set_xlabel("X [m]"); axs2[1].set_ylabel("Z [m]")
    axs2[1].set_title("XZ Projection"); axs2[1].grid(True); axs2[1].legend()

    axs2[2].set_xlabel("Y [m]"); axs2[2].set_ylabel("Z [m]")
    axs2[2].set_title("YZ Projection"); axs2[2].grid(True); axs2[2].legend()

    fig2.suptitle("Demonstration Trajectories - 2D Projections")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 12) Tracking error
    # --------------------------------------------------
    # xi_traj has T+1 timesteps, xi_hat_seq has T timesteps
    # Compare at the first T timesteps
    err = xi_traj[:-1, :3] - xi_hat_seq[:, :3]

    print(f"DEBUG: Error shape after alignment: {err.shape}")

    fig, axs = plt.subplots(3, 1, sharex=True)
    for i, lbl in enumerate(["x", "y", "z"]):
        axs[i].plot(t_ref_new, err[:, i])
        axs[i].set_ylabel(f"e_{lbl}")
        axs[i].grid(True)

    axs[-1].set_xlabel("Time [s]")
    fig.suptitle("End-Effector Tracking Error")
    plt.show()

    return u_traj




if __name__ == "__main__":

    u_traj = run_controller()
    # np.save("u_traj.npy", u_traj)
    print("Control trajectory shape:", u_traj.shape)