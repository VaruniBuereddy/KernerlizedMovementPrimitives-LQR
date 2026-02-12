import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------
nominal_path = "/home/iisc-hiro-lab-phd-2/Documents/data/w.csv"

# With perturbation
stt_wp = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/end_effector_stt_with_mass.csv"
kmp_wp = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results_with_mass/lqr_franka_output.csv"
dmp_wp = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results_with_mass/lqr_franka_output.csv"

# Without perturbation
stt_np = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/end_effector_stt.csv"
kmp_np = "/home/iisc-hiro-lab-phd-2/Documents/KMP/W_results/lqr_franka_output.csv"
dmp_np = "/home/iisc-hiro-lab-phd-2/Documents/DMP_LfD/W_results/lqr_franka_output.csv"

# --------------------------------------------------
# READ DATA
# --------------------------------------------------
nominal_xyz = pd.read_csv(nominal_path)[['x','y','z']].to_numpy()

stt_np_xyz = pd.read_csv(stt_np)[['x','y','z']].to_numpy()
kmp_np_xyz = pd.read_csv(kmp_np)[['x','y','z']].to_numpy()
dmp_np_xyz = pd.read_csv(dmp_np)[['x','y','z']].to_numpy()

stt_wp_xyz = pd.read_csv(stt_wp)[['x','y','z']].to_numpy()
kmp_wp_xyz = pd.read_csv(kmp_wp)[['x','y','z']].to_numpy()
dmp_wp_xyz = pd.read_csv(dmp_wp)[['x','y','z']].to_numpy()

# --------------------------------------------------
# FUNCTION: draw nominal tube
# --------------------------------------------------
def draw_tube(ax, xyz, radius=0.02, n=20):
    for theta in np.linspace(0, 2*np.pi, n):
        dx = radius * np.cos(theta)
        dy = radius * np.sin(theta)
        ax.plot(xyz[:,0] + dx, xyz[:,1] + dy, xyz[:,2],
                color='r', alpha=0.15, linewidth=0.8)


from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def draw_smooth_tube(ax, xyz, radius=0.02, n_circle=20):
    """
    Draws a smooth 3D tube around a 3D trajectory.
    
    Args:
        ax: 3D axis
        xyz: (N,3) trajectory
        radius: tube radius
        n_circle: number of points around cross-section
    """

    # Compute tangent vectors
    tangents = np.gradient(xyz, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]

    # Build normal vectors for tube cross-sections
    normals = np.zeros_like(tangents)
    binormals = np.zeros_like(tangents)

    # Choose arbitrary normal for first point
    arbitrary = np.array([1, 0, 0])
    if np.allclose(tangents[0], arbitrary):
        arbitrary = np.array([0, 1, 0])

    normals[0] = np.cross(tangents[0], arbitrary)
    normals[0] /= np.linalg.norm(normals[0])

    # Compute normals by parallel transport
    for i in range(1, len(xyz)):
        proj = np.dot(normals[i-1], tangents[i]) * tangents[i]
        normals[i] = normals[i-1] - proj
        normals[i] /= np.linalg.norm(normals[i])

    binormals = np.cross(tangents, normals)

    # Create tube mesh
    tube_vertices = []
    thetas = np.linspace(0, 2*np.pi, n_circle)

    for i in range(len(xyz)):
        circle = (xyz[i]
                  + radius * np.cos(thetas)[:, None] * normals[i]
                  + radius * np.sin(thetas)[:, None] * binormals[i])
        tube_vertices.append(circle)

    # Create surface faces
    faces = []
    for i in range(len(xyz) - 1):
        for j in range(n_circle - 1):
            p1 = tube_vertices[i][j]
            p2 = tube_vertices[i][j+1]
            p3 = tube_vertices[i+1][j+1]
            p4 = tube_vertices[i+1][j]
            faces.append([p1, p2, p3, p4])

    # Add tube as Poly3DCollection
    tube = Poly3DCollection(faces, alpha=0.15, edgecolor='none', facecolor='red')
    ax.add_collection3d(tube)

# --------------------------------------------------
# FIGURE WITH 2 SUBPLOTS
# --------------------------------------------------
fig = plt.figure(figsize=(14, 6))

# === Subplot 1: NO perturbation ===
ax1 = fig.add_subplot(1, 2, 1, projection='3d')

ln_nom, = ax1.plot(nominal_xyz[:,0], nominal_xyz[:,1], nominal_xyz[:,2],
                   'r--', linewidth=2, label="Nominal Ref.")
ln_stt, = ax1.plot(stt_np_xyz[:,0], stt_np_xyz[:,1], stt_np_xyz[:,2],
                   'b', linewidth=2, label="STT LfD (ours)")
ln_kmp, = ax1.plot(kmp_np_xyz[:,0], kmp_np_xyz[:,1], kmp_np_xyz[:,2],
                   'g--', linewidth=2, label="KMP+LQR")
ln_dmp, = ax1.plot(dmp_np_xyz[:,0], dmp_np_xyz[:,1], dmp_np_xyz[:,2],
                   'm--', linewidth=2, label="DMP+UMPC")

# draw_tube(ax1, nominal_xyz)
draw_smooth_tube(ax1, nominal_xyz, radius=0.01)


# ax1.set_title(r"\textbf{Nominal Execution}", fontsize=14)
ax1.set_title("Nominal Execution", fontsize=30, fontweight='bold')
ax1.set_xlabel("x (m)")
ax1.set_ylabel("y (m)")
ax1.set_zlabel("z (m)")
ax1.set_zlim(0, 0.5)
ax1.view_init(elev=25, azim=135)
ax1.grid(True)

# === Subplot 2: WITH perturbation ===
ax2 = fig.add_subplot(1, 2, 2, projection='3d')

ax2.plot(nominal_xyz[:,0], nominal_xyz[:,1], nominal_xyz[:,2], 'r--', linewidth=2)
ax2.plot(stt_wp_xyz[:,0], stt_wp_xyz[:,1], stt_wp_xyz[:,2], 'b', linewidth=2)
ax2.plot(kmp_wp_xyz[:,0], kmp_wp_xyz[:,1], kmp_wp_xyz[:,2], 'g--', linewidth=2)
ax2.plot(dmp_wp_xyz[:,0], dmp_wp_xyz[:,1], dmp_wp_xyz[:,2], 'm--', linewidth=2)

# draw_tube(ax2, nominal_xyz)
draw_smooth_tube(ax2, nominal_xyz, radius=0.01)


# ax2.set_title(r"\textbf{Perturbation (Added Mass)}", fontsize=14)
ax2.set_title("Perturbation (Added Mass)", fontsize=30, fontweight='bold')

ax2.set_xlabel("x (m)")
ax2.set_ylabel("y (m)")
ax2.set_zlabel("z (m)")
ax2.set_zlim(0, 0.5)
ax2.view_init(elev=25, azim=135)
ax2.grid(True)

# --------------------------------------------------
# COMMON VERTICAL LEGEND (shifted down to avoid plots)
# --------------------------------------------------
handles = [ln_nom, ln_kmp, ln_dmp, ln_stt,]
labels  = ["Nominal Ref.", "KMP+LQR", "DMP+UMPC", "STT LfD (ours)"]

fig.legend(handles, labels,
           loc="center",
           bbox_to_anchor=(0.5, 0.20),   # <--- SHIFTED DOWN
           frameon=False,
           fontsize=20,
           ncol=1)

plt.tight_layout()
plt.show()
