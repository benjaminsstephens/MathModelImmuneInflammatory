import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.animation as animation
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import gaussian

Lx, Ly = 1600, 1400
Nx, Ny = 161, 141
x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)

dy_bin = 12
bandwidth = 1.0

MARGIN = 200
Y_MIN = MARGIN
Y_MAX = Ly - MARGIN  

with open("params.txt", "r") as f:
    line = f.readline().strip()
    while line.startswith("#") or not line:
        line = f.readline().strip()
    params = line.split(",")

chi         = float(params[0])
alpha       = float(params[1])
Pe          = float(params[2])
D_ratio     = float(params[3])
n_cells     = int(params[4])
CCL21_added = params[5].strip().lower() in ("true", "1", "yes")
cell_mot    = float(params[6])

param_tag = (f"chi{chi}_alpha{alpha}_Pe{Pe}_D{D_ratio}_"
             f"cells{n_cells}_CCL21{CCL21_added}_mot{cell_mot}")

df = pd.read_csv("cell_locations.txt")
df = df.sort_values(by=["Time(s)", "CellID"])

times = np.sort(df["Time(s)"].unique())

initial_positions = df.groupby("CellID").first()
final_positions   = df.groupby("CellID").last()

dx = final_positions["x(microns)"].values - initial_positions["x(microns)"].values
dy = final_positions["y(microns)"].values - initial_positions["y(microns)"].values

angles_x = np.mod(np.arctan2(dy, dx), 2*np.pi)

sector_edges   = np.radians([0, 60, 120, 180, 240, 300, 360])
sector_centers = (sector_edges[:-1] + sector_edges[1:]) / 2
counts, _      = np.histogram(angles_x, bins=sector_edges)
counts         = counts / counts.sum() if counts.sum() > 0 else counts

sector_centers = np.append(sector_centers, sector_centers[0])
counts         = np.append(counts, counts[0])

fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={'projection': 'polar'})
ax.tick_params(labelsize=8)

ax.set_theta_zero_location("E")
ax.set_theta_direction(1)

ax.plot(sector_centers, counts, 'k-', linewidth=2)
ax.set_ylim(0, max(0.6, counts.max() if counts.size else 0.6))
ax.set_title("Polar histogram", fontsize=12)

deg_ticks = [0, 60, 120, 180, 240, 300]
display_positions = [(d + 90) % 360 for d in deg_ticks]  

ax.set_thetagrids(
    angles=display_positions,
    labels=[fr"${d}^\circ$" for d in deg_ticks]
)

plt.tight_layout()
plt.savefig(f"Polar_Histogram_{param_tag}.png", dpi=300, bbox_inches='tight')
plt.show()

mean_dx = float(np.mean(dx))
mean_dy = float(np.mean(dy))
r = np.hypot(mean_dx, mean_dy)
theta_deg = np.degrees(np.arctan2(mean_dx, mean_dy))  
print(f"First moment of displacement (r, θ): r = {r:.3e}, θ = {theta_deg:.2f}°")

grid_y = np.linspace(0, Ly, 100)
first_time_cells = len(df[df["Time(s)"] == times[0]]["y(microns)"])
density_matrix = np.zeros((len(times), len(grid_y)))

for i, t in enumerate(times):
    y_positions = df[df["Time(s)"] == t]["y(microns)"].values
    if len(y_positions) > 1:
        kde = gaussian_kde(y_positions, bw_method=bandwidth * len(y_positions)**(-1/5))
        density_vals = kde(grid_y) * first_time_cells
        density_matrix[i, :] = density_vals
    else:
        density_matrix[i, :] = 0

fig, (cbar_ax, ax) = plt.subplots(
    nrows=2, figsize=(5, 6),  
    gridspec_kw={"height_ratios": [1, 20]}, dpi=300
)
pcm = ax.pcolormesh(grid_y, times, density_matrix,
                    shading='auto', cmap='magma',
                    norm=mcolors.Normalize(0, np.max(density_matrix) if np.max(density_matrix) > 0 else 1))
ax.set_xlim(Y_MIN, Y_MAX)
ax.set_xlabel('y $(\\mu m)$')
ax.set_ylabel('Time (s)')
ax.set_ylim(3600, 5400)
ax.set_yticks(np.linspace(3600, 5400, 7))
ax.set_xticks(np.arange(200, 1201, 200))
cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal', location='top')
cbar.set_label('Density $(cells/\\mu m)$', fontsize=12)
plt.tight_layout(pad=1.0)
plt.savefig(f"density_matrix_contour_{param_tag}.png", dpi=300, bbox_inches='tight')
plt.show()

y0, y1 = 0, Ly
Dy = np.arange(y0, y1 + dy_bin, dy_bin)

def get_band_index(pos, boundaries):
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= pos < boundaries[i+1]:
            return i
    return None

df['Band'] = df['y(microns)'].apply(get_band_index, boundaries=Dy)

initial_cells = df[df['Time(s)'] == times[0]]['CellID'].nunique()
flux_over_time = {t: {i: 0 for i in range(len(Dy))} for t in range(len(times)-1)}
cell_count_over_time = {}

for t in range(len(times)-1):
    in_bin = (df['Time(s)'] >= times[t]) & (df['Time(s)'] < times[t+1])
    cell_count_over_time[t] = df[in_bin]['CellID'].nunique()


for cell_id in df['CellID'].unique():
    cell_data = df[df['CellID'] == cell_id].sort_values(by='Time(s)')
    for i in range(1, len(cell_data)):
        prev_time, curr_time = cell_data.iloc[i-1]['Time(s)'], cell_data.iloc[i]['Time(s)']
        prev_band, curr_band = cell_data.iloc[i-1]['Band'], cell_data.iloc[i]['Band']
        if prev_band is not None and curr_band is not None and prev_band != curr_band:
            for t in range(len(times)-1):
                if times[t] <= prev_time < times[t+1]:
                    if curr_band < prev_band:
                        flux_over_time[t][curr_band+1] -= 1
                    else:
                        flux_over_time[t][prev_band+1] += 1
                    break

for t in range(len(times)-1):
    norm = initial_cells / cell_count_over_time[t] if cell_count_over_time[t] > 0 else 1
    for i in range(len(Dy)):
        flux_over_time[t][i] *= norm

flux_matrix = np.zeros((len(times)-1, len(Dy)))
for t in range(len(times)-1):
    for i in range(len(Dy)):
        flux_matrix[t, i] = flux_over_time[t][i]

delta_t = times[1] - times[0] if len(times) > 1 else 1.0
flux_matrix = np.clip(flux_matrix, -5, 5) / delta_t

def plot_flux(matrix, fname, smooth=False, vlim=None):  
    if vlim is None:
        vlim = 1e-3 if smooth else 1e-1  

    fig, (cbar_ax, ax) = plt.subplots(
        nrows=2, figsize=(5, 6),  
        gridspec_kw={"height_ratios": [1, 20]}, dpi=300
    )
    cmap = plt.get_cmap('seismic')

    pcm = ax.pcolormesh(
        Dy, times[:-1], matrix,
        cmap=cmap, shading='nearest',
        norm=mcolors.Normalize(-vlim, vlim)  
    )
    ax.set_xlabel('y ($\\mu m$)')
    ax.set_ylabel('Time (s)')
    ax.set_xlim(Y_MIN, Y_MAX)
    ax.set_xticks(np.arange(200, 1200+1, 200))
    ax.set_ylim(3600, 5400)
    ax.set_yticks(np.linspace(3600, 5400, 7))

    cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal', location='top')
    cbar.set_label('Flux $(cells/s)$', fontsize=12)
    formatter = mticker.ScalarFormatter()
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    cbar.ax.xaxis.set_major_formatter(formatter)

    cbar.set_ticks(np.linspace(-vlim, vlim, 5))

    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.show()

plot_flux(flux_matrix, f"Cell_Flux_Contour_{param_tag}.png", smooth=False, vlim=1e-1)  
bandwidth = 5
flux_matrix_smooth = gaussian_filter(flux_matrix.astype(float), sigma=bandwidth)
flux_matrix_smooth /= np.sum(gaussian(int(6*bandwidth), bandwidth))
plot_flux(flux_matrix_smooth, f"Cell_Flux_Contour_5_{param_tag}.png", smooth=True, vlim=1e-3)  

neg_count_raw = int(np.sum(flux_matrix < 0))
pos_count_raw = int(np.sum(flux_matrix > 0))
ratio_raw = np.divide(
    pos_count_raw, neg_count_raw, out=np.full((), np.inf), where=(neg_count_raw != 0)
)
print(f"[raw] ratio (pos/neg) = {ratio_raw:.6g}")

neg_count_smooth = int(np.sum(flux_matrix_smooth < 0))
pos_count_smooth = int(np.sum(flux_matrix_smooth > 0))
ratio_smooth = np.divide(
    pos_count_smooth, neg_count_smooth, out=np.full((), np.inf), where=(neg_count_smooth != 0)
)
print(f"[smooth] ratio (pos/neg) = {ratio_smooth:.6g}")


import re

ccl19_path = "CCL19_all.txt"
ccl21_path = "CCL21_all.txt"

header_re = re.compile(rb"#\s*step=(\d+),")

def build_step_offset_map(path):
    offsets = {}
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            m = header_re.match(line)
            if m:
                step = int(m.group(1))
                offsets[step] = pos
    return offsets

offsets_19 = build_step_offset_map(ccl19_path)
offsets_21 = build_step_offset_map(ccl21_path)

def read_block_at_step(path, step, Nx, Ny, dtype=float):
    if step not in offsets_19 if "19" in path else step not in offsets_21:
        offsets_map = offsets_19 if "19" in path else offsets_21
        keys = [k for k in offsets_map.keys() if k <= step]
        if not keys:
            raise ValueError(f"No saved block found for step {step} in {path}")
        step = max(keys)

    offsets_map = offsets_19 if "19" in path else offsets_21
    start = offsets_map[step]

    arr = np.zeros((Nx, Ny), dtype=dtype)
    with open(path, "rb") as f:
        f.seek(start)
        _ = f.readline()
        for i in range(Nx):
            line = f.readline()
            if not line or line.startswith(b"#"):
                raise ValueError(f"Unexpected file format around step {step} in {path}")
            arr[i, :] = np.fromstring(line.decode("utf-8").strip(), sep=" ")
    return arr

bg_vmin, bg_vmax = 0.0, 10.0

Writer = animation.FFMpegWriter
writer = Writer(fps=30, metadata=dict(artist='Ben'), bitrate=2000)

sim_dt = 0.1

saved_steps = sorted(set(offsets_19.keys()) & set(offsets_21.keys()))

import bisect
def step_from_time(t_seconds: float) -> int:
    n = int(round(float(t_seconds) / sim_dt))
    if n in saved_steps:
        return n
    i = bisect.bisect_left(saved_steps, n)
    if i == 0:
        return saved_steps[0]
    if i == len(saved_steps):
        return saved_steps[-1]
    return saved_steps[i] if (saved_steps[i] - n) <= (n - saved_steps[i-1]) else saved_steps[i-1]


base = 6.0  
fig_w = base * (Lx / Ly) if Ly != 0 else base
fig_h = base
fig_anim, ax_anim = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

ax_anim.set_aspect('equal', adjustable='box')
try:
    ax_anim.set_box_aspect(Ly / Lx)
except Exception:
    pass

def draw_frame(i):
    ax_anim.clear()

    ax_anim.set_aspect('equal', adjustable='box')
    try:
        ax_anim.set_box_aspect(Ly / Lx)
    except Exception:
        pass
    ax_anim.set_xlim(0, Lx)
    ax_anim.set_ylim(0, Ly)
    ax_anim.set_xlabel("x (µm)")
    ax_anim.set_ylabel("y (µm)")
    ax_anim.set_xticks(np.arange(0, Lx + 1, 200))
    ax_anim.set_yticks(np.arange(0, Ly + 1, 200))

    t = times[i]
    frame = df[df["Time(s)"] == t]
    
    step_idx = step_from_time(t)
    
    c19 = read_block_at_step(ccl19_path, step_idx, Nx, Ny)
    c21 = read_block_at_step(ccl21_path, step_idx, Nx, Ny)
    ctot = c19 + c21


    ax_anim.pcolormesh(x, y, ctot.T, shading='auto', vmin=bg_vmin, vmax=bg_vmax)

    if "bound" in frame.columns:
        unbound = frame[frame["bound"] == 0]
        bound   = frame[frame["bound"] == 1]
        ax_anim.scatter(unbound["x(microns)"], unbound["y(microns)"],
                        s=15, c="red", edgecolors='k', linewidth=0.2, alpha=0.9, label="unbound")
        ax_anim.scatter(bound["x(microns)"], bound["y(microns)"],
                        s=15, c="green", edgecolors='k', linewidth=0.2, alpha=0.9, label="bound")
        ax_anim.legend(loc="upper right", fontsize=8, frameon=True)
    else:
        ax_anim.scatter(frame["x(microns)"], frame["y(microns)"], s=10, c="blue", alpha=0.7)

    ax_anim.set_title(f"Time(s) = {t:.1f} s")


ani = animation.FuncAnimation(fig_anim, draw_frame, frames=len(times), blit=False)
ani.save(f"cell_trajectories_{param_tag}.mp4", writer=writer)

polar_data = np.column_stack([np.degrees(sector_centers), counts])
np.savetxt(f"polar_histogram_data_{param_tag}.txt", polar_data,
           header="SectorCenter_deg Counts (0° is +y direction shown at plot right)", fmt="%.6f")

density_out = np.column_stack([times, density_matrix])
header_density = "Time(s) " + " ".join([f"y={gy:.1f}" for gy in grid_y])
np.savetxt(f"density_matrix_data_{param_tag}.txt", density_out,
           header=header_density, fmt="%.6f")

flux_out = np.column_stack([times[:-1], flux_matrix])
header_flux = "Time(s) " + " ".join([f"y={d:.1f}" for d in Dy])
np.savetxt(f"flux_matrix_data_{param_tag}.txt", flux_out,
           header=header_flux, fmt="%.6f")

flux_smooth_out = np.column_stack([times[:-1], flux_matrix_smooth])
header_flux_smooth = "Time(s) " + " ".join([f"y={d:.1f}" for d in Dy])
np.savetxt(f"flux_matrix_smooth_data_{param_tag}.txt", flux_smooth_out,
           header=header_flux_smooth, fmt="%.6f")

