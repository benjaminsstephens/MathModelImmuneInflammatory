from sklearn.neighbors import KernelDensity
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import gaussian_kde
import matplotlib.colors as mcolors
import matplotlib.animation as animation
import pandas as pd


Lx, Ly = 1400, 1600 #Size of domain (X,Y)
Nx, Ny = 141, 161 #Number grid points (X,Y)      
dx, dy = Lx/(Nx-1), Ly/(Ny-1) #Distance between grid points

D1 = 200.0              # Diffusivity CCL19
D2 = 100.0              # Diffusivity CCL21
d = 1.3e-6              # Degradation rate CCL19/CCL21
dt = 0.1                # Time step
T_total = 5400          # total run (intialising and results)
T_record = 1800         # recording
Nt_total = int(T_total/dt)
Nt_record = int(T_record/dt)

print("\nDo cells produce chemokine CCL19?")
print("1 - Yes (a=0.03)")
print("2 - No  (a=0)")
chem_choice = input("Enter 1 or 2: ").strip()
if chem_choice == "1":
    a = 0.03
elif chem_choice == "2":
    a = 0.0
else:
    raise ValueError("Invalid choice. Enter 1 or 2.")

print("\nChoose flow direction:")
print("1 - Positive flow (u=0.42)")
print("2 - Negative flow (u=-0.42)")
print("3 - No flow (u=0)")
flow_choice = input("Enter 1, 2, or 3: ").strip()
if flow_choice == "1":
    u = 0.42
elif flow_choice == "2":
    u = -0.42
elif flow_choice == "3":
    u = 0.0
else:
    raise ValueError("Invalid choice. Enter 1, 2, or 3.")
    
print("\nIs CCL21 applied at x=0?")
print("1 - Yes (c=6.0 at x=0)")
print("2 - No (c=0.0 at x=0)")
bc_choice = input("Enter 1 or 2: ").strip()
if bc_choice == "1":
    left_conc = 6.0
elif bc_choice == "2":
    left_conc = 0.0
else:
    raise ValueError("Invalid choice. Enter 1 or 2.")

sigma = 10
cell_motility = 0.041
chi = 4
right_conc = 0.0

x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)

# Initial conditions from analytical solution
c1 = np.zeros((Nx, Ny))
sqrt_term = np.sqrt(u**2 + 4*D2*d)
lambda1 = (u + sqrt_term) / (2*D2)
lambda2 = (u - sqrt_term) / (2*D2)
e1_0 = np.exp(lambda1 * 0)
e2_0 = np.exp(lambda2 * 0)
e1_L = np.exp(lambda1 * Lx)
e2_L = np.exp(lambda2 * Lx)
den = (e2_L * e1_0 - e2_0 * e1_L)
if abs(den) < 1e-16:
    A = 0.0
    B = 0.0
else:
    A = (left_conc * e2_L) / den
    B = (left_conc * e1_L) / (e1_L * e2_0 - e2_L * e1_0)
c2_1d = A * np.exp(lambda1 * x) + B * np.exp(lambda2 * x)
c2 = np.tile(c2_1d[:, None], (1, Ny)) 
c2[0, :] = left_conc
c2[-1, :] = right_conc

def compute_cell_source(x_grid, y_grid, x0, y0, a, sigma):
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    source = a * np.exp(-((X - x0)**2 + (Y - y0)**2) / sigma**2)
    return source

def step(c1, c2, source):
    c1_new = c1.copy()
    c2_new = c2.copy()
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap1 = (
                (c1[i+1, j] - 2*c1[i, j] + c1[i-1, j]) / dx**2 +
                (c1[i, j+1] - 2*c1[i, j] + c1[i, j-1]) / dy**2
            )
            adv_x1 = (c1[i+1, j] - c1[i, j]) / dx
            c1_new[i, j] = (
                c1[i, j]
                + dt * (
                    D1 * lap1
                    - u * adv_x1
                    - d * c1[i, j]
                    + source[i, j]
                )
            )

            lap2 = (
                (c2[i+1, j] - 2*c2[i, j] + c2[i-1, j]) / dx**2 +
                (c2[i, j+1] - 2*c2[i, j] + c2[i, j-1]) / dy**2
            )
            adv_x2 = (c2[i+1, j] - c2[i, j]) / dx
            c2_new[i, j] = (
                c2[i, j]
                + dt * (
                    D2 * lap2
                    - u * adv_x2
                    - d * c2[i, j]
                )
            )
            
            
    c1_new[0, :]  = 0.0
    c1_new[-1, :] = 0.0
    c1_new[:, 0]  = c1_new[:, 1]
    c1_new[:, -1] = c1_new[:, -2]
    
    c2_new[:, 0]  = c2_new[:, 1]   
    c2_new[:, -1] = c2_new[:, -2]
    c2_new[0, :]  = left_conc     
    c2_new[-1, :] = right_conc

    return c1_new, c2_new

n_cells = 506
n_bound = n_unbound = n_cells // 2
rng = np.random.default_rng()

print("\nChoose initial cell positions:")
print("1 - Random")
print("2 - Uniform grid")
print("3 - From data file")
choice = input("Enter 1, 2, or 3: ").strip()

if choice == "1":
    cell_x = rng.uniform(200, 1200, n_cells)
    cell_y = rng.uniform(0, Ly, n_cells)

elif choice == "2":
    nx = int(np.sqrt(n_cells))
    ny = int(np.ceil(n_cells / nx))
    dx_grid = (1200 - 200) / nx
    dy_grid = Ly / ny
    grid_x = np.linspace(200, 1200 - dx_grid, nx) + dx_grid / 2
    grid_y = np.linspace(0, Ly - dy_grid, ny) + dy_grid / 2
    gx, gy = np.meshgrid(grid_x, grid_y)
    cell_x = gx.flatten()[:n_cells]
    cell_y = gy.flatten()[:n_cells]

elif choice == "3":
    if left_conc == 0.0 and u == 0.0:
        data_file = "M4_wDC_CTRL_POS_pos_export.txt"
    elif left_conc > 0.0 and u == 0.0:
        data_file = "M12_wDC_CCL21_DIF_pos_export.txt"
    elif left_conc > 0.0 and u > 0.0:
        data_file = "M12_wDC_CCL21_POS_pos_export.txt"
    elif left_conc > 0.0 and u < 0.0:
        data_file = "M12_wDC_CCL21_NEG_pos_export.txt"
    elif left_conc == 0 and u > 0:
        data_file = "M11_wDC_CTRL_POS_pos_export.txt"
    else:
        raise ValueError("No matching data file for chosen chemokine/flow settings.")
    df = pd.read_csv(data_file)
    df_filtered = df[df['Time(s)'].round(1) == 2.8]
    df_shuffled = df_filtered.sample(frac=1, random_state=42).reset_index(drop=True)
    cell_x = 1250 - df_shuffled['y(microns)'].values + 200
    cell_y = df_shuffled['x(microns)'].values
    n_cells = len(cell_x)

else:
    raise ValueError("Invalid choice. Enter 1, 2, or 3.")

initial_cell_x = np.copy(cell_x)
initial_cell_y = np.copy(cell_y)

cell_type = np.zeros(n_cells, dtype=int)
cell_type[n_unbound:] = 1 

num_frames = 100
frames_time = np.linspace(T_total - T_record, T_total, num_frames)
frame_indices = np.linspace(Nt_total - Nt_record, Nt_total-1, num_frames).astype(int)
density_x_grid = np.linspace(0, Lx, 100)
density_matrix = np.zeros((num_frames, len(density_x_grid)))
times_recorded = []
cell_x_timepoints = []
cell_y_timepoints = []
frames = []

for n in range(Nt_total):
    for i in range(n_cells):
        ix = np.clip(np.searchsorted(x, cell_x[i]), 1, Nx-2)
        iy = np.clip(np.searchsorted(y, cell_y[i]), 1, Ny-2)
        c_total_local = c1[ix, iy] + c2[ix, iy]

        # Unbinding: red→green
        if cell_type[i] == 1:
            p_off_dt = 5e-3 * dt
            if np.random.rand() < p_off_dt:
                cell_type[i] = 0

        # Binding: green→red
        elif cell_type[i] == 0:
            p_on_dt = 1.83e-3 * c_total_local * dt
            if np.random.rand() < p_on_dt:
                cell_type[i] = 1

    dcell_x = rng.normal(0, np.sqrt(2 * cell_motility * dt), n_cells)
    dcell_y = rng.normal(0, np.sqrt(2 * cell_motility * dt), n_cells)

    # Compute gradient of total chemokine (c_total = c1 + c2)
    c_total = c1 + c2
    grad_x_grid, grad_y_grid = np.gradient(c_total, dx, dy)

    for i in range(n_cells):
        if cell_type[i] == 1:
            fx = (cell_x[i] - x[0]) / dx
            fy = (cell_y[i] - y[0]) / dy
            ix = int(np.floor(fx))
            iy = int(np.floor(fy))
            wx = fx - ix
            wy = fy - iy
            ix = max(0, min(ix, Nx - 2))
            iy = max(0, min(iy, Ny - 2))

            g00x = grad_x_grid[ix    , iy    ]
            g10x = grad_x_grid[ix + 1, iy    ]
            g01x = grad_x_grid[ix    , iy + 1]
            g11x = grad_x_grid[ix + 1, iy + 1]

            g00y = grad_y_grid[ix    , iy    ]
            g10y = grad_y_grid[ix + 1, iy    ]
            g01y = grad_y_grid[ix    , iy + 1]
            g11y = grad_y_grid[ix + 1, iy + 1]

            gx = (1 - wx) * (1 - wy) * g00x + wx * (1 - wy) * g10x + (1 - wx) * wy * g01x + wx * wy * g11x
            gy = (1 - wx) * (1 - wy) * g00y + wx * (1 - wy) * g10y + (1 - wx) * wy * g01y + wx * wy * g11y

            dcell_x[i] += chi * gx * dt
            dcell_y[i] += chi * gy * dt

    proposed_x = cell_x + dcell_x
    proposed_y = cell_y + dcell_y

    in_y_bounds = (proposed_y >= 0) & (proposed_y <= Ly)
    cell_y = np.where(in_y_bounds, proposed_y, cell_y)

    proposed_x = np.clip(proposed_x, 200, 1200)
    cell_x = proposed_x

    cell_source = np.zeros((Nx, Ny))
    for i in range(n_cells):
        cell_source += compute_cell_source(x, y, cell_x[i], cell_y[i], a, sigma)

    c1, c2 = step(c1, c2, cell_source)

    if n % 100 == 0:
        fig, ax = plt.subplots(figsize=(6, 7))
        c_total = c1 + c2
        cmesh = ax.pcolormesh(x, y, c_total.T, shading='auto', vmin=0, vmax=10.0)
        plt.colorbar(cmesh, ax=ax, label='Total concentration (CCL19 + CCL21)')
        cell_marker_size = 15
        ax.scatter(cell_x[cell_type==0], cell_y[cell_type==0], color="green", marker="o", s=cell_marker_size, edgecolors='k', linewidth=0.2, label="unbound")
        ax.scatter(cell_x[cell_type==1], cell_y[cell_type==1], color="red", marker="o", s=cell_marker_size, edgecolors='k', linewidth=0.2, label="bound")
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_xticks([200, 400, 600, 800, 1000, 1200])
        ax.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600])
        ax.set_title(f' t={n*dt:.1f}')

        fig.canvas.draw()
        frames.append(fig)
        plt.show()
        plt.close(fig)

    if n in frame_indices:
        cell_x_timepoints.append(np.copy(cell_x))
        cell_y_timepoints.append(np.copy(cell_y))
        times_recorded.append(n*dt)

final_cell_x = cell_x
final_cell_y = cell_y

displacement_x = final_cell_x - initial_cell_x
displacement_y = final_cell_y - initial_cell_y

angles_final = np.arctan2(displacement_y, displacement_x)
angles_final = np.mod(angles_final, 2*np.pi)

sector_edges = np.radians([30, 90, 150, 210, 270, 330, 390])
sector_centers = (sector_edges[:-1] + sector_edges[1:]) / 2
counts, _ = np.histogram(angles_final, bins=sector_edges)
counts = counts / counts.sum()
sector_centers = np.append(sector_centers, sector_centers[0])
counts = np.append(counts, counts[0])

fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={'projection': 'polar'})
ax.plot(sector_centers, counts, 'k-', linewidth=2)
ax.set_ylim(0, 0.6)
ax.set_title("Polar histogram")
ax.set_thetagrids(angles=[0, 60, 120, 180, 240, 300, 360],
                  labels=[r"$0^\circ$", r"$60^\circ$", r"$120^\circ$", 
                          r"$180^\circ$", r"$240^\circ$", r"$300^\circ$", r"$360^\circ$"])
plt.tight_layout()
plt.savefig("Polar_Histogram.png", dpi=300, bbox_inches='tight')
plt.show()

bandwidth = 1.0
grid_x = np.linspace(0, Lx, 100)
first_time_cells = len(cell_x_timepoints[0])

for i, x_positions in enumerate(cell_x_timepoints):
    x_positions = np.asarray(x_positions)
    if len(x_positions) > 1:
        kde = gaussian_kde(x_positions, bw_method=bandwidth * len(x_positions)**(-1/5))
        density_vals = kde(grid_x)
        density_vals *= first_time_cells
        density_matrix[i, :] = density_vals
    else:
        density_matrix[i, :] = 0

fig, (cbar_ax, ax) = plt.subplots(nrows=2, figsize=(6, 7), 
                                   gridspec_kw={"height_ratios": [1, 20]},
                                   dpi=300)
cmap = plt.get_cmap('magma')
vmin, vmax = 0, np.max(density_matrix)
ax.set_xlim(200, 1200)
norm = mcolors.Normalize(vmin, vmax)
pcm = ax.pcolormesh(grid_x, times_recorded, density_matrix, 
                    shading='auto', cmap=cmap, norm=norm)
ax.set_xlabel('Position $(\mu m)$')
ax.set_ylabel('Time (s)')
ax.set_yticks(np.linspace(3600, 5400, 7))
ax.set_xticks([200, 400, 600, 800, 1000, 1200])
cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal', location='top')
cbar.set_label('Density $(cells/\mu m)$', fontsize=20)
plt.tight_layout(pad=1.0)  
plt.savefig("density_matrix_contour.png", dpi=300, bbox_inches='tight')
plt.show()

x0, x1 = 0, Lx
dx_bin = 12
Dx = np.arange(x0, x1+dx_bin, dx_bin)
Dt = np.array(times_recorded)
records = []
for t_idx, t in enumerate(times_recorded):
    xs = cell_x_timepoints[t_idx]
    ys = cell_y_timepoints[t_idx]
    for i, (xv, yv) in enumerate(zip(xs, ys)):
        records.append({'Time': t, 'CellID': i, 'x': xv, 'y': yv})
df_tracks = pd.DataFrame(records)

def get_band_index(xpos, boundaries):
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= xpos < boundaries[i + 1]:
            return i
    return None

df_tracks['Band'] = df_tracks['x'].apply(get_band_index, boundaries=Dx)
flux_over_time = {t: {i: 0 for i in range(len(Dx))} for t in range(len(Dt)-1)}
cell_count_over_time = {}
initial_time = df_tracks['Time'].min()
initial_cells = df_tracks[df_tracks['Time']==initial_time]['CellID'].nunique()

for t in range(len(Dt)-1):
    in_bin = (df_tracks['Time'] >= Dt[t]) & (df_tracks['Time'] < Dt[t+1])
    cell_count_over_time[t] = df_tracks[in_bin]['CellID'].nunique()

for cell_id in df_tracks['CellID'].unique():
    cell_data = df_tracks[df_tracks['CellID'] == cell_id].sort_values(by='Time')
    for i in range(1, len(cell_data)):
        prev_time = cell_data.iloc[i - 1]['Time']
        curr_time = cell_data.iloc[i]['Time']
        prev_band = cell_data.iloc[i - 1]['Band']
        curr_band = cell_data.iloc[i]['Band']
        if prev_band is not None and curr_band is not None and prev_band != curr_band:
            for t in range(len(Dt)-1):
                if Dt[t] <= prev_time < Dt[t+1]:
                    if curr_band < prev_band:
                        flux_over_time[t][curr_band + 1] -= 1
                    else:
                        flux_over_time[t][prev_band + 1] += 1
                    break

for t in range(len(Dt)-1):
    if cell_count_over_time[t] > 0:
        norm = initial_cells / cell_count_over_time[t]
    else:
        norm = 1
    for i in range(len(Dx)):
        flux_over_time[t][i] *= norm

flux_matrix = np.zeros((len(Dt)-1, len(Dx)))
for t in range(len(Dt)-1):
    for i in range(len(Dx)):
        flux_matrix[t, i] = flux_over_time[t][i]
flux_matrix = np.clip(flux_matrix, -5, 5)
flux_matrix /= (Dt[1] - Dt[0])

fig, (cbar_ax, ax) = plt.subplots(nrows=2, figsize=(6, 7),
                                  gridspec_kw={"height_ratios": [1, 20]}, 
                                  dpi=300)
cmap = plt.get_cmap('seismic')
vlim = np.max(np.abs(flux_matrix))
norm = mcolors.Normalize(-vlim, vlim)
pcm = ax.pcolormesh(Dx, Dt[:-1], flux_matrix, 
                    cmap=cmap, shading='nearest', norm=norm)
ax.set_xlabel('x ($\mu m$)')
ax.set_ylabel('Time (s)')
ax.set_xticks([200, 400, 600, 800, 1000, 1200])
ax.set_xlim(200, 1200)
ax.set_yticks(np.linspace(3600, 5400, 7))
cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal', location='top')
cbar.set_label('Flux $(cells/s)$', fontsize=20)
formatter = mticker.ScalarFormatter(useMathText=False)
formatter.set_scientific(True)
formatter.set_powerlimits((0, 0))
cbar.ax.xaxis.set_major_formatter(formatter)
cbar.set_ticks(np.linspace(-vlim, vlim, 5))
plt.tight_layout()
plt.savefig("Cell_Flux_Contour.png", dpi=300, bbox_inches='tight')
plt.show()

from scipy.ndimage import gaussian_filter
from scipy.signal.windows import gaussian

bandwidth = 5
flux_matrix_smoothed = gaussian_filter(flux_matrix.astype(float), sigma=bandwidth)
size = int(6 * bandwidth)
gaussian_kernel = gaussian(size, bandwidth)
kernel_sum = np.sum(gaussian_kernel)
flux_matrix_smoothed_normalized = flux_matrix_smoothed / kernel_sum

def round_sf(x, sf=1):
    if x == 0:
        return 0
    return round(x, -int(np.floor(np.log10(abs(x)))) + (sf - 1))

vlim_raw = np.max(np.abs(flux_matrix_smoothed_normalized))
vlim = round_sf(vlim_raw)

fig, (cbar_ax, ax) = plt.subplots(nrows=2, figsize=(6,7),
    gridspec_kw={"height_ratios": [1, 20]}, dpi=300)
cmap = plt.get_cmap('seismic')
vmin, vmax = -vlim, vlim
norm = mcolors.Normalize(vmin, vmax)
pcm = ax.pcolormesh(Dx, Dt[:-1], flux_matrix_smoothed_normalized, 
                    shading='nearest', cmap=cmap, norm=norm)
ax.set_xlabel('x ($\mu m$)')
ax.set_ylabel('Time (s)')
ax.set_xticks([200, 400, 600, 800, 1000, 1200])
ax.set_xlim(200, 1200)
ax.set_yticks(np.linspace(3600, 5400, 7))
cbar = fig.colorbar(pcm, cax=cbar_ax, orientation='horizontal', location='top')
cbar.set_label('Flux $(cells/s)$', fontsize=20)
formatter = mticker.ScalarFormatter(useMathText=False)
formatter.set_scientific(True)
formatter.set_powerlimits((0, 0))
cbar.ax.xaxis.set_major_formatter(formatter)
cbar.set_ticks(np.linspace(vmin, vmax, 5))
plt.tight_layout()
plt.savefig("Cell_Flux_Contour_5.png", dpi=300, bbox_inches='tight')
plt.show()

print("Saving video...")
Writer = animation.FFMpegWriter
writer = Writer(fps=30, metadata=dict(artist='Ben'), bitrate=2000)

fig_anim = plt.figure(figsize=(6,7))
def draw_frame(i):
    fig_anim.clear()
    ax_anim = fig_anim.add_subplot(111)
    frame_fig = frames[i]
    fig_anim.figimage(np.array(frame_fig.canvas.renderer.buffer_rgba()))

ani = animation.FuncAnimation(fig_anim, draw_frame, frames=len(frames), blit=False)
ani.save("cell_trajectories.mp4", writer=writer)
print("Video saved as cell_trajectories.mp4")
