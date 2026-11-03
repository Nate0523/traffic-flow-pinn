from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags


FREE_FLOW_SPEED = 30.0
JAM_DENSITY = 200.0
VISCOSITY = 25.0
ROAD_LENGTH = 50.0
TIME_END = 0.99
BOUNDARY_DENSITY = 20.0 / JAM_DENSITY
COARSE_CELLS = 1600
FINE_CELLS = 3200
TIME_POINTS = 100


def initial_density(x_normalized):
	x_physical = x_normalized * ROAD_LENGTH
	return (100.0 * np.exp(-0.025 * (x_physical - 20.0) ** 2) + 20.0) / JAM_DENSITY


def solve_reference(
	cell_count,
	times,
	*,
	flux,
	flux_derivative,
	viscosity,
	road_length,
	space_bounds,
	boundary_density,
	initial_profile,
):
	boundary_density = tuple(
		float(np.asarray(value).reshape(-1)[0]) for value in boundary_density
	)
	space_start, space_end = space_bounds
	dx_normalized = (space_end - space_start) / cell_count
	dx = road_length * dx_normalized
	x_cells = space_start + (np.arange(cell_count) + 0.5) * dx_normalized
	initial = np.asarray(initial_profile(x_cells)).reshape(-1)

	def rhs(_, density):
		padded = np.concatenate(
			(
				[2.0 * boundary_density[0] - density[0]],
				density,
				[2.0 * boundary_density[1] - density[-1]],
			)
		)
		left = padded[:-1]
		right = padded[1:]

		left_flux = flux(left)
		right_flux = flux(right)
		wave_speed = np.maximum(
			np.abs(flux_derivative(left)),
			np.abs(flux_derivative(right)),
		)
		advection_flux = 0.5 * (left_flux + right_flux) - 0.5 * wave_speed * (right - left)
		diffusion_flux = viscosity * (right - left) / dx
		total_flux = advection_flux - diffusion_flux
		return -np.diff(total_flux) / dx

	jacobian_pattern = diags(
		[np.ones(cell_count - 1), np.ones(cell_count), np.ones(cell_count - 1)],
		offsets=(-1, 0, 1),
		shape=(cell_count, cell_count),
		format="csc",
	)
	result = solve_ivp(
		rhs,
		(times[0], times[-1]),
		initial,
		method="BDF",
		t_eval=times,
		rtol=1e-7,
		atol=1e-9,
		jac_sparsity=jacobian_pattern,
	)
	if not result.success:
		raise RuntimeError(f"Reference solver failed: {result.message}")

	x = np.concatenate(([space_start], x_cells, [space_end]))
	density = np.column_stack(
		(
			np.full(times.size, boundary_density[0]),
			result.y.T,
			np.full(times.size, boundary_density[1]),
		)
	)
	return x, result.t, density, result


def main(
	show=True,
	*,
	flux=lambda density: FREE_FLOW_SPEED * density * (1.0 - density),
	flux_derivative=lambda density: FREE_FLOW_SPEED * (1.0 - 2.0 * density),
	viscosity=VISCOSITY,
	road_length=ROAD_LENGTH,
	space_bounds=(0.0, 1.0),
	time_bounds=(0.0, TIME_END),
	boundary_density=(BOUNDARY_DENSITY, BOUNDARY_DENSITY),
	initial_profile=initial_density,
):
	boundary_density = tuple(
		float(np.asarray(value).reshape(-1)[0]) for value in boundary_density
	)
	times = np.linspace(time_bounds[0], time_bounds[1], TIME_POINTS)

	print(f"Solving reference on {COARSE_CELLS} cells...", flush=True)
	x_coarse, _, rho_coarse, coarse_result = solve_reference(
		COARSE_CELLS,
		times,
		flux=flux,
		flux_derivative=flux_derivative,
		viscosity=viscosity,
		road_length=road_length,
		space_bounds=space_bounds,
		boundary_density=boundary_density,
		initial_profile=initial_profile,
	)
	print(f"Solving reference on {FINE_CELLS} cells...", flush=True)
	x_fine, t_fine, rho_fine, fine_result = solve_reference(
		FINE_CELLS,
		times,
		flux=flux,
		flux_derivative=flux_derivative,
		viscosity=viscosity,
		road_length=road_length,
		space_bounds=space_bounds,
		boundary_density=boundary_density,
		initial_profile=initial_profile,
	)

	coarse_from_fine = np.stack(
		[np.interp(x_coarse, x_fine, row) for row in rho_fine]
	)
	refinement_error = coarse_from_fine - rho_coarse
	print(
		"Grid refinement: "
		f"RMSE={np.sqrt(np.mean(refinement_error**2)):.3e}, "
		f"max_abs={np.max(np.abs(refinement_error)):.3e}"
	)
	print(
		f"BDF evaluations: coarse={coarse_result.nfev}, fine={fine_result.nfev}; "
		f"density range on fine grid=({rho_fine.min():.6g}, {rho_fine.max():.6g})"
	)

	solution_path = Path(__file__).with_name("numerical_solution.npz")
	np.savez_compressed(solution_path, x=x_fine, t=t_fine, rho=rho_fine)
	print(f"Saved numerical reference to {solution_path}")

	pinn_path = Path(__file__).with_name("pinn_solution.npz")
	has_pinn = pinn_path.exists()
	if has_pinn:
		with np.load(pinn_path) as saved:
			pinn_x = saved["x"]
			pinn_t = saved["t"]
			pinn_rho = saved["rho"]
		numerical_at_pinn_points = RegularGridInterpolator(
			(t_fine, x_fine), rho_fine, bounds_error=True
		)
		pinn_x_mesh, pinn_t_mesh = np.meshgrid(pinn_x, pinn_t)
		query = np.column_stack((pinn_t_mesh.ravel(), pinn_x_mesh.ravel()))
		numerical_on_pinn_grid = numerical_at_pinn_points(query).reshape(pinn_rho.shape)
		error = pinn_rho - numerical_on_pinn_grid
		print(
			f"PINN comparison: RMSE={np.sqrt(np.mean(error**2)):.3e}, "
			f"max_abs={np.max(np.abs(error)):.3e}"
		)
	else:
		print("No pinn_solution.npz found; run deepxde_testing.py first for a direct comparison.")

	figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
	x_mesh, t_mesh = np.meshgrid(x_fine, t_fine)
	numerical_plot = axes[0].contourf(x_mesh, t_mesh, rho_fine, levels=50, cmap="viridis")
	figure.colorbar(numerical_plot, ax=axes[0], label="Density")
	axes[0].set(title="Finite-volume reference", xlabel="Normalized position", ylabel="Time")

	if has_pinn:
		error_plot = axes[1].contourf(
			pinn_x_mesh,
			pinn_t_mesh,
			np.abs(error),
			levels=50,
			cmap="magma",
		)
		figure.colorbar(error_plot, ax=axes[1], label="Absolute density error")
		axes[1].set(title="Absolute PINN error", xlabel="Normalized position", ylabel="Time")

		for time in (sum(time_bounds) / 2.0, time_bounds[1]):
			numerical_profile = numerical_at_pinn_points(
				np.column_stack((np.full(pinn_x.size, time), pinn_x))
			)
			pinn_profile = np.array(
				[np.interp(time, pinn_t, pinn_rho[:, i]) for i in range(pinn_x.size)]
			)
			axes[2].plot(pinn_x, numerical_profile, label=f"Numerical t={time:.2f}")
			axes[2].plot(pinn_x, pinn_profile, "--", label=f"PINN t={time:.2f}")
		axes[2].set(title="Profile comparison", xlabel="Normalized position", ylabel="Density")
	else:
		axes[1].axis("off")
		for time in (sum(time_bounds) / 2.0, time_bounds[1]):
			index = np.argmin(np.abs(t_fine - time))
			axes[2].plot(x_fine, rho_fine[index], label=f"t={t_fine[index]:.2f}")
		axes[2].set(title="Reference profiles", xlabel="Normalized position", ylabel="Density")

	axes[2].grid(True)
	axes[2].legend()
	figure.savefig(Path(__file__).with_name("numerical_comparison.png"), dpi=160)
	if show:
		plt.show()
	return figure


if __name__ == "__main__":
	main()
