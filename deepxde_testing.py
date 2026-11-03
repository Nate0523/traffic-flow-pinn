###########################################################################################################################################
##### LWR model simulation using PINNs with DeepXDE and JAX                                                                               #
#####    By Nathan Hobbs, Oct-Nov 2026                                                                                                    #
#####    For my Semester Project - MA 326 - Taught by Prof. Ryan Murray at North Carolina State University                                #
#                                                                                                                                         #
# In reality, you wouldn't use PINNs for this type of simulation, but it's a good exercise and connects to what I'm learning in MA 450.   #
#                                                                                                                                         #
# I originally wrote this to work for the PyTorch backend, but got it working with JAX as it's many magnitudes faster.                    #
#  - Porting the code to work with JAX as the backend turned out to be such a pain as L-BFGS is not supported by DeepXDE with JAX.        #
#  - I had to manually implement it myself using Optax and JAX, which was quite a challenge but really worth it.                          #
#                                                                                                                                         #
# Uses the LWR model with Greenshield's flux and a diffusion term to model traffic flow on a road.                                        #
# Then, we compare the PINN solution with a reference solution obtained from a high-resolution numerical simulation.                      #
# We also demonstrate the animation of car trajectories on the road for fun                                                               #
#                                                                                                                                         #
# I learned soooo much throughout this project.                                                                                           #
#  - The LWR model and traffic flow simulation                                                                                            #
#  - How FNNs work and how neural networks connect to course concepts                                                                     #
#  - How to use DeepXDE and Matplotlib                                                                                                    #
#     - Matplotlib wasn't really that different than how MATLAB handles plotting, though animation was a learning curve                   #
#     - How to implement custom optimizers with JAX and Optax                                                                             #
#        - Performance boosting techniques with JAX, such as JIT compilation                                                              #
#  - WSL and VS Code integration                                                                                                          #
#  - Improved my debugging skills                                                                                                         #  
#                                                                                                                                         #
# I kinda just had a little too much fun and probably did more than I needed to, but it was a great learning experience overall.          #
#                                                                                                                                         #
# Credits:                                                                                                                                #
#  - The code that sets up the PDE and initializes the model is heavily inspired by DeepXDE's example for a Burgers' equation             #
#     - https://deepxde.readthedocs.io/en/stable/demos/pinn_forward/burgers.html                                                          #
#  - I'm not a big fan of generative AI, but I had OpenAI GPT-6 Luna assist me in writing the car visualization.                          #
#     - GPT-6 Luna also referred me to using JAX and Optax for L-BFGS optimization but I figured out the code itself mostly on my own     #
#     - I don't really find it fun to rely on generative AI for coding so I kept it to a minimum                                          #
###########################################################################################################################################

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.30") # XLA spits out a bunch of errors because it can't get enough memory.

import matplotlib

matplotlib.use("QtAgg")     # must manually set this bc WSL makes matplotlib think it's running in a headless environment

import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path
import jax
import jax.numpy as jnp
from flax import serialization
import optax 

dde.backend.backend_name = "jax"        # the performance of JAX is crazy it's so sad how little DeepXDE supports it

if jax.default_backend() == 'gpu':
    print("JAX is using the GPU backend, CUDA is available\n")

v_f = 50                                # free-flow speed
rho_m = 200                             # jam density
epsilon = .01                           # diffusion constant    (smooths out shocks in the LWR model)

TIME = (0,1)                            # time domain bounds
SPACE = (0,1)                           # spatial domain bounds (because tanh sux with large values this must stay as (0,1) and instead use scaling constants)
ROAD_LENGTH = 50                        # aforementioned scaling constant
epsilon = epsilon * (ROAD_LENGTH**2)    # scales diffusion constant to match the physical road length
DENSITY_BC = (20 / rho_m, 20 / rho_m)   # left/right boundary conditions for density
DECIDE_BC_FROM_IC = True                # if True, ignore DENSITY_BC and just use what ic_rho gives at the boundaries

CAR_COUNT = 30

# Initial Condition:
def ic_rho(x):
    x_phys = x[:,0:1] * ROAD_LENGTH 
    ex1 = 100*np.exp(-0.025*(x_phys-20)**2) + 20            # simple gaussian spike                       # notice how ex1 propagates forwards while ex2 propagates backwards
    ex2 = 100*np.exp(-0.025*(x_phys-20)**2) + 80            # simple gaussian spike in dense-ish traffic
    ex3 = -65*np.tanh((x_phys-20)/5) + 85                   # smooth transition from high to low density
    ex4 = 170*np.exp(-0.025*(x_phys-20)**2) + 20            # sharp gaussian spike
    ex5 = 70*np.tanh((x_phys-40)/5) + 130                   # low to almost full capacity traffic
    return (ex5) / rho_m

def sample_initial_car_positions(car_count=60):
    x_normalized = np.linspace(SPACE[0], SPACE[1], 10_001)
    density = np.maximum(ic_rho(x_normalized[:, None]).ravel(), 0.0)
    cumulative_density = cumulative_trapezoid(density, x_normalized, initial=0.0)
    cdf = cumulative_density / cumulative_density[-1]
    quantiles = (np.arange(car_count) + 0.5) / car_count
    return np.interp(quantiles, cdf, x_normalized) * ROAD_LENGTH

def animate_car_trajectories(axis, initial_positions, x_grid, time_grid, density_grid):
    initial_normalized_positions = np.asarray(initial_positions, dtype=float) / ROAD_LENGTH
    normalized_positions = initial_normalized_positions.copy()
    active = np.ones(initial_normalized_positions.size, dtype=bool)
    initial_x = np.linspace(SPACE[0], SPACE[1], 10_001)
    initial_density = np.maximum(ic_rho(initial_x[:, None]).ravel(), 0.0)
    represented_vehicles = (
        rho_m
        * ROAD_LENGTH
        * np.trapezoid(initial_density, initial_x)
        / normalized_positions.size
    )
    arrival_fraction = 0.0
    density_at = RegularGridInterpolator(
        (time_grid, x_grid), density_grid, bounds_error=False, fill_value=None
    )

    position_history = [initial_normalized_positions * ROAD_LENGTH]
    arrival_fraction = 0.0
    for frame in range(1, len(time_grid)):
        start_time = time_grid[frame - 1]
        end_time = time_grid[frame]
        time_step = end_time - start_time
        car_indices = np.flatnonzero(active)
        start_positions = normalized_positions[car_indices]
        start_queries = np.column_stack(
            (np.full(car_indices.size, start_time), start_positions)
        )
        start_density = np.clip(density_at(start_queries), 0.0, 1.0)
        start_speed = v_f * (1.0 - start_density)
        midpoint_positions = start_positions + 0.5 * time_step * start_speed / ROAD_LENGTH
        midpoint_positions = np.clip(midpoint_positions, SPACE[0], SPACE[1])
        midpoint_queries = np.column_stack(
            (np.full(car_indices.size, 0.5 * (start_time + end_time)), midpoint_positions)
        )
        midpoint_density = np.clip(density_at(midpoint_queries), 0.0, 1.0)
        midpoint_speed = v_f * (1.0 - midpoint_density)
        normalized_positions[car_indices] += time_step * midpoint_speed / ROAD_LENGTH
        active[car_indices] = normalized_positions[car_indices] <= SPACE[1]

        left_density = float(
            np.clip(density_at([[end_time, SPACE[0]]])[0], 0.0, 1.0)
        )
        inflow = rho_m * v_f * left_density * (1.0 - left_density)
        arrival_fraction += inflow * time_step / represented_vehicles
        arriving_cars = int(np.floor(arrival_fraction + 1e-12))
        if arriving_cars:
            arrival_fraction -= arriving_cars
            normalized_positions = np.concatenate(
                (normalized_positions, np.full(arriving_cars, SPACE[0]))
            )
            active = np.concatenate((active, np.ones(arriving_cars, dtype=bool)))
        position_history.append(normalized_positions[active] * ROAD_LENGTH)

    axis.hlines(0, SPACE[0] * ROAD_LENGTH, SPACE[1] * ROAD_LENGTH, color="0.25", linewidth=2)
    cars = axis.scatter(
        position_history[0],
        np.full(position_history[0].size, 0.025),
        s=65,
        color="tab:blue",
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
    )
    axis.set(xlim=(SPACE[0] * ROAD_LENGTH, SPACE[1] * ROAD_LENGTH), ylim=(-0.025, 0.075))
    axis.set_xlabel("Road position")
    axis.set_yticks([])
    for spine in ("left", "right", "top"):
        axis.spines[spine].set_visible(False)

    def update(frame):
        visible_positions = position_history[frame]
        cars.set_offsets(
            np.column_stack((visible_positions, np.full(visible_positions.size, 0.025)))
        )
        return (cars,)

    return update

def traffic_flux(rho):
    return v_f * rho * (1 - rho)

def traffic_flux_derivative(rho):
    return v_f * (1 - 2 * rho)

def boundary_output_transform(x, y):
    x_normalized = (x[:, 0:1] - SPACE[0]) / (SPACE[1] - SPACE[0])
    return (1 - x_normalized) * DENSITY_BC[0] + x_normalized * DENSITY_BC[1] + x_normalized * (1 - x_normalized) * y

if DECIDE_BC_FROM_IC:
    DENSITY_BC = (ic_rho(np.array([[SPACE[0]]]))[0], ic_rho(np.array([[SPACE[1]]]))[0])

# Boundary Conditions:
def boundary_left(x,on_boundary):
    return on_boundary and np.isclose(x[0],SPACE[0])

def boundary_right(x,on_boundary):
    return on_boundary and np.isclose(x[0],SPACE[1])

def lwr_pde(x,y):
    rho = y

    drho_x_norm = dde.grad.jacobian(y,x,i=0,j=0)
    drho_xx_norm = dde.grad.hessian(y,x,i=0,j=0)

    drho_x = drho_x_norm[0] / ROAD_LENGTH
    drho_t = dde.grad.jacobian(y,x,i=0,j=1)[0]

    dq_x = traffic_flux_derivative(rho[0]) * drho_x

    drho_xx = drho_xx_norm[0] / (ROAD_LENGTH**2)

    return drho_t + dq_x - epsilon*drho_xx

geom = dde.geometry.Interval(SPACE[0],SPACE[1])                 # the span of x
timedomain = dde.geometry.TimeDomain(TIME[0],TIME[1]-.01)       # span of t. no idea why the right-hand domain has to be like that
geomtime = dde.geometry.GeometryXTime(geom,timedomain)

bc_left = dde.icbc.DirichletBC(geomtime,lambda x: DENSITY_BC[0], boundary_left)
bc_right = dde.icbc.DirichletBC(geomtime,lambda x: DENSITY_BC[1], boundary_right)
ic = dde.icbc.IC(geomtime,ic_rho,lambda x,on_initial: on_initial)

data = dde.data.TimePDE(geomtime,lwr_pde,[bc_left,bc_right,ic],num_domain=2540,num_boundary=80,num_initial=160,num_test=1000)

# 2 inputs (x,t), 4 hidden layers (40 nodes each), 1 output
net = dde.nn.FNN([2] + [40] * 4 + [1], "tanh", "Glorot uniform")
net.apply_output_transform(boundary_output_transform)

loss_weights = [1.0, 1.0, 1.0, 1.0]
model = dde.Model(data,net)

def trainModel(modelFile):
    if modelFile:
        Path.unlink(modelFile)
    model.compile("adam",lr=0.001,loss_weights=loss_weights)
    losshistory, train_state = model.train(iterations=15000)

    # L-BFGS isn't supported by DeepXDE yet, so we implement it manually using JAX and Optax
    # God this sucked to implement

    params = model.params
    x_train = model.train_state.X_train
    y_train = model.train_state.y_train
    x_test = model.train_state.X_test
    y_test = model.train_state.y_test

    def lbfgs_loss(params):
        _,losses = model.outputs_losses_train(params,x_train,y_train)
        return jnp.sum(losses)

    lbfgs_loss = jax.jit(lbfgs_loss)
    solver = optax.lbfgs(memory_size=10)
    state = solver.init(params)
    value_and_grad = optax.value_and_grad_from_state(lbfgs_loss)

    @jax.jit    # run it through the JIT compiler cause this thing is slooooowwww if we don't
    def lbfgs_step(params, state):
        value, grad = value_and_grad(params, state=state)
        updates, state = solver.update(
            grad,
            state,
            params,
            value=value,
            grad=grad,
            value_fn=lbfgs_loss,
        )
        return optax.apply_updates(params, updates), state

    def report_losses(step):
        _, train_losses = model.outputs_losses_train(params, x_train, y_train)
        _, test_losses = model.outputs_losses_test(params, x_test, y_test)
        train_loss, test_loss = jax.device_get(
            (jnp.sum(train_losses), jnp.sum(test_losses))
        )
        print(
            f"L-BFGS {step:3d}/500 | train loss: {float(train_loss):.6e} "
            f"| test loss: {float(test_loss):.6e}",
            flush=True,
        )

    report_losses(0)
    print("Compiling L-BFGS step; the first update may take longer.", flush=True)
    for step in range(1, 501):      # unlike how DeepXDE stops automatically, we manually run 500 steps. might implement early stopping later
        params, state = lbfgs_step(params, state)
        if step == 1 or step % 10 == 0:
            report_losses(step)

    model.params = params       # then we return back to DeepXDE
    model.net.params = params[0]

    Path("model_jax.msgpack").write_bytes(          # saves the model
        serialization.to_bytes(model.params)
    )

    return losshistory, train_state

def restoreModel(modelFile):
    model.compile("adam",lr=0.001,loss_weights=loss_weights)

    model.params = serialization.from_bytes(
        model.params, Path("model_jax.msgpack").read_bytes()
    )
    model.net.params = model.params[0]

directory_path = Path(__file__).parent

model_file = next((f for f in directory_path.iterdir() if f.is_file() and f.name.startswith("model")), None)    # looking to see if a model has already been trained

if model_file:
    print(f"\nFound: {model_file}")
else:
    print("\nNo matching file found.")

model_file_path = str(model_file)

if model_file_path != "None":
    print("A JAX model file was found. Do you want to restore these weights?")
    choice = input("(Y/N): ")
    if choice.lower() == 'y':
        restoreModel(model_file)
    elif choice.lower() == 'n':
        losshistory, train_state = trainModel(model_file)
    else:
        raise ValueError("Must answer yes (Y) or no (N)")
else:
    trainModel(None)


# Interpretation:

x_space = np.linspace(SPACE[0],SPACE[1],200)
t_space = np.linspace(TIME[0],TIME[1]-.01,100)
X,T = np.meshgrid(x_space,t_space)

test_points = np.vstack([X.ravel(),T.ravel()]).T

predicted_rho = model.predict(test_points)
RHO = predicted_rho.reshape(X.shape)
np.savez_compressed(
    directory_path / "pinn_solution.npz", x=x_space, t=t_space, rho=RHO
)

fig = plt.figure(figsize=(14, 7), constrained_layout=True)
layout = fig.add_gridspec(
    2,
    2,
    width_ratios=(1.35, 1),
    height_ratios=(4, 1),
)
ax = fig.add_subplot(layout[0, 0])
car_axis = fig.add_subplot(layout[1, 0])
contour_axis = fig.add_subplot(layout[:, 1])

line, = ax.plot([],[],lw=2,color='blue')
ax.set_xlim(SPACE[0],SPACE[1])
ax.set_ylim(0,1)
ax.grid(True)
title_text = ax.text(
    0.5,
    .95,
    "LWR Traffic Flow Evolution (PINN)",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=12,
)
initial_car_positions = sample_initial_car_positions(car_count=CAR_COUNT)
update_cars = animate_car_trajectories(
    car_axis, initial_car_positions, x_space, t_space, RHO
)

def update(frame):
    current_t = t_space[frame]

    current_slice = RHO[frame,:]

    line.set_data(x_space,current_slice)

    title_text.set_text(f"LWR Traffic Flow Evolution (PINN) (t={current_t:.2f})")

    return line, title_text, *update_cars(frame)

ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(t_space),
    init_func=lambda: update(0),
    interval=50,
    blit=True,
)

contour = contour_axis.contourf(X, T, RHO, levels=50, cmap="viridis")
fig.colorbar(contour, ax=contour_axis, label="Traffic Density (rho)")
contour_axis.set_xlabel("Normalized highway position")
contour_axis.set_ylabel("Time")
contour_axis.set_title("PINN density")

# this compares our PINN solution to a finite volume solution
from numerical_tester import main as run_numerical_comparison

run_numerical_comparison(
    show=False,
    flux=traffic_flux,
    flux_derivative=traffic_flux_derivative,
    viscosity=epsilon,
    road_length=ROAD_LENGTH,
    space_bounds=SPACE,
    time_bounds=(TIME[0], TIME[1] - 0.01),
    boundary_density=DENSITY_BC,
    initial_profile=lambda x: ic_rho(np.asarray(x).reshape(-1, 1)).reshape(-1),
)
plt.show()