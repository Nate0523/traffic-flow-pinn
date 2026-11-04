# traffic-flow-pinn

Uses a PINN to solve a viscous LWR-Greenshields traffic flow model.

$$\frac{\partial\rho}{\partial t}+v_f\left(1-\frac{2\rho}{\rho_m}\right)\frac{\partial\rho}{\partial x}=\epsilon\frac{\partial^2\rho}{\partial x^2},\quad 0\le x\le L$$\
$$\rho(0,t) = \rho_{in},\quad \rho(L,t) = \rho_{out},\quad \rho(x,0)=\rho_0(x)$$

Training and prediction uses DeepXDE with JAX and Optax.

This should preferably be ran on Linux so that you can use the `jax[cuda13]` library. (JAX with CUDA unsupported on Windows)

# Usage
### Changing model parameters:
Spatial unit is miles, time unit is hours.  
* `v_f` is $v_f$, controls free-flow speed. (How fast cars will drive when $\rho=0$)
* `rho_m` is $\rho_m$, controls jam density. (Maximum density of cars)
* `epsilon` is $\epsilon$, controls how viscous the simulation is. (High viscosity increases stability but can be inaccurate)
* `TIME` is a tuple that defines the time domain. Try to leave this alone as high time values are susceptible to vanishing gradients
* `SPACE` is a tuple that defines the space domain. DO NOT change this, change `ROAD_LENGTH` instead.
* `ROAD_LENGTH` decides how long the road is. $x$ is normalized so change this instead of `SPACE`.
* `CAR_COUNT` changes the amount of cars initialized on the car visualization, doesn't affect model outcome
### Changing model conditions:
* Initial condition:
  * `ic_rho(x)`: This is $\rho_0(x)$. Make sure to use `x_phys` as your $x$ and divide the entire function by `rho_m` as $\rho$ is normalized.
* Boundary conditions:
  * `DENSITY_BC` sets left and right Dirichlet BCs (of constant $\rho$). Values should be divided by `rho_m` as $\rho$ is normalized.
  * `DECIDE_BC_FROM_IC` is a boolean that overrides `DENSITY_BC` and just sets left and right BCs to what the IC is at those points
* Flux equations:
  * Although this project was made with a simple Greenshield velocity-density relation, you can change it.
  * `traffic_flux(rho)`: This is $q(\rho)$. Remember that $\rho$, is normalized, so $\rho_m$ is 1.
  * `traffic_flux_derivative`: This is $q'(\rho)$. Make sure you calculate the derivative correctly, based on $q(\rho)$.
### Running
* When you run `main.py` for the first time, it will immediately start compiling and training.
* After it's, it will save the model to the local directory and display various visualizations of the PINN, as well as comparisons to a high-definition numerical solution.
  * The next time you run `main.py`, it will detect this file and ask you if you want to restore it.
    * If you've changed anything about the model (parameters, conditions, etc) say NO. If it's the same conditions as last time, say YES.

# Thoughts
* In reality, you wouldn't use PINNs for this type of simulation, but its a good way to get a grasp of both neural networks and modeling.
* DeepXDE doesn't support L-BFGS optimization with JAX backend, so I had to manually implement it with JAX and Optax.
* Neural network structure is highly inspired by DeepXDE documentation's example for the Burgers' equation.
