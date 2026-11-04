Uses DeepXDE with JAX and Optax

Uses the LWR-Greenshields model with an added viscosity term $\epsilon\frac{\partial^2\rho}{\partial x^2}$ to model traffic flow.

DeepXDE with JAX backend doesn't support L-BFGS optimization, so I had to use JAX and Optax to train on L-BFGS.

Automatically compares the results to a high-resolution numerical solution
