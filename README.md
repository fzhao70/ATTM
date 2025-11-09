# ATTM - 2D Atmospheric Tracer Transport Model

A fast, efficient implementation of a 2D atmospheric tracer transport model for simulating the advection, diffusion, and deposition of atmospheric tracers.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)

## Features

- **Two Main APIs**: Simple interfaces for single-step and multi-step integration
- **Physical Processes**:
  - Advection (wind transport) with multiple numerical schemes
  - Diffusion (turbulent mixing)
  - Deposition (surface removal)
  - Source/emission terms
- **Flexible Grid**: Works with any 2D lon/lat grid
- **Time-Varying Fields**: Supports time-dependent wind, deposition, and sources
- **Multiple Schemes**: Upwind, centered, and Lax-Wendroff advection schemes
- **Boundary Conditions**: Zero-gradient, fixed, and periodic boundaries

## Installation

### From source

```bash
git clone https://github.com/yourusername/ATTM.git
cd ATTM
pip install -r requirements.txt
pip install -e .
```

### Requirements

- Python >= 3.7
- NumPy >= 1.20.0
- SciPy >= 1.7.0
- Matplotlib >= 3.3.0 (for examples)

## Quick Start

### Example 1: Single Time Step

```python
import numpy as np
from attm import integral_one_step

# Create a 2D grid
nx, ny = 50, 40
lon = np.linspace(0, 10, nx)
lat = np.linspace(0, 8, ny)
lon2d, lat2d = np.meshgrid(lon, lat)

# Initial concentration: Gaussian plume
concentration = np.exp(-((lon2d - 5)**2 + (lat2d - 4)**2) / 2)

# Wind field (m/s)
u = np.ones_like(lon2d) * 50000.0  # Eastward wind
v = np.zeros_like(lat2d)            # No meridional wind

# Integrate one time step
dt = 60  # seconds
concentration_new = integral_one_step(
    concentration, u, v, lon2d, lat2d, dt,
    deposition_velocity=0.001,  # m/s
    diffusion_coeff=10000.0     # m²/s
)
```

### Example 2: Multiple Time Steps

```python
import numpy as np
from attm import integral_multi_steps

# Create grid and initial conditions (same as above)
nx, ny = 50, 40
lon = np.linspace(0, 10, nx)
lat = np.linspace(0, 8, ny)
lon2d, lat2d = np.meshgrid(lon, lat)
concentration = np.exp(-((lon2d - 5)**2 + (lat2d - 4)**2) / 2)

# Time-varying wind field
n_steps = 24
u = np.zeros((n_steps, ny, nx))
v = np.zeros((n_steps, ny, nx))

for i in range(n_steps):
    # Rotating wind
    angle = 2 * np.pi * i / n_steps
    u[i] = 40000.0 * np.cos(angle)
    v[i] = 40000.0 * np.sin(angle)

# Integrate multiple steps
dt = 120  # seconds
concentrations, times = integral_multi_steps(
    concentration, u, v, lon2d, lat2d, dt,
    n_steps=n_steps,
    deposition_velocity=0.001,
    diffusion_coeff=15000.0,
    save_interval=4  # Save every 4 steps
)

print(f"Simulated {len(concentrations)} time steps")
```

## API Reference

### `integral_one_step`

Integrate atmospheric tracer transport for one time step.

**Parameters:**

- `concentration` (ndarray): Initial concentration field, shape (ny, nx)
- `u` (ndarray): Wind velocity in x direction, shape (ny, nx), in m/s
- `v` (ndarray): Wind velocity in y direction, shape (ny, nx), in m/s
- `lon2d` (ndarray): 2D longitude grid, shape (ny, nx), in degrees
- `lat2d` (ndarray): 2D latitude grid, shape (ny, nx), in degrees
- `dt` (float): Time step in seconds
- `deposition_velocity` (float or ndarray, optional): Deposition velocity in m/s (default: 0.0)
- `diffusion_coeff` (float or ndarray, optional): Diffusion coefficient in m²/s (default: 0.0)
- `source_term` (ndarray, optional): Source/emission term, shape (ny, nx) (default: None)
- `advection_scheme` (str, optional): 'upwind', 'centered', or 'lax_wendroff' (default: 'upwind')
- `diffusion_scheme` (str, optional): 'centered' or 'implicit' (default: 'centered')
- `boundary_type` (str, optional): 'zero_gradient', 'fixed', or 'periodic' (default: 'zero_gradient')
- `boundary_values` (dict, optional): Boundary values for 'fixed' type (default: None)

**Returns:**

- `concentration_new` (ndarray): Updated concentration field, shape (ny, nx)

### `integral_multi_steps`

Integrate atmospheric tracer transport for multiple time steps.

**Parameters:**

- `concentration_initial` (ndarray): Initial concentration field, shape (ny, nx)
- `u` (ndarray): Wind velocity in x direction
  - 2D array (ny, nx): constant in time
  - 3D array (n_steps, ny, nx): time-varying
- `v` (ndarray): Wind velocity in y direction (same format as u)
- `lon2d` (ndarray): 2D longitude grid, shape (ny, nx), in degrees
- `lat2d` (ndarray): 2D latitude grid, shape (ny, nx), in degrees
- `dt` (float): Time step in seconds
- `n_steps` (int, optional): Number of time steps (inferred from u/v if 3D)
- `deposition_velocity` (float or ndarray, optional): Deposition velocity
  - Scalar: constant in space and time
  - 2D array (ny, nx): spatially varying
  - 3D array (n_steps, ny, nx): spatially and temporally varying
- `diffusion_coeff` (float or ndarray, optional): Diffusion coefficient in m²/s
- `source_term` (ndarray, optional): Source/emission term
  - 2D array (ny, nx): constant in time
  - 3D array (n_steps, ny, nx): time-varying
- `advection_scheme` (str, optional): Advection scheme (default: 'upwind')
- `diffusion_scheme` (str, optional): Diffusion scheme (default: 'centered')
- `boundary_type` (str, optional): Boundary condition type (default: 'zero_gradient')
- `boundary_values` (dict, optional): Boundary values for 'fixed' type
- `save_interval` (int, optional): Save concentration every N steps (default: 1)

**Returns:**

- `concentrations` (ndarray): Concentration fields, shape (n_saved_steps, ny, nx)
- `times` (ndarray): Time values in seconds, shape (n_saved_steps,)

## Physics

The model solves the 2D advection-diffusion-deposition equation:

```
∂C/∂t + u·∂C/∂x + v·∂C/∂y = D·∇²C - v_d·C + S
```

where:
- **C** is the tracer concentration
- **u, v** are wind velocities in x and y directions
- **D** is the diffusion coefficient
- **v_d** is the deposition velocity
- **S** is the source term

### Numerical Schemes

**Advection:**
- **Upwind**: First-order, stable but diffusive
- **Centered**: Second-order, more accurate but can be unstable
- **Lax-Wendroff**: Second-order in space and time

**Diffusion:**
- **Centered**: Second-order finite differences

**Time Integration:**
- Forward Euler method

## Examples

See the `examples/` directory for complete examples:

- `simple_example.py`: Basic usage of both APIs
- `example_one_step.py`: Single step with visualization
- `example_multi_steps.py`: Multi-step with time-varying wind and visualization

Run examples:

```bash
cd examples
python simple_example.py
python example_one_step.py
python example_multi_steps.py
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=attm tests/
```

## Project Structure

```
ATTM/
├── attm/                  # Main package
│   ├── __init__.py        # Package initialization
│   ├── core.py            # Main API functions
│   ├── grid.py            # Grid handling
│   └── transport.py       # Transport processes
├── tests/                 # Test suite
│   ├── test_core.py       # Core function tests
│   ├── test_grid.py       # Grid tests
│   └── test_transport.py  # Transport tests
├── examples/              # Usage examples
│   ├── simple_example.py
│   ├── example_one_step.py
│   └── example_multi_steps.py
├── setup.py               # Installation script
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## Performance Tips

1. **Use NumPy arrays**: Ensure inputs are NumPy arrays for best performance
2. **Choose appropriate schemes**: Upwind is stable but diffusive; centered is more accurate
3. **Adjust time step**: Smaller time steps improve accuracy but increase computation time
4. **Save interval**: For long simulations, use `save_interval` to reduce memory usage
5. **Grid resolution**: Balance between accuracy and computational cost

## Limitations

- 2D model only (no vertical dimension)
- Assumes constant grid spacing (calculated from lon/lat)
- Forward Euler time integration (first-order in time)
- No adaptive time stepping
- No parallelization (yet)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use ATTM in your research, please cite:

```
@software{attm2024,
  title = {ATTM: 2D Atmospheric Tracer Transport Model},
  author = {ATTM Contributors},
  year = {2024},
  url = {https://github.com/yourusername/ATTM}
}
```

## Acknowledgments

This model implements standard numerical methods for atmospheric transport modeling. The physics is based on the advection-diffusion equation commonly used in atmospheric sciences.

## Contact

For questions, issues, or suggestions, please open an issue on GitHub.
