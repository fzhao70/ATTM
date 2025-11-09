"""
Simple example demonstrating basic usage of ATTM

This is a minimal example showing how to use the two main APIs:
- integral_one_step: for single time step integration
- integral_multi_steps: for multiple time steps integration
"""

import numpy as np
from attm import integral_one_step, integral_multi_steps


def simple_one_step_example():
    """Simple example of one-step integration."""
    print("=" * 60)
    print("Example 1: Single Time Step Integration")
    print("=" * 60)

    # Create a simple grid
    nx, ny = 50, 40
    lon = np.linspace(0, 10, nx)
    lat = np.linspace(0, 8, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # Initial concentration: Gaussian plume at (5, 4)
    x0, y0 = 5, 4
    concentration = np.exp(-((lon2d - x0)**2 + (lat2d - y0)**2) / 2)

    # Simple uniform wind field
    u = np.ones_like(lon2d) * 50000.0  # 50 km/s eastward (in m/s)
    v = np.zeros_like(lat2d)            # No meridional wind

    # Time step
    dt = 60  # 60 seconds

    # Integrate one step
    concentration_new = integral_one_step(
        concentration,
        u,
        v,
        lon2d,
        lat2d,
        dt,
        deposition_velocity=0.001,  # 0.001 m/s
        diffusion_coeff=10000.0,    # 10,000 m²/s
    )

    print(f"Initial peak concentration: {concentration.max():.6f}")
    print(f"Final peak concentration: {concentration_new.max():.6f}")
    print(f"Initial total mass: {concentration.sum():.6f}")
    print(f"Final total mass: {concentration_new.sum():.6f}")
    print()


def simple_multi_steps_example():
    """Simple example of multi-step integration."""
    print("=" * 60)
    print("Example 2: Multi-Step Integration")
    print("=" * 60)

    # Create a simple grid
    nx, ny = 50, 40
    lon = np.linspace(0, 10, nx)
    lat = np.linspace(0, 8, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # Initial concentration: Gaussian plume
    concentration = np.exp(-((lon2d - 5)**2 + (lat2d - 4)**2) / 2)

    # Constant wind field (will be broadcast to all time steps)
    u = np.ones((ny, nx)) * 30000.0  # 30 km/s eastward
    v = np.ones((ny, nx)) * 20000.0  # 20 km/s northward

    # Integration parameters
    dt = 60  # 60 seconds per step
    n_steps = 20

    # Integrate multiple steps
    concentrations, times = integral_multi_steps(
        concentration,
        u,
        v,
        lon2d,
        lat2d,
        dt,
        n_steps=n_steps,
        deposition_velocity=0.001,
        diffusion_coeff=10000.0,
        save_interval=5,  # Save every 5 steps
    )

    print(f"Number of time steps: {n_steps}")
    print(f"Number of saved steps: {len(concentrations)}")
    print(f"Time range: {times[0]:.1f}s to {times[-1]:.1f}s")
    print(f"Initial total mass: {concentrations[0].sum():.6f}")
    print(f"Final total mass: {concentrations[-1].sum():.6f}")
    print()


def time_varying_wind_example():
    """Example with time-varying wind field."""
    print("=" * 60)
    print("Example 3: Time-Varying Wind Field")
    print("=" * 60)

    # Create grid
    nx, ny = 50, 40
    lon = np.linspace(0, 10, nx)
    lat = np.linspace(0, 8, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # Initial concentration
    concentration = np.exp(-((lon2d - 5)**2 + (lat2d - 4)**2) / 2)

    # Time-varying wind (oscillating)
    n_steps = 24
    u = np.zeros((n_steps, ny, nx))
    v = np.zeros((n_steps, ny, nx))

    for i in range(n_steps):
        # Wind oscillates in direction
        u[i] = 40000.0 * np.cos(2 * np.pi * i / n_steps)
        v[i] = 40000.0 * np.sin(2 * np.pi * i / n_steps)

    # Integration
    dt = 120  # 2 minutes
    concentrations, times = integral_multi_steps(
        concentration,
        u,
        v,
        lon2d,
        lat2d,
        dt,
        n_steps=n_steps,
        deposition_velocity=0.0005,
        diffusion_coeff=15000.0,
        save_interval=4,
    )

    print(f"Simulation time: {times[-1] / 3600:.2f} hours")
    print(f"Initial peak: {concentrations[0].max():.6f}")
    print(f"Final peak: {concentrations[-1].max():.6f}")
    print(f"Mass loss: {100 * (1 - concentrations[-1].sum() / concentrations[0].sum()):.2f}%")
    print()


if __name__ == "__main__":
    # Run all examples
    simple_one_step_example()
    simple_multi_steps_example()
    time_varying_wind_example()

    print("=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
