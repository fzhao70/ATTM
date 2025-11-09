"""
Example: Multi-step integration with time-varying wind

This example demonstrates the use of integral_multi_steps to simulate
atmospheric tracer transport over multiple time steps with time-varying winds.
"""

import numpy as np
import matplotlib.pyplot as plt
from attm import integral_multi_steps


def create_gaussian_plume(lon2d, lat2d, center_lon, center_lat, sigma=1.0):
    """Create a Gaussian plume centered at (center_lon, center_lat)."""
    return np.exp(-((lon2d - center_lon)**2 + (lat2d - center_lat)**2) / (2 * sigma**2))


def create_point_source(lon2d, lat2d, source_lon, source_lat, radius=0.3):
    """Create a point source emission."""
    dist = np.sqrt((lon2d - source_lon)**2 + (lat2d - source_lat)**2)
    source = np.zeros_like(lon2d)
    source[dist < radius] = 1.0 / (np.pi * radius**2)  # Normalize
    return source


def main():
    # Create a 2D grid
    print("Creating 2D grid...")
    nx, ny = 100, 80
    lon = np.linspace(-5, 5, nx)
    lat = np.linspace(-4, 4, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # Initial concentration: Small plume at origin
    print("Setting up initial concentration...")
    concentration_initial = create_gaussian_plume(lon2d, lat2d, -3, 0, sigma=0.3)

    # Time parameters
    n_steps = 50
    dt = 120  # Time step: 120 seconds (2 minutes)
    total_time = n_steps * dt
    print(f"Simulating {n_steps} steps, total time = {total_time}s = {total_time/3600:.2f} hours")

    # Create time-varying wind field (rotating wind)
    print("Creating time-varying wind field...")
    u = np.zeros((n_steps, ny, nx))
    v = np.zeros((n_steps, ny, nx))

    for i in range(n_steps):
        angle = 2 * np.pi * i / n_steps  # One full rotation
        wind_speed = 100000.0  # 100 km/s in m/s equivalent
        u[i] = wind_speed * np.cos(angle)
        v[i] = wind_speed * np.sin(angle)

    # Create continuous point source
    print("Setting up continuous point source...")
    source_emission = create_point_source(lon2d, lat2d, -3, 0, radius=0.2)
    source_term = np.zeros((n_steps, ny, nx))
    for i in range(n_steps):
        source_term[i] = source_emission * 0.01  # Emission rate

    # Model parameters
    deposition_velocity = 0.002  # 0.002 m/s deposition
    diffusion_coeff = 30000.0  # 30,000 m²/s diffusion coefficient

    # Integrate multiple time steps
    print("Integrating multiple time steps...")
    concentrations, times = integral_multi_steps(
        concentration_initial,
        u,
        v,
        lon2d,
        lat2d,
        dt,
        n_steps=n_steps,
        deposition_velocity=deposition_velocity,
        diffusion_coeff=diffusion_coeff,
        source_term=source_term,
        advection_scheme='upwind',
        boundary_type='zero_gradient',
        save_interval=5,  # Save every 5 steps
    )

    print(f"Saved {len(concentrations)} concentration fields")

    # Visualize results at different times
    print("Creating visualization...")
    n_snapshots = min(4, len(concentrations))
    indices = np.linspace(0, len(concentrations) - 1, n_snapshots, dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    vmin = 0
    vmax = concentrations.max()

    for idx, i in enumerate(indices):
        ax = axes[idx]
        time_hours = times[i] / 3600

        im = ax.contourf(lon2d, lat2d, concentrations[i], levels=20, cmap='viridis',
                        vmin=vmin, vmax=vmax)
        ax.set_xlabel('Longitude (degrees)')
        ax.set_ylabel('Latitude (degrees)')
        ax.set_title(f'Time = {time_hours:.2f} hours')

        # Show wind field at this time
        step_idx = min(i * 5, n_steps - 1)  # Account for save_interval
        ax.quiver(lon2d[::8, ::8], lat2d[::8, ::8],
                 u[step_idx, ::8, ::8], v[step_idx, ::8, ::8],
                 alpha=0.5, color='white', scale=1e6)

        # Mark source location
        ax.plot(-3, 0, 'r*', markersize=15, label='Source')
        if idx == 0:
            ax.legend()

        plt.colorbar(im, ax=ax, label='Concentration')

    plt.tight_layout()
    plt.savefig('example_multi_steps.png', dpi=150, bbox_inches='tight')
    print("Saved figure to example_multi_steps.png")

    # Plot total mass over time
    print("Creating mass conservation plot...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    total_mass = np.array([c.sum() for c in concentrations])
    ax.plot(times / 3600, total_mass, 'b-', linewidth=2, label='Total Mass')
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Total Mass (integrated concentration)')
    ax.set_title('Mass Evolution Over Time')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig('example_multi_steps_mass.png', dpi=150, bbox_inches='tight')
    print("Saved mass plot to example_multi_steps_mass.png")

    # Print statistics
    print("\nStatistics:")
    print(f"Initial total mass: {concentrations[0].sum():.6f}")
    print(f"Final total mass: {concentrations[-1].sum():.6f}")
    print(f"Maximum concentration: {concentrations.max():.6f}")
    print(f"Time of maximum: {times[concentrations.max(axis=(1,2)).argmax()] / 3600:.2f} hours")


if __name__ == "__main__":
    main()
