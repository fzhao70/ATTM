"""
Example: Single time step integration

This example demonstrates the use of integral_one_step to simulate
atmospheric tracer transport for a single time step.
"""

import numpy as np
import matplotlib.pyplot as plt
from attm import integral_one_step


def create_gaussian_plume(lon2d, lat2d, center_lon, center_lat, sigma=1.0):
    """Create a Gaussian plume centered at (center_lon, center_lat)."""
    return np.exp(-((lon2d - center_lon)**2 + (lat2d - center_lat)**2) / (2 * sigma**2))


def main():
    # Create a 2D grid
    print("Creating 2D grid...")
    nx, ny = 100, 80
    lon = np.linspace(-5, 5, nx)
    lat = np.linspace(-4, 4, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # Initial concentration: Gaussian plume at origin
    print("Setting up initial concentration...")
    concentration_initial = create_gaussian_plume(lon2d, lat2d, 0, 0, sigma=0.5)

    # Wind field: uniform eastward wind with slight northward component
    print("Setting up wind field...")
    u = np.ones_like(lon2d) * 100000.0  # 100 km/s eastward (in m/s equivalent)
    v = np.ones_like(lat2d) * 50000.0   # 50 km/s northward

    # Model parameters
    dt = 60  # Time step: 60 seconds
    deposition_velocity = 0.001  # 0.001 m/s deposition
    diffusion_coeff = 50000.0  # 50,000 m²/s diffusion coefficient

    # Integrate one time step
    print("Integrating one time step...")
    concentration_final = integral_one_step(
        concentration_initial,
        u,
        v,
        lon2d,
        lat2d,
        dt,
        deposition_velocity=deposition_velocity,
        diffusion_coeff=diffusion_coeff,
        advection_scheme='upwind',
        boundary_type='zero_gradient',
    )

    # Visualize results
    print("Creating visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Initial concentration
    im1 = axes[0].contourf(lon2d, lat2d, concentration_initial, levels=20, cmap='viridis')
    axes[0].set_xlabel('Longitude (degrees)')
    axes[0].set_ylabel('Latitude (degrees)')
    axes[0].set_title('Initial Concentration')
    axes[0].quiver(lon2d[::8, ::8], lat2d[::8, ::8], u[::8, ::8], v[::8, ::8],
                   alpha=0.5, color='white', scale=1e6)
    plt.colorbar(im1, ax=axes[0], label='Concentration')

    # Final concentration
    im2 = axes[1].contourf(lon2d, lat2d, concentration_final, levels=20, cmap='viridis')
    axes[1].set_xlabel('Longitude (degrees)')
    axes[1].set_ylabel('Latitude (degrees)')
    axes[1].set_title(f'Concentration after {dt}s')
    axes[1].quiver(lon2d[::8, ::8], lat2d[::8, ::8], u[::8, ::8], v[::8, ::8],
                   alpha=0.5, color='white', scale=1e6)
    plt.colorbar(im2, ax=axes[1], label='Concentration')

    plt.tight_layout()
    plt.savefig('example_one_step.png', dpi=150, bbox_inches='tight')
    print("Saved figure to example_one_step.png")

    # Print statistics
    print("\nStatistics:")
    print(f"Initial total mass: {concentration_initial.sum():.6f}")
    print(f"Final total mass: {concentration_final.sum():.6f}")
    print(f"Mass change: {(concentration_final.sum() - concentration_initial.sum()):.6f}")
    print(f"Mass change (%): {100 * (concentration_final.sum() - concentration_initial.sum()) / concentration_initial.sum():.2f}%")


if __name__ == "__main__":
    main()
