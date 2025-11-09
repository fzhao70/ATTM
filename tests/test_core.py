"""
Tests for core module
"""

import numpy as np
import pytest
from attm import integral_one_step, integral_multi_steps


class TestIntegralOneStep:
    """Test integral_one_step function."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a simple grid
        self.nx, self.ny = 20, 15
        lon = np.linspace(0, 10, self.nx)
        lat = np.linspace(0, 8, self.ny)
        self.lon2d, self.lat2d = np.meshgrid(lon, lat)

        # Simple Gaussian initial condition
        self.concentration = np.exp(-((self.lon2d - 5)**2 + (self.lat2d - 4)**2) / 2)

        # Simple wind field
        self.u = np.ones_like(self.lon2d) * 50000.0
        self.v = np.zeros_like(self.lat2d)

        # Time step
        self.dt = 60

    def test_basic_integration(self):
        """Test basic integration without errors."""
        result = integral_one_step(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt
        )

        assert result.shape == self.concentration.shape
        assert np.all(result >= 0)  # Concentrations should be non-negative

    def test_with_deposition(self):
        """Test integration with deposition."""
        result = integral_one_step(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            deposition_velocity=0.01
        )

        # With deposition, total mass should decrease
        assert result.sum() < self.concentration.sum()

    def test_with_diffusion(self):
        """Test integration with diffusion."""
        result = integral_one_step(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            diffusion_coeff=10000.0
        )

        # Peak should decrease with diffusion
        assert result.max() <= self.concentration.max()

    def test_with_source(self):
        """Test integration with source term."""
        source = np.zeros_like(self.concentration)
        source[self.ny // 2, self.nx // 2] = 1.0

        result = integral_one_step(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            source_term=source
        )

        # Total mass should increase with source
        assert result.sum() > self.concentration.sum()

    def test_invalid_inputs(self):
        """Test that invalid inputs raise errors."""
        # 1D concentration
        with pytest.raises(ValueError, match="2D array"):
            integral_one_step(
                np.ones(10),
                self.u,
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt
            )

        # Mismatched shapes
        with pytest.raises(ValueError, match="same shape"):
            integral_one_step(
                self.concentration,
                self.u[:5, :5],
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt
            )

        # Negative dt
        with pytest.raises(ValueError, match="positive"):
            integral_one_step(
                self.concentration,
                self.u,
                self.v,
                self.lon2d,
                self.lat2d,
                -10
            )

    def test_different_advection_schemes(self):
        """Test different advection schemes."""
        schemes = ['upwind', 'centered', 'lax_wendroff']

        for scheme in schemes:
            result = integral_one_step(
                self.concentration,
                self.u,
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt,
                advection_scheme=scheme
            )

            assert result.shape == self.concentration.shape
            assert np.all(result >= 0)

    def test_boundary_conditions(self):
        """Test different boundary conditions."""
        boundary_types = ['zero_gradient', 'periodic']

        for boundary_type in boundary_types:
            result = integral_one_step(
                self.concentration,
                self.u,
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt,
                boundary_type=boundary_type
            )

            assert result.shape == self.concentration.shape

    def test_mass_conservation_no_deposition(self):
        """Test approximate mass conservation without deposition or diffusion."""
        # Zero wind for simplicity
        u_zero = np.zeros_like(self.lon2d)
        v_zero = np.zeros_like(self.lat2d)

        result = integral_one_step(
            self.concentration,
            u_zero,
            v_zero,
            self.lon2d,
            self.lat2d,
            self.dt,
            deposition_velocity=0.0,
            diffusion_coeff=0.0
        )

        # Mass should be conserved (within numerical tolerance)
        initial_mass = self.concentration.sum()
        final_mass = result.sum()
        assert np.abs(final_mass - initial_mass) / initial_mass < 0.01


class TestIntegralMultiSteps:
    """Test integral_multi_steps function."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a simple grid
        self.nx, self.ny = 20, 15
        lon = np.linspace(0, 10, self.nx)
        lat = np.linspace(0, 8, self.ny)
        self.lon2d, self.lat2d = np.meshgrid(lon, lat)

        # Simple Gaussian initial condition
        self.concentration = np.exp(-((self.lon2d - 5)**2 + (self.lat2d - 4)**2) / 2)

        # Simple wind field
        self.u = np.ones((self.ny, self.nx)) * 50000.0
        self.v = np.zeros((self.ny, self.nx))

        # Time parameters
        self.dt = 60
        self.n_steps = 10

    def test_basic_multi_step(self):
        """Test basic multi-step integration."""
        concentrations, times = integral_multi_steps(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps
        )

        # Check output shapes
        assert len(concentrations) == self.n_steps + 1  # Including initial
        assert len(times) == self.n_steps + 1
        assert concentrations[0].shape == self.concentration.shape

        # Check time values
        assert times[0] == 0
        assert times[-1] == self.n_steps * self.dt

    def test_with_save_interval(self):
        """Test multi-step with save interval."""
        save_interval = 3
        concentrations, times = integral_multi_steps(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps,
            save_interval=save_interval
        )

        expected_saves = 1 + self.n_steps // save_interval
        assert len(concentrations) == expected_saves
        assert len(times) == expected_saves

    def test_time_varying_wind(self):
        """Test with time-varying wind field."""
        # Create time-varying wind
        u_3d = np.zeros((self.n_steps, self.ny, self.nx))
        v_3d = np.zeros((self.n_steps, self.ny, self.nx))

        for i in range(self.n_steps):
            u_3d[i] = 50000.0 * np.cos(2 * np.pi * i / self.n_steps)
            v_3d[i] = 50000.0 * np.sin(2 * np.pi * i / self.n_steps)

        concentrations, times = integral_multi_steps(
            self.concentration,
            u_3d,
            v_3d,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps
        )

        assert len(concentrations) == self.n_steps + 1

    def test_time_varying_deposition(self):
        """Test with time-varying deposition velocity."""
        # Create time-varying deposition
        dep_vel = np.zeros((self.n_steps, self.ny, self.nx))
        for i in range(self.n_steps):
            dep_vel[i] = 0.001 * (1 + 0.5 * np.sin(2 * np.pi * i / self.n_steps))

        concentrations, times = integral_multi_steps(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps,
            deposition_velocity=dep_vel
        )

        assert len(concentrations) == self.n_steps + 1

    def test_time_varying_source(self):
        """Test with time-varying source term."""
        # Create time-varying source
        source = np.zeros((self.n_steps, self.ny, self.nx))
        source[:, self.ny // 2, self.nx // 2] = 0.1

        concentrations, times = integral_multi_steps(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps,
            source_term=source
        )

        # Mass should increase due to source
        assert concentrations[-1].sum() > concentrations[0].sum()

    def test_invalid_inputs(self):
        """Test that invalid inputs raise errors."""
        # Mismatched time dimensions
        u_3d = np.ones((5, self.ny, self.nx))  # Wrong n_steps
        with pytest.raises(ValueError):
            integral_multi_steps(
                self.concentration,
                u_3d,
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt,
                n_steps=self.n_steps
            )

        # 2D u without n_steps
        with pytest.raises(ValueError, match="n_steps must be provided"):
            integral_multi_steps(
                self.concentration,
                self.u,
                self.v,
                self.lon2d,
                self.lat2d,
                self.dt
            )

    def test_monotonic_time(self):
        """Test that time values are monotonically increasing."""
        concentrations, times = integral_multi_steps(
            self.concentration,
            self.u,
            self.v,
            self.lon2d,
            self.lat2d,
            self.dt,
            n_steps=self.n_steps
        )

        # Check monotonicity
        assert np.all(np.diff(times) > 0)
