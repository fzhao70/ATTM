"""
Tests for transport module
"""

import numpy as np
import pytest
from attm.transport import (
    apply_advection,
    apply_diffusion,
    apply_deposition,
    apply_source,
    apply_boundary_conditions,
    AdvectionScheme,
    DiffusionScheme,
)


class TestAdvection:
    """Test advection functions."""

    def setup_method(self):
        """Set up test fixtures."""
        self.nx, self.ny = 20, 15
        self.concentration = np.random.rand(self.ny, self.nx)
        self.u = np.ones((self.ny, self.nx)) * 10.0
        self.v = np.ones((self.ny, self.nx)) * 5.0
        self.dx = np.ones((self.ny, self.nx)) * 1000.0
        self.dy = np.ones((self.ny, self.nx)) * 1000.0
        self.dt = 1.0

    def test_upwind_scheme(self):
        """Test upwind advection scheme."""
        tendency = apply_advection(
            self.concentration,
            self.u,
            self.v,
            self.dx,
            self.dy,
            self.dt,
            scheme=AdvectionScheme.UPWIND
        )

        assert tendency.shape == self.concentration.shape
        assert np.isfinite(tendency).all()

    def test_centered_scheme(self):
        """Test centered advection scheme."""
        tendency = apply_advection(
            self.concentration,
            self.u,
            self.v,
            self.dx,
            self.dy,
            self.dt,
            scheme=AdvectionScheme.CENTERED
        )

        assert tendency.shape == self.concentration.shape
        assert np.isfinite(tendency).all()

    def test_lax_wendroff_scheme(self):
        """Test Lax-Wendroff advection scheme."""
        tendency = apply_advection(
            self.concentration,
            self.u,
            self.v,
            self.dx,
            self.dy,
            self.dt,
            scheme=AdvectionScheme.LAX_WENDROFF
        )

        assert tendency.shape == self.concentration.shape
        assert np.isfinite(tendency).all()

    def test_zero_wind(self):
        """Test advection with zero wind."""
        u_zero = np.zeros_like(self.u)
        v_zero = np.zeros_like(self.v)

        tendency = apply_advection(
            self.concentration,
            u_zero,
            v_zero,
            self.dx,
            self.dy,
            self.dt,
            scheme=AdvectionScheme.UPWIND
        )

        # With zero wind, tendency should be zero
        assert np.allclose(tendency, 0)


class TestDiffusion:
    """Test diffusion functions."""

    def setup_method(self):
        """Set up test fixtures."""
        self.nx, self.ny = 20, 15
        self.concentration = np.random.rand(self.ny, self.nx)
        self.dx = np.ones((self.ny, self.nx)) * 1000.0
        self.dy = np.ones((self.ny, self.nx)) * 1000.0
        self.diffusion_coeff = 100.0

    def test_centered_scheme(self):
        """Test centered diffusion scheme."""
        tendency = apply_diffusion(
            self.concentration,
            self.diffusion_coeff,
            self.dx,
            self.dy,
            scheme=DiffusionScheme.CENTERED
        )

        assert tendency.shape == self.concentration.shape
        assert np.isfinite(tendency).all()

    def test_zero_diffusion(self):
        """Test diffusion with zero coefficient."""
        tendency = apply_diffusion(
            self.concentration,
            0.0,
            self.dx,
            self.dy,
            scheme=DiffusionScheme.CENTERED
        )

        # With zero diffusion, tendency should be zero
        assert np.allclose(tendency, 0)

    def test_spatially_varying_diffusion(self):
        """Test diffusion with spatially varying coefficient."""
        D_array = np.random.rand(self.ny, self.nx) * 100

        tendency = apply_diffusion(
            self.concentration,
            D_array,
            self.dx,
            self.dy,
            scheme=DiffusionScheme.CENTERED
        )

        assert tendency.shape == self.concentration.shape
        assert np.isfinite(tendency).all()


class TestDeposition:
    """Test deposition functions."""

    def test_scalar_deposition(self):
        """Test deposition with scalar velocity."""
        concentration = np.ones((10, 8)) * 2.0
        v_d = 0.01

        tendency = apply_deposition(concentration, v_d)

        expected = -v_d * concentration
        assert np.allclose(tendency, expected)

    def test_array_deposition(self):
        """Test deposition with array velocity."""
        concentration = np.ones((10, 8)) * 2.0
        v_d = np.random.rand(10, 8) * 0.01

        tendency = apply_deposition(concentration, v_d)

        expected = -v_d * concentration
        assert np.allclose(tendency, expected)

    def test_zero_deposition(self):
        """Test deposition with zero velocity."""
        concentration = np.ones((10, 8)) * 2.0
        v_d = 0.0

        tendency = apply_deposition(concentration, v_d)

        assert np.allclose(tendency, 0)


class TestSource:
    """Test source term functions."""

    def test_apply_source(self):
        """Test applying source term."""
        source = np.random.rand(10, 8)

        tendency = apply_source(source)

        assert np.allclose(tendency, source)


class TestBoundaryConditions:
    """Test boundary condition functions."""

    def test_zero_gradient(self):
        """Test zero gradient boundary conditions."""
        concentration = np.random.rand(10, 8)
        result = apply_boundary_conditions(
            concentration.copy(),
            boundary_type='zero_gradient'
        )

        # Check that boundaries are copied from interior
        assert np.allclose(result[:, 0], result[:, 1])
        assert np.allclose(result[:, -1], result[:, -2])
        assert np.allclose(result[0, :], result[1, :])
        assert np.allclose(result[-1, :], result[-2, :])

    def test_fixed_boundaries(self):
        """Test fixed value boundary conditions."""
        concentration = np.random.rand(10, 8)
        boundary_values = {
            'left': 1.0,
            'right': 2.0,
            'bottom': 3.0,
            'top': 4.0,
        }

        result = apply_boundary_conditions(
            concentration.copy(),
            boundary_values=boundary_values,
            boundary_type='fixed'
        )

        assert np.allclose(result[:, 0], 1.0)
        assert np.allclose(result[:, -1], 2.0)
        assert np.allclose(result[0, :], 3.0)
        assert np.allclose(result[-1, :], 4.0)

    def test_periodic_boundaries(self):
        """Test periodic boundary conditions."""
        concentration = np.random.rand(10, 8)
        result = apply_boundary_conditions(
            concentration.copy(),
            boundary_type='periodic'
        )

        # Check periodicity
        assert np.allclose(result[:, 0], result[:, -2])
        assert np.allclose(result[:, -1], result[:, 1])
        assert np.allclose(result[0, :], result[-2, :])
        assert np.allclose(result[-1, :], result[1, :])
