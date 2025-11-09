"""
Tests for grid module
"""

import numpy as np
import pytest
from attm.grid import Grid2D


class TestGrid2D:
    """Test Grid2D class."""

    def test_init_valid_grid(self):
        """Test initialization with valid inputs."""
        nx, ny = 10, 8
        lon = np.linspace(0, 10, nx)
        lat = np.linspace(0, 8, ny)
        lon2d, lat2d = np.meshgrid(lon, lat)

        grid = Grid2D(lon2d, lat2d)

        assert grid.nx == nx
        assert grid.ny == ny
        assert grid.lon2d.shape == (ny, nx)
        assert grid.lat2d.shape == (ny, nx)

    def test_init_mismatched_shapes(self):
        """Test that mismatched lon/lat shapes raise ValueError."""
        lon2d = np.ones((10, 8))
        lat2d = np.ones((10, 9))

        with pytest.raises(ValueError, match="same shape"):
            Grid2D(lon2d, lat2d)

    def test_init_1d_arrays(self):
        """Test that 1D arrays raise ValueError."""
        lon = np.linspace(0, 10, 10)
        lat = np.linspace(0, 8, 10)

        with pytest.raises(ValueError, match="2D arrays"):
            Grid2D(lon, lat)

    def test_grid_spacing(self):
        """Test grid spacing calculation."""
        nx, ny = 10, 8
        lon = np.linspace(0, 10, nx)
        lat = np.linspace(0, 8, ny)
        lon2d, lat2d = np.meshgrid(lon, lat)

        grid = Grid2D(lon2d, lat2d)

        # Check that dx and dy are positive
        assert np.all(grid.dx > 0)
        assert np.all(grid.dy > 0)

        # Check shapes
        assert grid.dx.shape == (ny, nx)
        assert grid.dy.shape == (ny, nx)

    def test_get_area(self):
        """Test grid cell area calculation."""
        nx, ny = 10, 8
        lon = np.linspace(0, 10, nx)
        lat = np.linspace(0, 8, ny)
        lon2d, lat2d = np.meshgrid(lon, lat)

        grid = Grid2D(lon2d, lat2d)
        area = grid.get_area()

        # Check that areas are positive
        assert np.all(area > 0)

        # Check shape
        assert area.shape == (ny, nx)

    def test_repr(self):
        """Test string representation."""
        nx, ny = 10, 8
        lon = np.linspace(0, 10, nx)
        lat = np.linspace(0, 8, ny)
        lon2d, lat2d = np.meshgrid(lon, lat)

        grid = Grid2D(lon2d, lat2d)
        repr_str = repr(grid)

        assert "Grid2D" in repr_str
        assert str(nx) in repr_str
        assert str(ny) in repr_str
