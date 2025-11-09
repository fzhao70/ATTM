"""
Grid module for handling 2D atmospheric grids with lon/lat coordinates.
"""

import numpy as np


class Grid2D:
    """
    2D grid for atmospheric transport modeling.

    Parameters
    ----------
    lon2d : np.ndarray
        2D array of longitude values (shape: ny, nx)
    lat2d : np.ndarray
        2D array of latitude values (shape: ny, nx)

    Attributes
    ----------
    lon2d : np.ndarray
        Longitude grid
    lat2d : np.ndarray
        Latitude grid
    ny : int
        Number of grid points in y direction (latitude)
    nx : int
        Number of grid points in x direction (longitude)
    dx : np.ndarray
        Grid spacing in x direction (meters), shape (ny, nx)
    dy : np.ndarray
        Grid spacing in y direction (meters), shape (ny, nx)
    """

    def __init__(self, lon2d, lat2d):
        """Initialize 2D grid with lon/lat coordinates."""
        self.lon2d = np.asarray(lon2d)
        self.lat2d = np.asarray(lat2d)

        if self.lon2d.shape != self.lat2d.shape:
            raise ValueError("lon2d and lat2d must have the same shape")

        if self.lon2d.ndim != 2:
            raise ValueError("lon2d and lat2d must be 2D arrays")

        self.ny, self.nx = self.lon2d.shape

        # Calculate grid spacings
        self._calculate_grid_spacing()

    def _calculate_grid_spacing(self):
        """Calculate grid spacing in meters using haversine formula."""
        # Earth radius in meters
        R = 6371000.0

        # Convert to radians
        lon_rad = np.radians(self.lon2d)
        lat_rad = np.radians(self.lat2d)

        # Calculate dx (spacing in x/longitude direction)
        # Use centered differences where possible
        dx = np.zeros_like(lon_rad)

        # Interior points
        if self.nx > 2:
            dlon = lon_rad[:, 2:] - lon_rad[:, :-2]
            dlat = lat_rad[:, 2:] - lat_rad[:, :-2]
            avg_lat = (lat_rad[:, 2:] + lat_rad[:, :-2]) / 2

            a = np.sin(dlat/2)**2 + np.cos(lat_rad[:, :-2]) * np.cos(lat_rad[:, 2:]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dx[:, 1:-1] = R * c / 2  # Divide by 2 because we used 2-point spacing

        # Boundary points (forward/backward differences)
        if self.nx > 1:
            # Left boundary
            dlon = lon_rad[:, 1] - lon_rad[:, 0]
            dlat = lat_rad[:, 1] - lat_rad[:, 0]
            avg_lat = (lat_rad[:, 0] + lat_rad[:, 1]) / 2
            a = np.sin(dlat/2)**2 + np.cos(lat_rad[:, 0]) * np.cos(lat_rad[:, 1]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dx[:, 0] = R * c

            # Right boundary
            dlon = lon_rad[:, -1] - lon_rad[:, -2]
            dlat = lat_rad[:, -1] - lat_rad[:, -2]
            avg_lat = (lat_rad[:, -2] + lat_rad[:, -1]) / 2
            a = np.sin(dlat/2)**2 + np.cos(lat_rad[:, -2]) * np.cos(lat_rad[:, -1]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dx[:, -1] = R * c

        # Calculate dy (spacing in y/latitude direction)
        dy = np.zeros_like(lat_rad)

        # Interior points
        if self.ny > 2:
            dlon = lon_rad[2:, :] - lon_rad[:-2, :]
            dlat = lat_rad[2:, :] - lat_rad[:-2, :]

            a = np.sin(dlat/2)**2 + np.cos(lat_rad[:-2, :]) * np.cos(lat_rad[2:, :]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dy[1:-1, :] = R * c / 2

        # Boundary points
        if self.ny > 1:
            # Bottom boundary
            dlon = lon_rad[1, :] - lon_rad[0, :]
            dlat = lat_rad[1, :] - lat_rad[0, :]
            a = np.sin(dlat/2)**2 + np.cos(lat_rad[0, :]) * np.cos(lat_rad[1, :]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dy[0, :] = R * c

            # Top boundary
            dlon = lon_rad[-1, :] - lon_rad[-2, :]
            dlat = lat_rad[-1, :] - lat_rad[-2, :]
            a = np.sin(dlat/2)**2 + np.cos(lat_rad[-2, :]) * np.cos(lat_rad[-1, :]) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dy[-1, :] = R * c

        self.dx = dx
        self.dy = dy

    def get_area(self):
        """
        Calculate grid cell areas.

        Returns
        -------
        area : np.ndarray
            Grid cell areas in m^2, shape (ny, nx)
        """
        return self.dx * self.dy

    def __repr__(self):
        return f"Grid2D(nx={self.nx}, ny={self.ny})"
