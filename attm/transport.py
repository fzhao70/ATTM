"""
Transport module for advection, diffusion, and deposition processes.
"""

import numpy as np
from enum import Enum


class AdvectionScheme(Enum):
    """Advection schemes available."""
    UPWIND = "upwind"
    CENTERED = "centered"
    LAX_WENDROFF = "lax_wendroff"


class DiffusionScheme(Enum):
    """Diffusion schemes available."""
    CENTERED = "centered"
    IMPLICIT = "implicit"


def apply_advection(concentration, u, v, dx, dy, dt, scheme=AdvectionScheme.UPWIND):
    """
    Apply advection to concentration field.

    Parameters
    ----------
    concentration : np.ndarray
        Concentration field (ny, nx)
    u : np.ndarray
        Wind velocity in x direction (ny, nx) in m/s
    v : np.ndarray
        Wind velocity in y direction (ny, nx) in m/s
    dx : np.ndarray
        Grid spacing in x direction (ny, nx) in meters
    dy : np.ndarray
        Grid spacing in y direction (ny, nx) in meters
    dt : float
        Time step in seconds
    scheme : AdvectionScheme
        Advection scheme to use

    Returns
    -------
    tendency : np.ndarray
        Concentration tendency due to advection (ny, nx)
    """
    ny, nx = concentration.shape
    tendency = np.zeros_like(concentration)

    if scheme == AdvectionScheme.UPWIND:
        # First-order upwind scheme
        # dC/dx and dC/dy using upwind differences

        # X-direction advection
        for j in range(ny):
            for i in range(nx):
                if u[j, i] > 0:
                    # Wind from left, use backward difference
                    if i > 0:
                        dc_dx = (concentration[j, i] - concentration[j, i-1]) / dx[j, i]
                    else:
                        dc_dx = 0  # Boundary
                else:
                    # Wind from right, use forward difference
                    if i < nx - 1:
                        dc_dx = (concentration[j, i+1] - concentration[j, i]) / dx[j, i]
                    else:
                        dc_dx = 0  # Boundary

                tendency[j, i] -= u[j, i] * dc_dx

        # Y-direction advection
        for j in range(ny):
            for i in range(nx):
                if v[j, i] > 0:
                    # Wind from bottom, use backward difference
                    if j > 0:
                        dc_dy = (concentration[j, i] - concentration[j-1, i]) / dy[j, i]
                    else:
                        dc_dy = 0  # Boundary
                else:
                    # Wind from top, use forward difference
                    if j < ny - 1:
                        dc_dy = (concentration[j+1, i] - concentration[j, i]) / dy[j, i]
                    else:
                        dc_dy = 0  # Boundary

                tendency[j, i] -= v[j, i] * dc_dy

    elif scheme == AdvectionScheme.CENTERED:
        # Second-order centered scheme
        # Interior points
        if nx > 2:
            dc_dx = (concentration[:, 2:] - concentration[:, :-2]) / (2 * dx[:, 1:-1])
            tendency[:, 1:-1] -= u[:, 1:-1] * dc_dx

        if ny > 2:
            dc_dy = (concentration[2:, :] - concentration[:-2, :]) / (2 * dy[1:-1, :])
            tendency[1:-1, :] -= v[1:-1, :] * dc_dy

    elif scheme == AdvectionScheme.LAX_WENDROFF:
        # Lax-Wendroff scheme (second-order in space and time)
        # This is a more complex scheme that's more accurate but can have stability issues

        # X-direction
        if nx > 2:
            # First derivatives
            dc_dx = (concentration[:, 2:] - concentration[:, :-2]) / (2 * dx[:, 1:-1])

            # Second derivatives
            d2c_dx2 = (concentration[:, 2:] - 2*concentration[:, 1:-1] + concentration[:, :-2]) / dx[:, 1:-1]**2

            # Lax-Wendroff correction
            tendency[:, 1:-1] -= u[:, 1:-1] * dc_dx - 0.5 * u[:, 1:-1]**2 * dt * d2c_dx2

        # Y-direction
        if ny > 2:
            dc_dy = (concentration[2:, :] - concentration[:-2, :]) / (2 * dy[1:-1, :])
            d2c_dy2 = (concentration[2:, :] - 2*concentration[1:-1, :] + concentration[:-2, :]) / dy[1:-1, :]**2
            tendency[1:-1, :] -= v[1:-1, :] * dc_dy - 0.5 * v[1:-1, :]**2 * dt * d2c_dy2

    return tendency


def apply_diffusion(concentration, diffusion_coeff, dx, dy, scheme=DiffusionScheme.CENTERED):
    """
    Apply diffusion to concentration field.

    Parameters
    ----------
    concentration : np.ndarray
        Concentration field (ny, nx)
    diffusion_coeff : float or np.ndarray
        Diffusion coefficient in m^2/s (can be scalar or array)
    dx : np.ndarray
        Grid spacing in x direction (ny, nx) in meters
    dy : np.ndarray
        Grid spacing in y direction (ny, nx) in meters
    scheme : DiffusionScheme
        Diffusion scheme to use

    Returns
    -------
    tendency : np.ndarray
        Concentration tendency due to diffusion (ny, nx)
    """
    ny, nx = concentration.shape
    tendency = np.zeros_like(concentration)

    if np.isscalar(diffusion_coeff):
        D = diffusion_coeff * np.ones_like(concentration)
    else:
        D = diffusion_coeff

    if scheme == DiffusionScheme.CENTERED:
        # Second-order centered differences for diffusion
        # d²C/dx²
        if nx > 2:
            d2c_dx2 = np.zeros_like(concentration)
            d2c_dx2[:, 1:-1] = (
                (concentration[:, 2:] - 2*concentration[:, 1:-1] + concentration[:, :-2]) /
                dx[:, 1:-1]**2
            )
            tendency += D * d2c_dx2

        # d²C/dy²
        if ny > 2:
            d2c_dy2 = np.zeros_like(concentration)
            d2c_dy2[1:-1, :] = (
                (concentration[2:, :] - 2*concentration[1:-1, :] + concentration[:-2, :]) /
                dy[1:-1, :]**2
            )
            tendency += D * d2c_dy2

    return tendency


def apply_deposition(concentration, deposition_velocity):
    """
    Apply deposition to concentration field.

    Deposition acts as a first-order loss term: -v_d * C

    Parameters
    ----------
    concentration : np.ndarray
        Concentration field (ny, nx)
    deposition_velocity : float or np.ndarray
        Deposition velocity in m/s (can be scalar or array)

    Returns
    -------
    tendency : np.ndarray
        Concentration tendency due to deposition (ny, nx)
    """
    if np.isscalar(deposition_velocity):
        return -deposition_velocity * concentration
    else:
        return -deposition_velocity * concentration


def apply_source(source_term):
    """
    Apply source/emission term.

    Parameters
    ----------
    source_term : np.ndarray
        Source term (ny, nx) in units of concentration/time

    Returns
    -------
    tendency : np.ndarray
        Concentration tendency due to source (ny, nx)
    """
    return source_term


def apply_boundary_conditions(concentration, boundary_values=None, boundary_type='zero_gradient'):
    """
    Apply boundary conditions to concentration field.

    Parameters
    ----------
    concentration : np.ndarray
        Concentration field (ny, nx)
    boundary_values : dict, optional
        Dictionary with keys 'left', 'right', 'top', 'bottom' containing boundary values
    boundary_type : str
        Type of boundary condition: 'zero_gradient', 'fixed', 'periodic'

    Returns
    -------
    concentration : np.ndarray
        Concentration field with boundary conditions applied
    """
    ny, nx = concentration.shape

    if boundary_type == 'zero_gradient':
        # Neumann boundary conditions (zero gradient)
        concentration[:, 0] = concentration[:, 1]      # left
        concentration[:, -1] = concentration[:, -2]    # right
        concentration[0, :] = concentration[1, :]      # bottom
        concentration[-1, :] = concentration[-2, :]    # top

    elif boundary_type == 'fixed' and boundary_values is not None:
        # Dirichlet boundary conditions (fixed values)
        if 'left' in boundary_values:
            concentration[:, 0] = boundary_values['left']
        if 'right' in boundary_values:
            concentration[:, -1] = boundary_values['right']
        if 'bottom' in boundary_values:
            concentration[0, :] = boundary_values['bottom']
        if 'top' in boundary_values:
            concentration[-1, :] = boundary_values['top']

    elif boundary_type == 'periodic':
        # Periodic boundary conditions
        concentration[:, 0] = concentration[:, -2]
        concentration[:, -1] = concentration[:, 1]
        concentration[0, :] = concentration[-2, :]
        concentration[-1, :] = concentration[1, :]

    return concentration
