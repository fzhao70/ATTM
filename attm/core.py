"""
Core module containing the main API functions for atmospheric tracer transport.
"""

import numpy as np
from .grid import Grid2D
from .transport import (
    apply_advection,
    apply_diffusion,
    apply_deposition,
    apply_source,
    apply_boundary_conditions,
    AdvectionScheme,
    DiffusionScheme,
)


def integral_one_step(
    concentration,
    u,
    v,
    lon2d,
    lat2d,
    dt,
    deposition_velocity=0.0,
    diffusion_coeff=0.0,
    source_term=None,
    advection_scheme='upwind',
    diffusion_scheme='centered',
    boundary_type='zero_gradient',
    boundary_values=None,
):
    """
    Integrate atmospheric tracer transport for one time step.

    This function solves the 2D advection-diffusion-deposition equation:
    ∂C/∂t + u·∂C/∂x + v·∂C/∂y = D·∇²C - v_d·C + S

    where:
    - C is the tracer concentration
    - u, v are wind velocities
    - D is diffusion coefficient
    - v_d is deposition velocity
    - S is source term

    Parameters
    ----------
    concentration : np.ndarray
        Initial concentration field, shape (ny, nx)
    u : np.ndarray
        Wind velocity in x (longitude) direction, shape (ny, nx), in m/s
    v : np.ndarray
        Wind velocity in y (latitude) direction, shape (ny, nx), in m/s
    lon2d : np.ndarray
        2D array of longitude values, shape (ny, nx), in degrees
    lat2d : np.ndarray
        2D array of latitude values, shape (ny, nx), in degrees
    dt : float
        Time step in seconds
    deposition_velocity : float or np.ndarray, optional
        Deposition velocity in m/s (default: 0.0)
    diffusion_coeff : float or np.ndarray, optional
        Diffusion coefficient in m²/s (default: 0.0)
    source_term : np.ndarray, optional
        Source/emission term, shape (ny, nx), in concentration/time units (default: None)
    advection_scheme : str, optional
        Advection scheme: 'upwind', 'centered', or 'lax_wendroff' (default: 'upwind')
    diffusion_scheme : str, optional
        Diffusion scheme: 'centered' or 'implicit' (default: 'centered')
    boundary_type : str, optional
        Boundary condition type: 'zero_gradient', 'fixed', or 'periodic' (default: 'zero_gradient')
    boundary_values : dict, optional
        Boundary values for 'fixed' boundary type (default: None)

    Returns
    -------
    concentration_new : np.ndarray
        Updated concentration field after one time step, shape (ny, nx)

    Examples
    --------
    >>> import numpy as np
    >>> from attm import integral_one_step
    >>>
    >>> # Create a simple grid
    >>> nx, ny = 50, 40
    >>> lon = np.linspace(0, 10, nx)
    >>> lat = np.linspace(0, 8, ny)
    >>> lon2d, lat2d = np.meshgrid(lon, lat)
    >>>
    >>> # Initial concentration (Gaussian plume)
    >>> x0, y0 = 5, 4
    >>> concentration = np.exp(-((lon2d - x0)**2 + (lat2d - y0)**2) / 2)
    >>>
    >>> # Wind field (uniform eastward)
    >>> u = np.ones_like(lon2d) * 5.0  # 5 m/s eastward
    >>> v = np.zeros_like(lat2d)
    >>>
    >>> # Integrate one step
    >>> dt = 60  # 60 seconds
    >>> concentration_new = integral_one_step(
    ...     concentration, u, v, lon2d, lat2d, dt,
    ...     deposition_velocity=0.001,
    ...     diffusion_coeff=100.0
    ... )
    """
    # Convert inputs to numpy arrays
    concentration = np.asarray(concentration, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    lon2d = np.asarray(lon2d, dtype=np.float64)
    lat2d = np.asarray(lat2d, dtype=np.float64)

    # Validate inputs
    if concentration.ndim != 2:
        raise ValueError("concentration must be a 2D array")
    if u.shape != concentration.shape or v.shape != concentration.shape:
        raise ValueError("u and v must have the same shape as concentration")
    if lon2d.shape != concentration.shape or lat2d.shape != concentration.shape:
        raise ValueError("lon2d and lat2d must have the same shape as concentration")
    if dt <= 0:
        raise ValueError("dt must be positive")

    # Create grid
    grid = Grid2D(lon2d, lat2d)

    # Map scheme names to enums
    advection_scheme_map = {
        'upwind': AdvectionScheme.UPWIND,
        'centered': AdvectionScheme.CENTERED,
        'lax_wendroff': AdvectionScheme.LAX_WENDROFF,
    }
    diffusion_scheme_map = {
        'centered': DiffusionScheme.CENTERED,
        'implicit': DiffusionScheme.IMPLICIT,
    }

    adv_scheme = advection_scheme_map.get(advection_scheme.lower(), AdvectionScheme.UPWIND)
    diff_scheme = diffusion_scheme_map.get(diffusion_scheme.lower(), DiffusionScheme.CENTERED)

    # Initialize tendency
    tendency = np.zeros_like(concentration)

    # Apply advection
    tendency += apply_advection(concentration, u, v, grid.dx, grid.dy, dt, scheme=adv_scheme)

    # Apply diffusion
    if diffusion_coeff > 0 or (isinstance(diffusion_coeff, np.ndarray) and np.any(diffusion_coeff > 0)):
        tendency += apply_diffusion(concentration, diffusion_coeff, grid.dx, grid.dy, scheme=diff_scheme)

    # Apply deposition
    if deposition_velocity > 0 or (isinstance(deposition_velocity, np.ndarray) and np.any(deposition_velocity > 0)):
        tendency += apply_deposition(concentration, deposition_velocity)

    # Apply source term
    if source_term is not None:
        source_term = np.asarray(source_term, dtype=np.float64)
        if source_term.shape != concentration.shape:
            raise ValueError("source_term must have the same shape as concentration")
        tendency += apply_source(source_term)

    # Update concentration using forward Euler method
    concentration_new = concentration + dt * tendency

    # Ensure non-negative concentrations
    concentration_new = np.maximum(concentration_new, 0.0)

    # Apply boundary conditions
    concentration_new = apply_boundary_conditions(
        concentration_new,
        boundary_values=boundary_values,
        boundary_type=boundary_type
    )

    return concentration_new


def integral_multi_steps(
    concentration_initial,
    u,
    v,
    lon2d,
    lat2d,
    dt,
    n_steps=None,
    deposition_velocity=0.0,
    diffusion_coeff=0.0,
    source_term=None,
    advection_scheme='upwind',
    diffusion_scheme='centered',
    boundary_type='zero_gradient',
    boundary_values=None,
    save_interval=1,
):
    """
    Integrate atmospheric tracer transport for multiple time steps.

    Parameters
    ----------
    concentration_initial : np.ndarray
        Initial concentration field, shape (ny, nx)
    u : np.ndarray
        Wind velocity in x direction. Can be:
        - 2D array (ny, nx): constant in time
        - 3D array (n_steps, ny, nx): time-varying
        Units: m/s
    v : np.ndarray
        Wind velocity in y direction. Can be:
        - 2D array (ny, nx): constant in time
        - 3D array (n_steps, ny, nx): time-varying
        Units: m/s
    lon2d : np.ndarray
        2D array of longitude values, shape (ny, nx), in degrees
    lat2d : np.ndarray
        2D array of latitude values, shape (ny, nx), in degrees
    dt : float
        Time step in seconds
    n_steps : int, optional
        Number of time steps. If not provided, inferred from u/v dimensions
    deposition_velocity : float, np.ndarray, or array-like, optional
        Deposition velocity in m/s. Can be:
        - Scalar: constant in space and time
        - 2D array (ny, nx): spatially varying, constant in time
        - 3D array (n_steps, ny, nx): spatially and temporally varying
        (default: 0.0)
    diffusion_coeff : float or np.ndarray, optional
        Diffusion coefficient in m²/s (default: 0.0)
    source_term : np.ndarray, optional
        Source/emission term. Can be:
        - 2D array (ny, nx): constant in time
        - 3D array (n_steps, ny, nx): time-varying
        Units: concentration/time (default: None)
    advection_scheme : str, optional
        Advection scheme: 'upwind', 'centered', or 'lax_wendroff' (default: 'upwind')
    diffusion_scheme : str, optional
        Diffusion scheme: 'centered' or 'implicit' (default: 'centered')
    boundary_type : str, optional
        Boundary condition type: 'zero_gradient', 'fixed', or 'periodic' (default: 'zero_gradient')
    boundary_values : dict, optional
        Boundary values for 'fixed' boundary type (default: None)
    save_interval : int, optional
        Save concentration every N steps (default: 1 saves all steps)

    Returns
    -------
    concentrations : np.ndarray
        Concentration fields at saved time steps, shape (n_saved_steps, ny, nx)
    times : np.ndarray
        Time values at saved time steps in seconds, shape (n_saved_steps,)

    Examples
    --------
    >>> import numpy as np
    >>> from attm import integral_multi_steps
    >>>
    >>> # Create grid
    >>> nx, ny = 50, 40
    >>> lon = np.linspace(0, 10, nx)
    >>> lat = np.linspace(0, 8, ny)
    >>> lon2d, lat2d = np.meshgrid(lon, lat)
    >>>
    >>> # Initial concentration
    >>> concentration = np.exp(-((lon2d - 5)**2 + (lat2d - 4)**2) / 2)
    >>>
    >>> # Time-varying wind (e.g., diurnal cycle)
    >>> n_steps = 100
    >>> u = np.zeros((n_steps, ny, nx))
    >>> v = np.zeros((n_steps, ny, nx))
    >>> for i in range(n_steps):
    ...     u[i] = 5.0 * np.sin(2 * np.pi * i / 24)  # Diurnal wind
    >>>
    >>> # Integrate
    >>> dt = 3600  # 1 hour
    >>> concentrations, times = integral_multi_steps(
    ...     concentration, u, v, lon2d, lat2d, dt,
    ...     deposition_velocity=0.001,
    ...     save_interval=10  # Save every 10 steps
    ... )
    """
    # Convert inputs to numpy arrays
    concentration_initial = np.asarray(concentration_initial, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    lon2d = np.asarray(lon2d, dtype=np.float64)
    lat2d = np.asarray(lat2d, dtype=np.float64)

    # Validate initial concentration
    if concentration_initial.ndim != 2:
        raise ValueError("concentration_initial must be a 2D array")

    ny, nx = concentration_initial.shape

    # Determine number of steps
    if u.ndim == 3:
        if n_steps is None:
            n_steps = u.shape[0]
        elif n_steps != u.shape[0]:
            raise ValueError("n_steps does not match u time dimension")
    elif u.ndim == 2:
        if n_steps is None:
            raise ValueError("n_steps must be provided when u is 2D")
        # Expand u to 3D
        u = np.repeat(u[np.newaxis, :, :], n_steps, axis=0)
    else:
        raise ValueError("u must be 2D or 3D array")

    if v.ndim == 3:
        if v.shape[0] != n_steps:
            raise ValueError("v time dimension does not match n_steps")
    elif v.ndim == 2:
        # Expand v to 3D
        v = np.repeat(v[np.newaxis, :, :], n_steps, axis=0)
    else:
        raise ValueError("v must be 2D or 3D array")

    # Validate shapes
    if u.shape[1:] != (ny, nx) or v.shape[1:] != (ny, nx):
        raise ValueError("u and v spatial dimensions must match concentration")
    if lon2d.shape != (ny, nx) or lat2d.shape != (ny, nx):
        raise ValueError("lon2d and lat2d must have shape (ny, nx)")

    # Handle deposition velocity
    if np.isscalar(deposition_velocity):
        dep_vel = deposition_velocity
        dep_vel_array = None
    else:
        deposition_velocity = np.asarray(deposition_velocity, dtype=np.float64)
        if deposition_velocity.ndim == 2:
            dep_vel_array = np.repeat(deposition_velocity[np.newaxis, :, :], n_steps, axis=0)
        elif deposition_velocity.ndim == 3:
            if deposition_velocity.shape[0] != n_steps:
                raise ValueError("deposition_velocity time dimension must match n_steps")
            dep_vel_array = deposition_velocity
        else:
            raise ValueError("deposition_velocity must be scalar, 2D, or 3D array")
        dep_vel = None

    # Handle source term
    if source_term is not None:
        source_term = np.asarray(source_term, dtype=np.float64)
        if source_term.ndim == 2:
            source_array = np.repeat(source_term[np.newaxis, :, :], n_steps, axis=0)
        elif source_term.ndim == 3:
            if source_term.shape[0] != n_steps:
                raise ValueError("source_term time dimension must match n_steps")
            source_array = source_term
        else:
            raise ValueError("source_term must be 2D or 3D array")
    else:
        source_array = None

    # Calculate number of saved steps
    n_saved = (n_steps + save_interval - 1) // save_interval + 1  # Include initial condition

    # Preallocate output arrays
    concentrations = np.zeros((n_saved, ny, nx), dtype=np.float64)
    times = np.zeros(n_saved, dtype=np.float64)

    # Save initial condition
    concentrations[0] = concentration_initial
    times[0] = 0.0

    # Current concentration
    concentration = concentration_initial.copy()

    # Time integration loop
    save_idx = 1
    for step in range(n_steps):
        # Get current time-dependent fields
        u_current = u[step]
        v_current = v[step]

        if dep_vel_array is not None:
            dep_vel_current = dep_vel_array[step]
        else:
            dep_vel_current = dep_vel

        if source_array is not None:
            source_current = source_array[step]
        else:
            source_current = None

        # Integrate one step
        concentration = integral_one_step(
            concentration,
            u_current,
            v_current,
            lon2d,
            lat2d,
            dt,
            deposition_velocity=dep_vel_current,
            diffusion_coeff=diffusion_coeff,
            source_term=source_current,
            advection_scheme=advection_scheme,
            diffusion_scheme=diffusion_scheme,
            boundary_type=boundary_type,
            boundary_values=boundary_values,
        )

        # Save if needed
        if (step + 1) % save_interval == 0 and save_idx < n_saved:
            concentrations[save_idx] = concentration
            times[save_idx] = (step + 1) * dt
            save_idx += 1

    return concentrations[:save_idx], times[:save_idx]
