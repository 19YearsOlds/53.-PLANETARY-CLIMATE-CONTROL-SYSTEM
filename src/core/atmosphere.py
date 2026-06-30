import jax
import jax.numpy as jnp
from pint import UnitRegistry
import xarray as xr
from typing import Tuple, Dict, Any
import numpy as np

ureg = UnitRegistry()

class Atmosphere:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.nz = config['layers']
        self.dt = config['time_step'] * ureg.s

        self.nlat = 1024
        self.nlon = 2048
        self.nsph = self.nlat * self.nlon

        self.state_shape = (5, self.nz, self.nlat, self.nlon)

    @jax.jit
    def primative_equations_step(
        self,
        state: jnp.ndarray,
        forcing: jnp.ndarray,
        topography: jnp.ndarray
    )    Tuple[jnp.ndarray, Dict[str, float]]:

        u, v, T, q, ps = state

        dudx, dudy = self.grad_lonlat(u)
        dvdx, dvdy = self.grad_lonlat(v)

        f = 2 * 7.2921e-1 * jnp.sin(jnp.deg2rad(self.lat_grad))

        du_dt = -u * dudx - v * dudy - f * v - (1/p0) * ∂p∂x + ν∇²u
        dv_dt = -u * dvdx - v * dvdy + f * u - (1/p0) * ∂p∂y + ν∇²v

        dT_dt = -u * ∂T∂x - v * ∂T∂y - ω * ∂T∂p + Q_rad + Q_cond + κ∇²T

        ∂p∂t = -∇·(ρ u) - ∂(ρ ω)∂p

        dq_dt = -u * ∂q∂x - v * ∂q∂y - ω * ∂q∂p + Evap - Precip + D∇²q

        new_state = jnp.stack([du_dt, dv_dt, dT_dt, dq_dt, ∂p∂t])
                               
        diagnostics = {
            'KE': jnp.mean(u**2 + v**2),
            'EC': jnp.mean(T**2),
            'PSE': jnp.mean(ps**2)
        }

        return new_state, diagnostics

    def radiative_transfer(self, T: jnp.ndarray, q: jnp.ndarray, aerosols: jnp.ndarray) jnp.ndarray:
        """
        Two-stream radiative transfer with aerosol-cloud-radiation interactions
        """

        LW_flux = self.rrtmg_lw(T, q, aerosols)

        Q_rad = (SW_flux + LW_flux) / (p0 * Cp)
        return Q_rad

    @staticmethod
    @jax.jit
    def moist_convection_closure(w, q, T):
        """Zhang-McFarlane convection scheme"""
        Cape = self.calculate_cape(T, q)
        w_conv = jnp.where(CAPE > 100 * ureg.j/kg, -0.1 * CAPE/1000, 0)
        return w_conv