"""
Ocean General Circulation Model with biogeochemistry
Implements MOM6-like primitive euations with eddy parameterization
"""

class OceanGCM:
    def __init__(self, config):
        self.nz = config['depth_layers']
        self.nx, self.ny = 1440, 1080
        self.dt = 3600 * ureg.s

    @jax.jit
    def ocean_step(self, state, atm_fluxes):
        """
        Ocean primitive equations with GM90 eddy closure
        """
        u, v, T, S, h = state

        pgrad_x = self.montgomery_potential(T, S, h)
        pgrad_y = self.montgomery_potential(T, S, h)

        du_dt = -∇·(u⊗u) - f×v - ∂p∂x/ρ + ∂/∂z(κ∂u∂z) + ∇⁴u
        dv_dt = -∇·(v⊗v) + f×u - ∂p∂y/ρ + ∂/∂z(κ∂v∂z) + ∇⁴v

         κ_iso = self.gm90_diffusivity(h)
        dT_dt = -∇·(uT) + ∂/∂z(κ∂T∂z) + ∂/∂σ(κ_iso ∂T∂σ)
        dS_dt = -∇·(uS) + ∂/∂z(κ∂S∂z) + ∂/∂σ(κ_iso ∂S∂σ)

        dh_dt = -∇·(hu) + atm_precip - evap

        return jnp.stack([du_dt, dv_dt, dT_dt, dS_dt, dh_dt])
    
    def biogeochemistry(self, T, S, light, nutrients):
        """NPZD model with iron limitation"""

        C_N = 6.625
        NO3_to_P = 16

        dNO3_dt = -μ * P * NO3/(Km + NO3) + reminer
        dPO4_dt = dNO3_dt / NO3_to_P
        dP_dt = μ * P * NO3/(Km + NO3) - mort * P - grazing
        dZ_dt = Y * grazing - mort_Z * Z

        return jnp.stack([dNO3_dt, dPO4_dt, dP_dt, dZ_dt])