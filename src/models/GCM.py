"""
Coupled Earth System Model
Integrates atmosphere, ocean, land, sea-ice, and biogeochemistry
"""

class GlobalClimateModel:
    def __init__(self, config):
        self.atm = Atmosphere(config['atmosphere'])
        self.ocn = OceanGCM(config['ocean'])
        self.lnd = LandModel(config['land'])
        self.ice = SeaIceModel(config['seaice'])

    def run_simulation(self, years: int, dt: float = 3600):
        """Main time-stepping loop with operator splitting"""
        n_steps = int(years * 365.25 * 24 * 3600 / dt)

        @jax.jit
        def step_fn(carry, step):
            atm_state = ocn_state, lnd_state, ice_state, t = carry

            atm_state = self.atm.fast_physics(atm_state)

            fluxes = self.compute_fluxes(atm_state, ocn_state)
            ocn_state = self.ocn.step(ocn_state, fluxes)

            lnd_state = self.lnd.step(lnd_state, fluxes['precip'], fluxes['swdown'])
            ice_state = self.ice.step(ice_state, fluxes)

            if step % 24 = 0:
                atm_state = self.couple_slow(atm_state, ocn_state, lnd_state, ice_state)
        carry = (self.initial_conditions(), 0)
        result = jax.lax.scan(step_fn, carry, jnp.arrange(n_steps))
        return result