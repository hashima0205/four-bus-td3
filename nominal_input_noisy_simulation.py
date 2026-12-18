"""Nominal initial NN/MC inputs and episode-wise perturbed physical parameters."""
import numpy as np
from main_training_TD3 import JuliaEnv, SolverConvergenceError


class NominalInputNoisySimulationEnv(JuliaEnv):
    """Use nominal equilibrium for initial input, perturbed equilibrium for rollout.

    Later dynamic observations come from the perturbed trajectory; P0/ratio
    input columns retain nominal values. Error draws never enter observations
    a second time. This class is shared by training and standalone MC checks.
    """

    def __init__(self, initial_dynamic_state_mode='nominal', **kwargs):
        if initial_dynamic_state_mode not in ('nominal', 'physical'):
            raise ValueError('Unknown initial dynamic state mode')
        self.initial_dynamic_state_mode = initial_dynamic_state_mode
        super().__init__(**kwargs)
        if self.p0_std != 0 or self.motor_ratio_std != 0:
            raise ValueError('Disable legacy physical noise to avoid double perturbation')

    def _initialize_physics(self, pm, p0, ratio):
        p = self.VSE.CaseParams()
        p.gen.Pm = pm / p.gen.Sbase_sys
        p.load.P0 = p0 / p.gen.Sbase_sys * (1.0 - ratio)
        p.load.Q0 = 0.5 * p.load.P0
        p.load.α, p.load.β = 2.0, 2.0
        p.load.Bs3 = 6.0 + 0.822 * ratio / 0.4
        p.motor.TM = p0 * ratio / p.gen.Sbase_sys
        p.P3, p.Q3 = p.load.P0 + p.motor.TM, 150 / p.gen.Sbase_sys
        env = self.VSE.SimEnv(p)
        self.VSE.reset(env, verbose=False)
        state = self._integrate(env, self.T_pre)
        env.p.line.X14 *= 2
        return env, state

    def _values(self, state, p0, ratio):
        values = self._state_values(state)
        values.extend([self.pm_mw / 100., p0 / 100., ratio])
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite simulation observation')
        return values

    def _state(self, state):
        self.true_observation = self._values(state, self.p0_mw, self.motor_ratio)
        return self._values(state, self.p0_mean, self.nominal_motor_ratio)

    def reset(self):
        if self.case != 1:
            raise ValueError('Nominal-input mode currently supports case 1 only')
        self.initialization_retries_last = 0
        for attempt in range(self.initialization_max_retries + 1):
            self.pm_mw = self.rng.uniform(self.pm_min, self.pm_max)
            self.nominal_motor_ratio = self.rng.uniform(self.motor_ratio_min, self.motor_ratio_max)
            # Preserve the existing scenario RNG draw pattern (legacy SD=0).
            self.rng.normal(0., 0.)
            self.rng.normal(0., 0.)
            try:
                if self.initial_dynamic_state_mode == 'nominal':
                    _, nominal = self._initialize_physics(self.pm_mw, self.p0_mean, self.nominal_motor_ratio)
                    self.nominal_initial_observation = self._values(nominal, self.p0_mean, self.nominal_motor_ratio)
                self.p0_mw = self.p0_mean + self.measurement_rng.normal(0., self.measurement_p0_std)
                self.motor_ratio = float(np.clip(self.nominal_motor_ratio +
                    self.measurement_rng.normal(0., self.measurement_ratio_std), 0., .4))
                self.env, physical = self._initialize_physics(self.pm_mw, self.p0_mw, self.motor_ratio)
                physical_observation = self._state(physical)
                break
            except Exception as exc:
                if 'Nonlinear solver for equilibrium point did not converge' not in str(exc):
                    raise
                if self.check_solver:
                    raise SolverConvergenceError(str(exc).splitlines()[0]) from exc
                if attempt >= self.initialization_max_retries:
                    raise
                self.initialization_retries_last += 1
                self.initialization_retries_total += 1
        self.angle_unsafe = self.slip_unsafe = False
        if self.initial_dynamic_state_mode == 'physical':
            return physical_observation.copy()
        return self.nominal_initial_observation.copy()
