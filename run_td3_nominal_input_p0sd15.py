"""Fresh 1M run: nominal initial inputs, episode-wise P0 SD15/ratio SD0.05."""
from run_td3_measurement_legacy7_1m import ROOT
import argparse
import json
from pathlib import Path

BASE = ROOT / 'logs/TD3/case1/nominal_input_p0sd15_r200k_u30_1m'


def configuration():
    from main_training_TD3 import default_config, apply_state_profile
    c = default_config()
    c.update(seed=11, episodes=1000000, num_workers=36,
             state_profile='legacy7', hidden_units_override=[32, 32],
             actor_learning_rate=1e-5, critic_learning_rate=1e-4,
             replay_memory_size=200000, replay_memory_min=2000, minibatch_size=64,
             updates_per_transition=1/30, twin_target_mode='mean', refresh_frequency=100,
             save_freq=100000, p0_std=0., motor_ratio_std=0.,
             measurement_p0_std=15., measurement_ratio_std=.05,
             parameter_mode='nominal_input_noisy_simulation', log_dir=str(BASE),
             nominal_initial_state='Equilibrium and pre-fault evolution from unperturbed P0/ratio',
             simulation_initial_state='Separate equilibrium and pre-fault evolution with perturbed P0/ratio',
             perturbation_frequency='Once per initialization attempt; held for episode',
             observation_parameters='Nominal P0/ratio on every step; no additional observation noise',
             mc_conditioning='Group physical terminal labels by nominal initial 7-state input',
             random_streams='Scenario: seed+10000*(worker+1); errors: scenario seed+1000000000')
    return apply_state_profile(c)


def verify(c):
    import numpy as np
    import torch
    from nominal_input_noisy_simulation import NominalInputNoisySimulationEnv
    from main_training_TD3 import TD3, JuliaEnv
    from td3_time import encode_time
    torch.set_num_threads(1)
    names = ['V4','Eqp','Xoxl','time_remaining','Pm_pu','P0_pu','motor_ratio']
    assert c['state_names'] == names and c['hidden_units'] == [32,32]
    net = TD3.MultiCritic(7, 1, 2, [32,32])
    assert net.blocks[0].l1.weight.shape == (32,8)
    kwargs = dict(check_key=c['check_params'], act_key=c['act_key'], model_dir=ROOT,
                  dt=c['dt'], T=c['T'], T_pre=c['T_pre'],
                  time_state_divisor=c['time_state_divisor'], time_state_mode=c['time_state_mode'],
                  p0_std=0., motor_ratio_std=0., seed=10011,
                  measurement_p0_std=15., measurement_ratio_std=.05)
    env = NominalInputNoisySimulationEnv(**kwargs)
    expected_errors = np.random.default_rng(1000010011)
    records = []
    with np.load(ROOT/'initial_state_data/initial_states_pm300-450_31_mr0p2.npz') as d:
        cached=d['states'].copy()
        cached[:,3]=encode_time(cached[:,3], c['time_state_mode'], c['time_state_divisor'], c['T'])
    for pm in [300.,400.,450.]:
        env.pm_min = env.pm_max = pm
        env.motor_ratio_min = env.motor_ratio_max = .2
        for repeat in range(2):
            obs=env.reset()
            np.testing.assert_allclose(obs,cached[int((pm-300)/5)],rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(env.p0_mw,1500.+expected_errors.normal(0.,15.))
            np.testing.assert_allclose(env.motor_ratio,np.clip(.2+expected_errors.normal(0.,.05),0.,.4))
            physics=(env.p0_mw,env.motor_ratio)
            p=env.env.p
            np.testing.assert_allclose((p.load.P0+p.motor.TM)*p.gen.Sbase_sys,env.p0_mw)
            error_state=json.dumps(env.measurement_rng.bit_generator.state)
            done=False
            while not done:
                next_obs,reward,done=env.step(np.zeros(1))
                np.testing.assert_allclose(next_obs[-2:],[15.,.2])
                assert physics==(env.p0_mw,env.motor_ratio)
                assert json.dumps(env.measurement_rng.bit_generator.state)==error_state
            assert set(reward).issubset({0.,1.})
            with torch.no_grad():
                assert all(x.shape==(1,2) for x in net(torch.from_numpy(obs[None]),torch.zeros(1,1)))
            records.append(dict(pm=pm,repeat=repeat,sim_p0=physics[0],sim_ratio=physics[1],reward=reward.tolist()))
    # With zero error, both nominal-input and legacy environments must coincide.
    zero=dict(kwargs,measurement_p0_std=0.,measurement_ratio_std=0.)
    a=NominalInputNoisySimulationEnv(**zero); b=JuliaEnv(**zero)
    np.testing.assert_allclose(a.reset(),b.reset(),rtol=0,atol=1e-7)
    done=False
    while not done:
        sa,ra,da=a.step(np.zeros(1)); sb,rb,db=b.step(np.zeros(1))
        np.testing.assert_allclose(sa,sb,rtol=0,atol=1e-7)
        np.testing.assert_array_equal(ra,rb)
        assert da==db
        done=da
    result=dict(status='passed',config=c,checks=[
        '7 inputs, 32x32 critic', 'Nominal initial 7-state vector matches existing fixed cache',
        'P0 SD15 and ratio SD0.05 use existing independent error RNG seed rule',
        'Errors enter actual Julia physical parameters, not observation columns',
        'Physical errors and RNG state remain fixed during episode',
        'Zero-error trajectory and rewards match legacy JuliaEnv'],samples=records)
    (BASE/'verification.json').write_text(json.dumps(result,indent=2))
    print('PASS: nominal input / noisy physics / RNG / zero-error legacy equivalence',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();c=configuration()
    BASE.mkdir(parents=True,exist_ok=True)
    (BASE/'plan.json').write_text(json.dumps(c,indent=2))
    if args.check_only:
        verify(c);return
    check=json.loads((BASE/'verification.json').read_text())
    assert check['status']=='passed' and check['config']==c
    if (BASE/'progress.json').exists():
        raise RuntimeError('Existing run: refusing duplicate training')
    (BASE/'progress.json').write_text(json.dumps(dict(status='running',config=c),indent=2))
    from main_training_TD3_async import train_async
    try:
        run,_=train_async(c)
    except BaseException:
        (BASE/'progress.json').write_text(json.dumps(dict(status='failed',config=c),indent=2))
        raise
    (BASE/'progress.json').write_text(json.dumps(dict(status='completed',run=run),indent=2))
    print('Training completed:',run,flush=True)


if __name__=='__main__':
    main()
