"""Fresh 1M TD3 run using physical dynamic observations from the first state."""
from run_td3_nominal_input_p0sd15 import configuration as previous_configuration, ROOT
import argparse
import hashlib
import json

BASE = ROOT/'logs/TD3/case1/physical_initial_p0sd15_r200k_u30_1m'


def configuration():
    c = previous_configuration()
    c.update(log_dir=str(BASE), initial_dynamic_state_mode='physical',
             nominal_initial_state='Not computed or supplied to NN',
             simulation_initial_state='Single perturbed equilibrium; same dynamic observation source at reset and step',
             mc_conditioning='Nominal P0/ratio group keys; NN uses each actual physical dynamic initial state')
    return c


def sources():
    names=['nominal_input_noisy_simulation.py','main_training_TD3.py',
           'main_training_TD3_async.py','run_td3_physical_initial_p0sd15.py',
           'run_td3_nominal_input_p0sd15.py','VoltageStabilityExample.jl','agent/TD3_multiCritic32.py','td3_time.py']
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}


def verify(c):
    import numpy as np
    import torch
    from nominal_input_noisy_simulation import NominalInputNoisySimulationEnv
    from main_training_TD3 import TD3
    torch.set_num_threads(1)
    kwargs=dict(check_key=c['check_params'],act_key=c['act_key'],model_dir=ROOT,
                dt=c['dt'],T=c['T'],T_pre=c['T_pre'],seed=10011,
                time_state_divisor=c['time_state_divisor'],time_state_mode=c['time_state_mode'],
                p0_std=0.,motor_ratio_std=0.,measurement_p0_std=15.,measurement_ratio_std=.05)
    new=NominalInputNoisySimulationEnv(**kwargs,initial_dynamic_state_mode='physical')
    old=NominalInputNoisySimulationEnv(**kwargs,initial_dynamic_state_mode='nominal')
    records=[]
    for pm,ratio in [(300.,.2),(430.,.05),(440.,.1),(450.,.4)]:
        for env in (new,old):
            env.pm_min=env.pm_max=pm
            env.motor_ratio_min=env.motor_ratio_max=ratio
        state=new.reset();old_state=old.reset()
        np.testing.assert_allclose(state[3], (c['T']-c['T_pre'])/c['time_state_divisor'])
        np.testing.assert_array_equal(state[:5],new.true_observation[:5])
        np.testing.assert_allclose(state[-2:],[15.,ratio])
        assert not hasattr(new,'nominal_initial_observation')
        assert (new.p0_mw,new.motor_ratio)==(old.p0_mw,old.motor_ratio)
        np.testing.assert_array_equal(new.true_observation,old.true_observation)
        assert json.dumps(new.rng.bit_generator.state)==json.dumps(old.rng.bit_generator.state)
        error_state=json.dumps(new.measurement_rng.bit_generator.state)
        assert error_state==json.dumps(old.measurement_rng.bit_generator.state)
        dynamic_difference=float(np.max(np.abs(state[:3]-old_state[:3])))
        assert dynamic_difference>0
        done=False;steps=0
        while not done:
            s,r,done=new.step(np.zeros(1));so,ro,do=old.step(np.zeros(1))
            np.testing.assert_array_equal(s,so)
            np.testing.assert_array_equal(r,ro)
            remaining = max(0., c['T'] - float(new.env.t))
            np.testing.assert_allclose(s[3], remaining/c['time_state_divisor'], atol=1e-7)
            np.testing.assert_array_equal(s[:5],new.true_observation[:5])
            np.testing.assert_allclose(s[-2:],[15.,ratio])
            assert done==do
            assert json.dumps(new.measurement_rng.bit_generator.state)==error_state
            steps+=1
        records.append(dict(pm=pm,ratio=ratio,sim_p0=new.p0_mw,sim_ratio=new.motor_ratio,
                            initial_dynamic_difference=dynamic_difference,steps=steps,reward=r.tolist()))
    assert c['hidden_units']==[32,32] and c['episodes']==1000000 and c['num_workers']==36
    net=TD3.MultiCritic(7,1,2,[32,32])
    with torch.no_grad():
        assert all(x.shape==(1,2) for x in net(torch.from_numpy(state[None]),torch.zeros(1,1)))
    result=dict(status='passed',config=c,source_sha256=sources(),samples=records,checks=[
        'Initial dynamic input equals actual physical initial observation',
        'No nominal equilibrium calculated in physical mode',
        'Nominal P0/ratio input columns remain constant',
        'Time input is the remaining simulation time at reset and each step',
        'Scenario/error RNG states and perturbed parameters match previous mode',
        'All subsequent observations, terminal labels, and physical trajectories match previous mode',
        '7 inputs, 32x32, same training hyperparameters'])
    (BASE/'verification.json').write_text(json.dumps(result,indent=2))
    print('PASS: physical initial input; unchanged trajectories, parameters and RNG',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    c=configuration();BASE.mkdir(parents=True,exist_ok=True)
    if (BASE/'progress.json').exists():
        raise RuntimeError('Refusing duplicate training or overwrite of existing run')
    (BASE/'plan.json').write_text(json.dumps(c,indent=2))
    if a.check_only:
        verify(c);return
    v=json.loads((BASE/'verification.json').read_text())
    assert v['status']=='passed' and v['config']==c and v['source_sha256']==sources()
    (BASE/'progress.json').write_text(json.dumps(dict(status='running',config=c),indent=2))
    from main_training_TD3_async import train_async
    try:
        run,_=train_async(c)
    except BaseException:
        (BASE/'progress.json').write_text(json.dumps(dict(status='failed'),indent=2));raise
    (BASE/'progress.json').write_text(json.dumps(dict(status='completed',run=run),indent=2))
    print('Training completed:',run,flush=True)


if __name__=='__main__':
    main()
