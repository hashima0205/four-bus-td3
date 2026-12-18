"""Guarded fresh seven-input measurement-error training, 1,000,000 episodes."""
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
(ROOT/'.mc-tmp').mkdir(exist_ok=True)
import shutil
for key, value in {'MPLCONFIGDIR': str(ROOT/'.matplotlib-cache'),
                   'MPLBACKEND': 'Agg', 'TMPDIR': str(ROOT/'.mc-tmp'),
                   'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'PYTHON_JULIACALL_EXE': os.environ.get('PYTHON_JULIACALL_EXE') or shutil.which('julia') or 'julia',
                   'PYTHON_JULIACALL_PROJECT': str(ROOT/'juliacall_env'),
                   'JULIA_DEPOT_PATH': str(ROOT/'.julia-depot') + ':' + str(Path.home()/'.julia') + ':',
                   'JULIA_HISTORY': str(ROOT/'.mc-tmp/julia_history'),
                   'PYTHON_JULIACALL_STARTUP_FILE': 'no',
                   'PYTHONDONTWRITEBYTECODE': '1'}.items():
    os.environ[key] = value

def completed_run(results_dir):
    """Read the output directory recorded by a completed local launcher."""
    progress_file = results_dir / 'progress.json'
    if not progress_file.is_file():
        raise FileNotFoundError(f'No training record found: {progress_file}')
    progress = json.loads(progress_file.read_text())
    if progress['status'] != 'completed':
        raise RuntimeError(f'Training status is {progress["status"]}: {progress_file}')
    return Path(progress['run'])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    from main_training_TD3_async import train_async
    from main_training_TD3 import default_config, apply_state_profile, JuliaEnv, TD3
    import numpy as np
    import torch
    torch.set_num_threads(1)
    names = ['V4', 'Eqp', 'Xoxl', 'time_remaining', 'Pm_pu', 'P0_pu', 'motor_ratio']
    config = default_config()
    config.update(state_profile='legacy7', episodes=1000000, num_workers=36,
                  actor_learning_rate=1e-5, critic_learning_rate=1e-4,
                  updates_per_transition=1/30, minibatch_size=64,
                  twin_target_mode='mean', refresh_frequency=100,
                  save_freq=100000, measurement_p0_std=50., measurement_ratio_std=.05,
                  log_dir=str(ROOT/'logs/TD3/case1/legacy7_measurement_1m'))
    config = apply_state_profile(config)
    assert config['state_names'] == names and config['hidden_units'] == [32, 32]
    for suffix in ['31_mr0p2', '51_mr0-0p4_51']:
        with np.load(ROOT/f'initial_state_data/initial_states_pm300-450_{suffix}.npz') as data:
            assert data['state_names'].tolist() == [*names[:3], 't', *names[4:]]
            assert data['states'].shape[1] == 7
    actor = TD3.Actor(7, 1, 1., hidden_units=(32, 32))
    critic = TD3.MultiCritic(7, 1, n_rewards=2, hidden_units=(32, 32))
    assert actor.l1.in_features == 7
    assert all(block.l1.in_features == 8 for block in critic.blocks)
    env = JuliaEnv.__new__(JuliaEnv)
    env.key = config['check_params']
    env.T = config['T']
    env.time_state_mode = config['time_state_mode']
    env.time_state_divisor = config['time_state_divisor']
    env.pm_mw, env.p0_mw, env.motor_ratio = 400., 1500., .2
    env.measurement_p0_std, env.measurement_ratio_std = 50., .05
    env.measurement_rng = np.random.default_rng(1000000001)
    obs = env._state(dict(V4=1., Eqp=1., Xoxl=.1, t=10.))
    assert obs.shape == (7,) and np.isfinite(obs).all()
    np.testing.assert_allclose(obs[3], 3.8)
    np.testing.assert_array_equal(obs[:5], env.true_observation[:5])
    assert obs[5] != env.true_observation[5] and obs[6] != env.true_observation[6]
    with torch.no_grad():
        state = torch.from_numpy(obs[None, :])
        assert actor(state).shape == (1, 1)
        assert all(q.shape == (1, 2) for q in critic(state, torch.zeros(1, 1)))
    print('Verified seven inputs, actor/critic, fixed caches and noisy observation:', names, flush=True)
    if args.check_only:
        return
    parent = Path(config['log_dir'])
    parent.mkdir(parents=True, exist_ok=False)
    output, _ = train_async(config)
    print('Training completed:', output, flush=True)
    import pandas as pd
    import matplotlib.pyplot as plt
    from plot_multicritic_jointunsafe_results import load_critic, evaluate_grid
    run = Path(output)
    data = pd.read_csv(run/'learning.csv')
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for k in (0, 1):
        for key in ('q', 'reward'):
            axes[k].plot(data.episode, data[f'{key}{k}'].rolling(5000, min_periods=1).mean(), label=f'{key}{k}')
        axes[k].legend(); axes[k].grid(alpha=.3)
    axes[2].plot(data.episode, data.critic_loss.rolling(5000, min_periods=1).mean())
    axes[2].set(xlabel='Episode', ylabel='Critic loss (5000-episode mean)')
    fig.tight_layout(); fig.savefig(run/'learning_curves.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pm, _, q = evaluate_grid(load_critic(run/'agent-1000000'),
        ROOT/'initial_state_data/initial_states_pm300-450_31_mr0p2.npz', config)
    for k in (0, 1):
        axes[k].plot(pm, q[k, :, 0]); axes[k].set(title=f'7-input TD3 Q{k}, 1M episodes',
            xlabel='Pm [MW]', ylabel='Q at fixed nominal state', ylim=(-.02, 1.02)); axes[k].grid(alpha=.3)
    fig.suptitle('Fixed cached initial states: P0=1500 MW, motor ratio=0.2')
    fig.tight_layout(); fig.savefig(run/'fixed_initial_q_curves.png', dpi=180); plt.close(fig)

if __name__ == '__main__':
    main()
