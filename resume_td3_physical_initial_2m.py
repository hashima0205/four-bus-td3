"""Continue the completed physical-initial 1M model for another 1M episodes."""
from run_td3_measurement_legacy7_1m import ROOT, completed_run
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_RESULTS = ROOT/'logs/TD3/case1/physical_initial_p0sd15_r200k_u30_1m'
BASE = ROOT/'logs/TD3/case1/physical_initial_p0sd15_continue_2m'


def configuration():
    source = completed_run(SOURCE_RESULTS)
    checkpoint = source / 'agent-1000000'
    c=json.loads((source/'config.json').read_text())
    c.update(episodes=2000000,log_dir=str(BASE),resume_checkpoint=str(checkpoint),
             rollout_seed=100000011,additional_episodes=1000000,
             continuation_note='Restore models, targets, Adam states, update count and policy phase. '
                 'Replay and RNG states unavailable in source; rebuild replay with warmup2000; '
                 'same sampling scheme, disjoint worker seed offset100000000; update credit reset to0.')
    return c


def verify(c):
    checkpoint = Path(c['resume_checkpoint'])
    from main_training_TD3_async import TD3, restore_checkpoint
    import torch
    torch.set_num_threads(1)
    agent=TD3.Agent(7,1,1.,n_rewards=2,HIDDEN_UNITS=c['hidden_units'],
        ACTOR_LEARN_RATE=c['actor_learning_rate'],CRITIC_LEARN_RATE=c['critic_learning_rate'],
        REPLAY_MEMORY_SIZE=c['replay_memory_size'],REPLAY_MEMORY_MIN=c['replay_memory_min'],
        MINIBATCH_SIZE=c['minibatch_size'],POLICY_FREQ=c['policy_freq'],TAU=c['tau'],
        TWIN_TARGET_MODE=c['twin_target_mode'],DISCOUNT=c['discount'])
    episode,updates=restore_checkpoint(agent,checkpoint,c.get('time_state_mode', 'elapsed'))
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    def equal(a,b):
        if isinstance(a,torch.Tensor):
            assert torch.equal(a.cpu(),b.cpu())
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a: equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):equal(x,y)
        else: assert a==b
    for name in ['actor','critic','actor_target','critic_target']:
        equal(getattr(agent,name).state_dict(),saved[name.replace('_','-')+'-weights'])
    for name in ['actor','critic']:
        equal(getattr(agent,name+'_optimizer').state_dict(),saved[name+'-optimizer'])
    assert episode==1000000 and c['episodes']-episode==1000000
    assert agent.policy_update_cnt==updates%c['policy_freq'] and len(agent.replay_memory)==0
    original=json.loads((checkpoint.parent/'config.json').read_text())
    changed={k:[original.get(k),v] for k,v in c.items() if original.get(k)!=v}
    assert set(changed)=={'episodes','log_dir','resume_checkpoint','rollout_seed','additional_episodes','continuation_note'}
    result=dict(status='passed',source=str(checkpoint),source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                restored_episode=episode,restored_updates=updates,policy_phase=agent.policy_update_cnt,
                exact_restoration=['actor','critic','actor_target','critic_target','actor_optimizer','critic_optimizer'],
                unavailable=['replay contents','worker RNG states','learner RNG state','fractional update credit'],
                config=c,changed_fields=changed)
    (BASE/'verification.json').write_text(json.dumps(result,indent=2))
    print('PASS: exact model/target/optimizer restoration; additional budget=1000000',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    c=configuration();BASE.mkdir(parents=True,exist_ok=True)
    checkpoint = Path(c['resume_checkpoint'])
    if (BASE/'progress.json').exists():raise RuntimeError('Refusing duplicate continuation')
    (BASE/'plan.json').write_text(json.dumps(c,indent=2))
    if a.check_only:verify(c);return
    v=json.loads((BASE/'verification.json').read_text())
    assert v['status']=='passed' and v['config']==c
    assert v['source_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (BASE/'progress.json').write_text(json.dumps(dict(status='running',source=str(checkpoint),target_episode=2000000),indent=2))
    from main_training_TD3_async import train_async
    try:
        run,_=train_async(c)
    except BaseException:
        (BASE/'progress.json').write_text(json.dumps(dict(status='failed'),indent=2));raise
    (BASE/'progress.json').write_text(json.dumps(dict(status='completed',run=run,total_episode=2000000),indent=2))
    print('Continuation completed:',run,flush=True)


if __name__=='__main__': main()
