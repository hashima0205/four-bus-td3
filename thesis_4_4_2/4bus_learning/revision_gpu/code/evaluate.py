from pathlib import Path
import json,sys,numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1]; P=O.parent; root=P.parents[1]; D=O/'data'; D.mkdir(exist_ok=True)
sys.path[:0]=[str(P/k/'code') for k in ('','revision_condition_a_cpu','compensation')]
import evaluate_checkpoints as e, evaluate_condition_a as a, evaluate_compensation as c
def gpu(source,output,project,run,pm,ratio):
    x,y,s=e.load_grid(root/e.STATE_GRID)
    np.testing.assert_array_equal(x,pm);np.testing.assert_array_equal(y,ratio)
    runs=[next((root/'case4/logs').glob(pattern)) for pattern in ('*gpu/1215_104754','*gpu_resume1900k/1216_125620')]
    rows=[];tw=[];elapsed=total=0
    for i,r in enumerate(runs):
        cfg=json.loads((r/'config.json').read_text())
        assert cfg['learner_device']=='cuda:0' and cfg['critic_update_interval_steps']==10 and not cfg['apply_actions']
        if i: assert Path(cfg['resume_checkpoint']).resolve()==runs[0]/'agent-1900000'
        start=e.original_write_time(r/'config.json')
        log=pd.read_csv(r/'metrics.csv',usecols=['episode','steps','updates','horizon_end_s'],nrows=[1900000,100000][i])
        np.testing.assert_array_equal(log.episode,np.arange(1,len(log)+1)+1900000*i)
        log['total']=log.steps.cumsum()+total
        prev=start
        for v in log.iloc[99999::100000].itertuples():
            path=r/f'agent-{v.episode}'
            model,saved=e.read_model(root,path,cfg)
            assert saved['updates']==v.updates
            end=e.original_write_time(path)
            tw.append(e.forecast(model,s).transpose(0,2,1).reshape(2,2,51,51))
            rows.append(dict(method='scheduled_horizon',source_run=str(r.relative_to(root)),run_id=r.name,episode=v.episode,seed=cfg['seed'],checkpoint=str(path.relative_to(root)),checkpoint_sha256=e.digest(path),critic_updates=v.updates,cumulative_transitions=v.total,elapsed_h=(elapsed+end-start)/3600,source_config_jst=e.timestamp(start),saved_jst=e.timestamp(end),segment_duration_s=end-prev,time_source='sum of config to checkpoint durations on selected path',update_interval=10,policy_interval=cfg['policy_freq'],workers=cfg['num_workers'],actor_updates=e.optimizer_steps(saved,'actor-optimizer'),storage_devices='cpu;cuda:0'))
            prev=end
        elapsed+=end-start;total=v.total
    q=np.stack(tw).min(1)
    np.savez_compressed(D/'scheduled_horizon_safety_probabilities.npz',pm_mw=x,nominal_motor_ratio=y,episode=[l['episode'] for l in rows],online_twin=tw,probability=q,states=s,hazards=e.HAZARDS)
    c.save_estimates(D/'uncompensated_2000k.npz',x,y,tw[-1],rows[-1]['checkpoint'],e.digest(path),e.digest(root/e.STATE_GRID),'zero',initial_state=s)
    c.compare(P/'compensation/data/compensated_2000k.npz',D/'uncompensated_2000k.npz',D)
    return pd.DataFrame(rows),q,cfg['horizon_stages']
a.evaluate_new_schedule=gpu
a.evaluate_revision(P,O,root,True)
