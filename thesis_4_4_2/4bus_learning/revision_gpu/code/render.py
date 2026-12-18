import sys,subprocess,shutil
from pathlib import Path
import numpy as np
o=Path(__file__).resolve().parents[1]; p=o.parent
sys.path[:0]=[str(p/'code'),str(p/'revision_condition_a_cpu/code')]
import plot_condition_a as a,plot
sys.argv=['plot_condition_a','--output',str(o)]
a.main()
f=o/'figures';k='scheduled_horizon';d=f/k
z=np.load(o/'data/scheduled_horizon_safety_probabilities.npz')
grid=tuple(plot.grid_edges(z[t]) for t in ['pm_mw','nominal_motor_ratio'])
values=dict(zip(z['episode'],z['probability']))
plot.progress(o,d,k,grid,{n:values[n] for n in range(400000,2000001,400000)})
for ep,q in values.items():
    if ep<1500000:plot.individual(o,d,f'{k}_{ep//1000}k',grid,q,'スケジューリング',f'{ep//10000}万エピソード')
subprocess.run([sys.executable,'-B',str(p/'compensation/code/plot.py'),'--uncompensated-data',str(o/'data/uncompensated_2000k.npz'),'--output',str(f/'compensation')],check=True)
from plot_validation import label,montage
for key,episodes in [('fixed_horizon',[400,800,1200,1600,2000]),('fine_scheduled_horizon',[300,350,400,450,500]),('randomized_horizon',[50,100,200,300,500])]:
    data=np.load(p/'revision_fixed_uninterrupted/data'/f'{key}_safety_probabilities.npz')
    series=dict(zip(data['episode'],data['probability']))
    picked={n*1000:series[n*1000] for n in episodes}
    plot.FORMATS=('png',)
    if key=='fixed_horizon':
        plot.progress(o,f/key,key,grid,picked)
    else:
        montage(o,f/key/'combined'/f'{key}_checkpoint_sequence',np.stack(list(picked.values()),axis=1),grid,[label(ep) for ep in picked],('脱調','失速'))
for img in f.rglob('*.png'):
    if 'individual' in img.parts or '_a4' in img.name: continue
    if img.name.endswith(('progress_unlabeled.png','sequence_unlabeled.png')) or img.name=='scheduled_horizon_final_stage_mae.png' or (img.name.startswith(('mae_vs_training_time','mae_vs_critic_updates','mae_vs_episodes_stage_switches')) and img.stem.endswith(('motor','generator'))):
        dst=o/'overleaf_upload'/img.relative_to(f).parts[0]/img.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(img,dst)
