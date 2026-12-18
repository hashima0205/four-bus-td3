from pathlib import Path
import sqlite3,sys
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
pkg=here.parents[1]/'thesis_4_4_2/4bus_learning'
sys.path.insert(0,str(pkg/'code'))
import plot as paper
from plot_validation import configure
con=sqlite3.connect(f"file:{here}/results/independent_trials.sqlite?mode=ro",uri=True)
df=pd.read_sql_query("""select grid_id, min(pm_mw) pm_mw,min(nominal_motor_ratio) nominal_motor_ratio,
count(*) trials, count(angle_safe) valid,sum(angle_safe) generator_safe,sum(slip_safe) motor_safe,
sum(retries) retries,sum(retries>0) redrawn,sum(reason='both') both_unsafe,
sum(reason='horizon') horizon_end,
sum(angle_safe!=(terminal_angle_rad<10) or slip_safe!=(terminal_slip<1) or end_time_s!=10+steps or x14_after!=2*x14_before) bad
from trials group by grid_id order by grid_id""",con)
assert len(df)==2601 and df.trials.eq(200).all() and df.valid.gt(0).all() and df.bad.eq(0).all()
pm=np.linspace(300,450,51)
ratio=np.linspace(0,.4,51)
np.testing.assert_array_equal(df.pm_mw,np.repeat(pm,51))
np.testing.assert_array_equal(df.nominal_motor_ratio,np.tile(ratio,51))
with np.load(pkg/'compensation/data/compensated_2000k.npz') as a:
    critic=a['probability']
with np.load(pkg/'data/monte_carlo/independent_monte_carlo_grid.npz') as a:
    base=a['probability']
q=[]
for i,name in enumerate(('generator','motor')):
    p=df[name+'_safe']/df.valid
    df[name]=p
    df[name+'_se']=np.sqrt(p*(1-p)/df.valid)
    df[name+'_critic_a']=critic[i].ravel()
    df[name+'_mc_without']=base[i].ravel()
    q.append(p.to_numpy().reshape(51,51))
q=np.stack(q)
print(df[['valid','retries','redrawn']].sum(),df.valid.min(),df.valid.max())
print('MC off, MC on, critic, MAE')
for v in [base,q,critic,abs(q-critic)]:print(v.mean((1,2)))
df.to_csv(here/'results/grid.csv',index=False)
configure()
paper.FORMATS=('png',)
grid=paper.grid_edges(pm),paper.grid_edges(ratio)
paper.pair(here,here/'figures','actor_mc',grid,q,'補正行動あり','')
paper.individual(here,here/'figures','actor_mc',grid,q,'補正行動あり','')
