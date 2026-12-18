import sqlite3,sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
import run_td3_measurement_legacy7_1m
from juliacall import Main as j
j.seval('import Pkg; Pkg.activate("julia_env")')
j.include(str(root/'VoltageStabilityExample.jl'))
j.include(str(here/'mc_trajectory.jl'))
import torch,numpy as np
from agent.TD3_multiCritic32 import Actor
actor=Actor(7,1,1.).eval()
actor.load_state_dict(torch.load(root/'case5/logs/horizon_apply_40_20_20_20_step10_2000k/1129_172005/agent-2000000',map_location='cpu',weights_only=True)['actor-weights'])
con=sqlite3.connect(f'file:{here}/results/independent_trials.sqlite?mode=ro',uri=True)
states=np.array(con.execute("select initial_V4,initial_Eqp,initial_Xoxl,initial_time_remaining,initial_Pm_pu,initial_P0_pu,initial_motor_ratio from trials where replicate=0 order by grid_id").fetchall(),dtype=np.float32)
assert len(states)==2601
states=np.vstack([states, np.loadtxt(root/'case6/trajectory_check/states.csv',delimiter=',',skiprows=1,usecols=(1,2,3,0,0,0,0))]).astype('float32')
states[2601:,3]=(390-states[2601:,3])/100
states[2601:,4:]=[4.4,15,.05]
with torch.inference_mode():
    pytorch=actor(torch.from_numpy(states)).numpy().ravel()
julia=np.array([j.policy(*map(float,x)) for x in states])
print(len(states),abs(pytorch-julia).max(),julia.min(),julia.max())
np.testing.assert_allclose(pytorch,julia,atol=1e-5)
