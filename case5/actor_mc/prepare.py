from pathlib import Path
import torch,sys,hashlib
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
from agent.TD3_multiCritic32 import Actor
model=root/'case5/logs/horizon_apply_40_20_20_20_step10_2000k/1129_172005/agent-2000000'
saved=torch.load(model,map_location='cpu',weights_only=True)
actor=Actor(7,1,1.).eval()
actor.load_state_dict(saved['actor-weights'])
weights=[]
for k,t in actor.state_dict().items():
    values=','.join(map(str,t.numpy().flatten(order='F').tolist()))
    dims=','.join(map(str,t.shape))
    weights.append(f"const {k.replace('.','_')} = SArray{{Tuple{{{dims}}}}}(reshape(Float32[{values}],{dims}))")
(out/'weights.jl').write_text('using StaticArrays\n'+'\n'.join(weights)+'\n')
src=root/'thesis_4_4_2/4bus_learning/code'
s=(src/'mc_trajectory.jl').read_text()
s=s.replace('ratio::Float64)', 'ratio::Float64, nominal::Float64)').replace('    for step in 1:380','''    for step in 1:380
        a = policy(state[:V4],state[:Eqp],state[:Xoxl],(390-state[:t])/100,pm/100,15.0,nominal)
        action["ΔV3o"] = Float64(a)
        target = clamp(env.p.ltc.V3o + a/10.0,0.9,1.1)''').replace('        angle_unsafe =','        @assert abs(env.p.ltc.V3o-target)<1e-7\n        angle_unsafe =').replace('            @assert env.p.ltc.V3o == initial_reference','')
(out/'mc_trajectory.jl').write_text('''include("weights.jl")
function policy(args...)
    x = SVector{7,Float32}(args)
    y = max.(l1_weight*x+l1_bias,0f0)
    z = max.(l2_weight*y+l2_bias,0f0)
    return tanh((l3_weight*z+l3_bias)[1])
end
''' +s)
s=(src/'run_independent_mc.py').read_text().replace('float(demand), ratio))','float(demand), ratio, nominal_ratio))').replace('"supplementary_action": 0','"supplementary_action": "Case5 deterministic Actor every second", "model_sha256": "'+hashlib.sha256(model.read_bytes()).hexdigest()+'", "weights_sha256": hashlib.sha256(Path(__file__).with_name("weights.jl").read_bytes()).hexdigest()').replace('independent_four_bus_390s','actor_case5_390s').replace('PACKAGE / "data" / "monte_carlo" / "independent"','Path(__file__).parent / "results"')
(out/'run.py').write_text(s)
