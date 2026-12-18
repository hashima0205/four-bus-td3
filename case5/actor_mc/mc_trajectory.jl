include("weights.jl")
function policy(args...)
    x = SVector{7,Float32}(args)
    y = max.(l1_weight*x+l1_bias,0f0)
    z = max.(l2_weight*y+l2_bias,0f0)
    return tanh((l3_weight*z+l3_bias)[1])
end
# Use the original simulator for every one-second step. Keep policy evaluation
# outside the physical simulation so all checkpoints share these trials.
const MC_SIM = VoltageStabilityExample

function mc_trajectory(pm::Float64, demand::Float64, ratio::Float64, nominal::Float64)
    p = MC_SIM.CaseParams()
    p.gen.Pm = pm / p.gen.Sbase_sys
    p.load.P0 = demand / p.gen.Sbase_sys * (1.0 - ratio)
    p.load.Q0 = 0.5 * p.load.P0
    p.load.α, p.load.β = 2.0, 2.0
    p.load.Bs3 = 6.0 + 0.822 * ratio / 0.4
    p.motor.TM = demand * ratio / p.gen.Sbase_sys
    p.P3, p.Q3 = p.load.P0 + p.motor.TM, 150 / p.gen.Sbase_sys
    env = MC_SIM.SimEnv(p)
    MC_SIM.reset(env; verbose=false)
    state = MC_SIM.step(env; Δt=10.0, check_solver=true)
    x_before = env.p.line.X14
    env.p.line.X14 *= 2
    x_after = env.p.line.X14
    @assert state[:t] == 10.0
    v4, eqp, xoxl = state[:V4], state[:Eqp], state[:Xoxl]
    @assert all(isfinite, (v4, eqp, xoxl))
    action = Dict{String,Any}("ΔV3o" => 0.0)
    initial_reference = env.p.ltc.V3o
    @assert initial_reference == 1.0
    for step in 1:380
        a = policy(state[:V4],state[:Eqp],state[:Xoxl],(390-state[:t])/100,pm/100,15.0,nominal)
        action["ΔV3o"] = Float64(a)
        target = clamp(env.p.ltc.V3o + a/10.0,0.9,1.1)
        state = MC_SIM.step(env; Δt=1.0, action, check_solver=true)
        @assert abs(env.p.ltc.V3o-target)<1e-7
        angle_unsafe = state[:δ] >= 10.0
        slip_unsafe = state[:s] >= 1.0
        if angle_unsafe || slip_unsafe || step == 380

            @assert state[:t] == 10.0 + step
            reason = angle_unsafe ? (slip_unsafe ? "both" : "angle") : (slip_unsafe ? "slip" : "horizon")
            return (v4, eqp, xoxl, state[:t], !angle_unsafe, !slip_unsafe, reason,
                    step, state[:δ], state[:s], x_before, x_after, env.p.ltc.V3o)
        end
    end
    error("unexpected end of trial")
end
