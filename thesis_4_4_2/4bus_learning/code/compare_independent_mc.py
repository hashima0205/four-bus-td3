"""Aggregate completed independent simulations and compare the matched Critic inputs."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import torch

from evaluate_checkpoints import PACKAGE, digest
from evaluate_monte_carlo import EXPECTED, STATE_COLUMNS
from recheck_critic import ACTIONS, AGGREGATIONS, SERIES, load_pair, predict
from run_independent_mc import COLUMNS, PM, RATIO, SEED

N_GRID = 2601
HAZARDS = ("generator", "motor")
MAE_LEVELS = (.025, .05, .075, .10, .15)


def reduce_cells(values, cell, count):
    shape = values.shape[:-2]
    slices = values.reshape(-1, len(cell), 2)
    totals = np.stack([np.bincount(cell, weights=v[:, j], minlength=N_GRID)
                       for v in slices for j in range(2)])
    result = np.divide(totals, count, out=np.full(totals.shape, np.nan), where=count > 0)
    return result.reshape(*shape, 2, N_GRID)


def wilson(safe, n):
    q = np.divide(safe, n, out=np.full(safe.shape, np.nan), where=n > 0)
    inverse = np.divide(1., n, out=np.full(n.shape, np.nan), where=n > 0)
    z = 1.959963984540054
    denominator = 1 + z*z*inverse
    center = (q + z*z*inverse/2) / denominator
    half = z * np.sqrt(q*(1-q)*inverse + z*z*inverse*inverse/4) / denominator
    lower = np.clip(center-half, 0, 1)
    upper = np.clip(center+half, 0, 1)
    lower = np.where((q==0)&(n>0), 0, lower)
    upper = np.where((q==1)&(n>0), 1, upper)
    return q, np.sqrt(q*(1-q)*inverse), lower, upper


def aggregate(root, repetitions, export):
    out = root / "data" / "monte_carlo"
    source = out / "independent"
    metadata = json.loads((source / "metadata.json").read_bytes())
    if any(metadata.get(key) != value for key,value in EXPECTED.items()):
        raise ValueError("Monte Carlo settings failed audit")
    fields = [*COLUMNS]
    with sqlite3.connect(source / "independent_trials.sqlite") as con:
        trials = pd.read_sql_query("SELECT * FROM trials ORDER BY grid_id,replicate", con)
        assert list(trials) == fields
        assert len(trials) == N_GRID * repetitions, "Full reference not yet complete"
        assert trials.grid_id.between(0,N_GRID-1).all()
        assert trials.replicate.between(0,repetitions-1).all()
        assert np.array_equal(trials.trial_id, trials.replicate * N_GRID + trials.grid_id)
        assert np.array_equal(np.bincount(trials.grid_id, minlength=N_GRID), np.full(N_GRID,repetitions))
        assert (trials.seed == SEED).all()
        assert (trials.evaluation_end_s == 390).all()
        assert trials.status.isin(["valid","failed"]).all()
        valid = trials.loc[trials.status.eq("valid")].copy()
        assert (valid.x14_after == valid.x14_before * 2).all() and (valid.ltc_reference == 1).all()
        assert np.array_equal(valid.angle_safe, valid.terminal_angle_rad < 10)
        assert np.array_equal(valid.slip_safe, valid.terminal_slip < 1)
        assert np.array_equal(valid.end_time_s, valid.steps+10)
        assert (valid.end_time_s.eq(390) | valid.angle_safe.eq(0) | valid.slip_safe.eq(0)).all()
        assert np.array_equal(trials.pm_mw.to_numpy(), PM[trials.grid_id.to_numpy()//51])
        assert np.array_equal(trials.nominal_motor_ratio.to_numpy(), RATIO[trials.grid_id.to_numpy()%51])
        assert trials.sim_motor_ratio.between(0,.4).all()
        if export:
            for k in range(0,repetitions,25):
                end = min(k+25,repetitions)
                part = trials[trials.replicate.between(k,end-1)]
                part.to_csv(out / f"trials_{k+1:03d}_{end:03d}.csv.gz", index=False,
                            compression={"method":"gzip","mtime":0})
    cell = valid.grid_id.to_numpy(dtype=np.int64)
    count = np.bincount(cell, minlength=N_GRID)
    states = valid[STATE_COLUMNS].to_numpy(dtype=np.float32)
    assert np.isfinite(states).all() and np.allclose(states[:,3],3.8)
    assert np.allclose(states[:,4]*100,valid.pm_mw) and np.allclose(states[:,5],15)
    assert np.allclose(states[:,6],valid.nominal_motor_ratio)
    label = valid[["angle_safe","slip_safe"]].to_numpy(dtype=np.int8)
    safe = np.stack([np.bincount(cell, weights=label[:,j], minlength=N_GRID) for j in range(2)])
    p,se,lo,hi = wilson(safe,count)
    eligible = count >= 30
    retry_rows = trials.groupby("grid_id",sort=True).agg(
        retry_trials=("redrawn","sum"), retry_attempts=("retries","sum"),
    )
    grid = dict(pm_mw=np.repeat(PM,51),nominal_motor_ratio=np.tile(RATIO,51),
                requested_trials=repetitions,valid_trials=count,failed_trials=repetitions-count,
                eligible=eligible, retried_trials=retry_rows.retry_trials,
                retry_attempts=retry_rows.retry_attempts)
    for j,name in enumerate(HAZARDS):
        grid.update({f"{name}_safe_trials":safe[j].astype(int),f"{name}_probability":p[j],
                     f"{name}_standard_error":se[j],f"{name}_wilson95_low":lo[j],f"{name}_wilson95_high":hi[j]})
    pd.DataFrame(grid).to_csv(out / "independent_monte_carlo_grid.csv",index_label="grid_id")
    np.savez_compressed(out / "independent_monte_carlo_grid.npz", pm_mw=PM, nominal_motor_ratio=RATIO,
                        probability=p.reshape(2,51,51), count=count.reshape(51,51),
                        standard_error=se.reshape(2,51,51), wilson95_low=lo.reshape(2,51,51),
                        wilson95_high=hi.reshape(2,51,51), eligible=eligible.reshape(51,51))
    metadata.update(trials=len(trials),valid_trials=len(valid),failures=len(trials)-len(valid),
                    minimum_cell_valid=int(count.min()),maximum_cell_valid=int(count.max()),
                    retried_trials=int(trials.redrawn.sum()),
                    solver_errors=int(trials.retries.sum()+len(trials)-len(valid)),
                    included_cells=int(eligible.sum()),
                    nominal_demand_mean_observed_mw=float(valid.sim_p0_mw.mean()),
                    demand_noise_sd_observed_mw=float(valid.sim_p0_mw.std(ddof=0)),
                    ratio_at_zero=int(valid.sim_motor_ratio.eq(0).sum()),
                    ratio_at_upper_limit=int(valid.sim_motor_ratio.eq(.4).sum()),
                    maximum_standard_error=float(np.nanmax(se)),
                    max_wilson_interval_width=float(np.nanmax(hi-lo)),
                    reason_counts={str(x):int(y) for x,y in trials.reason.value_counts().items()},
                    sessions=[json.loads(x) for x in (source/"sessions.jsonl").read_text().splitlines()])
    (out / "independent_mc_summary.json").write_text(json.dumps(metadata, ensure_ascii=False,indent=2)+"\n")
    return states, label, cell, count, eligible, p


def _selection(option):
    return "zero_minimum" if option is None else f"{ACTIONS[option[0]]}_{AGGREGATIONS[option[1]]}"


def bootstrap(final_predictions, label, count, eligible, selected, out, repetitions):
    # Resample the same trials for all models within each fixed design cell.
    rng = np.random.default_rng(SEED+1)
    counts = count[eligible]
    starts = np.r_[0,np.cumsum(count)[:-1]][eligible]
    positions = np.arange(counts.max())[None,:]
    usable = positions < counts[:,None]
    fields = [np.asarray(final_predictions[name][:,3] if option is None
                         else final_predictions[name][option[0],option[1]][None,...])
              for name,option in selected]
    result = np.empty((repetitions,len(selected),2))
    for b in range(repetitions):
        pick = starts[:,None] + rng.integers(0,counts[:,None],size=usable.shape)
        observed = (label[pick]*usable[...,None]).sum(axis=1) / counts[:,None]
        for i, values in enumerate(fields):
            primary = values[0]
            sampled = (primary[pick]*usable[...,None]).sum(axis=1)/counts[:,None]
            result[b,i] = np.abs(sampled-observed).mean(axis=0)
    contrasts = []
    point_errors = []
    for i,(name,option) in enumerate(selected):
        original = fields[i][0]
        cell = np.repeat(np.arange(N_GRID),count)
        error = np.abs(reduce_cells(original,cell,count) - reduce_cells(label,cell,count))[:,eligible].mean(axis=1)
        point_errors.append(error)
        for j,hazard in enumerate(HAZARDS):
            lo,hi = np.quantile(result[:,i,j],[.025,.975])
            contrasts.append(dict(method=name,option="zero_minimum" if option is None else f"{ACTIONS[option[0]]}_{AGGREGATIONS[option[1]]}",
                                  hazard=hazard,statistic="MAE",value=error[j],low95=lo,high95=hi))
            if i > 0:
                base = fields[0][0]
                base_error = np.abs(reduce_cells(base,cell,count)-reduce_cells(label,cell,count))[:,eligible].mean(axis=1)
                lo,hi=np.quantile(result[:,i,j]-result[:,0,j],[.025,.975])
                contrasts.append(dict(method=name,option="zero_minimum" if option is None else f"{ACTIONS[option[0]]}_{AGGREGATIONS[option[1]]}",
                                      hazard=hazard,statistic="MAE minus fixed zero_minimum",
                                      value=error[j]-base_error[j],low95=lo,high95=hi))
    pd.DataFrame(contrasts).to_csv(out / "paired_bootstrap_intervals.csv",index=False)
    names = [name for name,_ in selected]
    by_main = [list(selected).index((name,None)) for name in RUNS_KEYS]
    pairs = [(left,right) for index,left in enumerate(by_main) for right in by_main[:index]]
    pairs.extend((i, list(selected).index((name,None)))
                 for i,(name,option) in enumerate(selected) if option is not None)
    pairwise = []
    for left,right in pairs:
        for j,hazard in enumerate(HAZARDS):
            lo,hi=np.quantile(result[:,left,j]-result[:,right,j],[.025,.975])
            pairwise.append(dict(
                method_a=names[left],method_b=names[right],hazard=hazard,
                estimate_a=_selection(selected[left][1]),estimate_b=_selection(selected[right][1]),
                mae_difference=point_errors[left][j]-point_errors[right][j],
                low95=lo, high95=hi))
    pd.DataFrame(pairwise).to_csv(out/"paired_mae_differences.csv",index=False)

    np.savez_compressed(out / "paired_bootstrap_replicates.npz",error=result,seed=SEED+1,
                        name=np.asarray([name for name,_ in selected]),
                        option=np.asarray([_selection(o) for _,o in selected]), hazard=HAZARDS)


def center_paired_intervals(out):
    """Report finite-trial variation around the observed MAE differences."""
    with np.load(out / "paired_bootstrap_replicates.npz") as data:
        draws = data["error"]
        names = list(zip(data["name"], data["option"]))
        hazard = data["hazard"].tolist()

    def apply(path, columns, values_for):
        rows = pd.read_csv(out / path)
        records = []
        for row in rows.to_dict("records"):
            estimate = row[columns]
            sample = values_for(row)
            mean = sample.mean()
            qlow, qhigh = np.quantile(sample, [.025,.975])
            row.update(percentile_low95=qlow, percentile_high95=qhigh, bootstrap_bias=mean-estimate,
                       low95=estimate-(qhigh-mean), high95=estimate-(qlow-mean))
            records.append(row)
        pd.DataFrame(records).to_csv(out / path, index=False)

    def paired(row):
        left = names.index((row["method_a"], row["estimate_a"]))
        right = names.index((row["method_b"], row["estimate_b"]))
        j = hazard.index(row["hazard"])
        return draws[:,left,j] - draws[:,right,j]

    def model(row):
        i = names.index((row["method"], row["option"]))
        j = hazard.index(row["hazard"])
        result = draws[:,i,j]
        return result if row["statistic"] == "MAE" else result-draws[:,0,j]

    apply("paired_mae_differences.csv", "mae_difference", paired)
    apply("paired_bootstrap_intervals.csv", "value", model)


def compare(args):
    root,project = args.root.resolve(),args.project.resolve()
    states,label,cell,count,eligible,reference = aggregate(root,args.repetitions,not args.no_trial_export)
    source = root / "validation" / "critic_evaluation"
    checkpoint_rows = pd.read_csv(source / "checkpoint_index.csv")
    output = root / "data" / "comparison"
    estimates = []
    errors = []
    final = {}
    names = list(SERIES)
    for row in checkpoint_rows.itertuples(index=False):
        path = project / row.checkpoint
        if digest(path) != row.checkpoint_sha256:
            raise RuntimeError(f"Changed source checkpoint: {path}")
        config = json.loads((project/row.source_run/"config.json").read_bytes())
        model,actor,_ = load_pair(project,path,config)
        values = predict(model,actor,states)
        grid = reduce_cells(values,cell,count)
        estimates.append(grid.reshape(2,4,2,51,51))
        error = np.abs(grid[...,eligible]-reference[:,eligible]).mean(axis=-1)
        for ai,action in enumerate(ACTIONS):
            for j,variant in enumerate(AGGREGATIONS):
                errors.append(dict(**row._asdict(),action=action,aggregation=variant,
                                   cells=int(eligible.sum()),valid_trials=int(count.sum()),
                                   mae_generator=error[ai,j,0],mae_motor=error[ai,j,1]))
        if row.episode == checkpoint_rows.loc[checkpoint_rows.method==row.method,"episode"].max():
            final[row.method] = values
            print(row.method,row.episode,error[0,3],flush=True)
    frame = pd.DataFrame(errors)
    frame.to_csv(output/"independent_mc_mae_all_variants.csv",index=False)
    primary = frame.query("action=='zero' and aggregation=='minimum'")
    primary.to_csv(output/"independent_mc_mae_primary.csv",index=False)
    finals=primary.sort_values("episode").groupby("method").tail(1)
    finals.to_csv(output/"independent_mc_final_primary.csv",index=False)
    for name, group in checkpoint_rows.groupby("method", sort=False):
        np.savez_compressed(output/f"criterion_b_{name}.npz",
                            output=np.stack([estimates[i] for i in group.index]),
                            method=name,episode=group.episode.to_numpy(),
                            action=ACTIONS,aggregation=AGGREGATIONS,eligible=eligible.reshape(51,51))
    differences = []
    for row, grid in zip(checkpoint_rows.itertuples(), estimates):
        if row.method not in final or row.episode!=finals.loc[finals.method==row.method,"episode"].iat[0]:
            continue
        with np.load(source/f"{row.method}_evaluation_a.npz") as original:
            a=original["output"][-1,0,3].reshape(2,N_GRID)
        b=grid[0,3].reshape(2,N_GRID)
        d=np.abs(a[:,eligible]-b[:,eligible])
        differences.append(dict(method=row.method,episode=row.episode,
                                generator_mean_abs=d[0].mean(),motor_mean_abs=d[1].mean(),
                                generator_max_abs=d[0].max(),motor_max_abs=d[1].max()))
    pd.DataFrame(differences).to_csv(root/"validation"/"initial_state_evaluation"/"methods_a_b_difference.csv",index=False)
    thresholds=[]
    for name, group in primary.groupby("method",sort=False):
        group=group.sort_values("episode")
        for hazard in HAZARDS:
            for level in MAE_LEVELS:
                field="mae_"+hazard
                reached=group[group[field]<=level]
                first=reached.iloc[0] if len(reached) else None
                thresholds.append(dict(method=name,hazard=hazard,mae_threshold=level,
                                       first_episode=int(first.episode) if first is not None else None,
                                       first_elapsed_h=first.elapsed_h if first is not None else None,
                                       first_critic_updates=int(first.critic_updates) if first is not None else None,
                                       first_transitions=int(first.cumulative_transitions) if first is not None else None,
                                       rises_above_later=bool(group.loc[group.episode>first.episode,field].gt(level).any()) if first is not None else None))
    pd.DataFrame(thresholds).to_csv(output/"common_mae_thresholds.csv",index=False)
    if args.bootstrap:
        chosen=[(name,None) for name in names]
        chosen += [(name,(0,j)) for name in RUNS_KEYS for j in (0,1,2)]
        bootstrap(final,label,count,eligible,chosen,output,args.bootstrap)
        center_paired_intervals(output)


RUNS_KEYS = tuple(SERIES)[:4]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=PACKAGE)
    parser.add_argument("--repetitions",type=int,default=200)
    parser.add_argument("--bootstrap",type=int,default=240)
    parser.add_argument("--no-trial-export", action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    compare(args)


if __name__=="__main__":
    main()
