"""Compare saved 100k checkpoints on one fixed development reference set."""
from run_td3_measurement_legacy7_1m import ROOT, completed_run
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from plot_multicritic_jointunsafe_results import load_critic, evaluate_grid, grid_edges, wilson

FIRST=ROOT/'logs/TD3/case1/physical_initial_p0sd15_r200k_u30_1m'
SECOND=ROOT/'logs/TD3/case1/physical_initial_p0sd15_continue_2m'
OUT=ROOT/'logs/physical_initial_checkpoint_timeline'
EPISODES=np.arange(100000,2000001,100000)


def evaluate():
    torch.set_num_threads(1)
    first = completed_run(FIRST)
    second = completed_run(SECOND)
    d=pd.read_csv(second/'metrics.csv')
    c=json.loads((second/'config.json').read_text())
    assert len(d)==1000000 and d.episode.min()==1000001 and d.episode.max()==2000000
    assert (d.initial_P0_pu==15.).all()
    x=d[['initial_'+n for n in c['state_names']]].to_numpy(np.float32)
    y=d[['angle_safe','slip_safe']].to_numpy(float)
    px=d.initial_Pm_pu.to_numpy()*100;rx=d.initial_motor_ratio.to_numpy()
    pm=np.linspace(300,450,51);ratio=np.linspace(0,.4,51);curve_pm=np.linspace(300,450,31)
    ii=np.digitize(px,grid_edges(pm))-1;jj=np.digitize(rx,grid_edges(ratio))-1
    assert ((ii>=0)&(ii<51)&(jj>=0)&(jj<51)).all()
    ids=ii*51+jj;count=np.bincount(ids,minlength=2601)
    assert (count>0).all()
    def heat(values):
        return np.stack([np.bincount(ids,weights=values[:,k],minlength=2601)/count for k in range(2)]).reshape(2,51,51)
    selected=np.abs(rx-.2)<=.01
    ci=np.digitize(px[selected],grid_edges(curve_pm))-1;cn=np.bincount(ci,minlength=31)
    assert (cn>0).all()
    def curve(values):
        return np.stack([np.bincount(ci,weights=values[selected,k],minlength=31)/cn for k in range(2)])
    mc=heat(y);curve_mc=curve(y)
    intervals=[wilson(curve_mc[k]*cn,cn) for k in range(2)]
    lows=np.stack([v[0] for v in intervals]);highs=np.stack([v[1] for v in intervals])
    region=(px>=420)&(px<=440)&(rx>=0)&(rx<=.1)
    region_mc=y[region].mean(0)
    mc_lo,mc_hi=wilson(y[region].sum(0),np.full(2,region.sum()))
    heat_cache=ROOT/'initial_state_data/initial_states_pm300-450_51_mr0-0p4_51.npz'
    curve_cache=ROOT/'initial_state_data/initial_states_pm300-450_31_mr0p2.npz'
    all_heat=[];all_fixed=[];all_curve=[];all_curve_fixed=[];rows=[];hashes={}
    for ep in EPISODES:
        path=(first if ep<=1000000 else second)/f'agent-{ep}'
        net=load_critic(path)
        with torch.no_grad():
            pred=np.concatenate([torch.minimum(*net(torch.from_numpy(a),torch.zeros(len(a),1))).numpy()
                                 for a in np.array_split(x,100)])
        assert np.isfinite(pred).all()
        h=heat(pred);cr=curve(pred)
        hp,hr,fixed=evaluate_grid(net,heat_cache,c)
        cp,rr,cf=evaluate_grid(net,curve_cache,c)
        np.testing.assert_allclose(hp,pm);np.testing.assert_allclose(hr,ratio);np.testing.assert_allclose(cp,curve_pm)
        all_heat.append(h);all_fixed.append(fixed);all_curve.append(cr);all_curve_fixed.append(cf[:,:,0])
        row=dict(episode=int(ep),reference_samples=len(d),critical_samples=int(region.sum()))
        for k in range(2):
            row.update({f'q{k}_critical_mean':float(pred[region,k].mean()),f'mc{k}_critical_mean':float(region_mc[k]),
                        f'q{k}_critical_brier':float(np.mean((pred[region,k]-y[region,k])**2)),
                        f'q{k}_brier':float(np.mean((pred[:,k]-y[:,k])**2)),
                        f'q{k}_grid_mae':float(np.abs(h[k]-mc[k]).mean())})
        rows.append(row);hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        print(f'{ep}: critical Q1={row["q1_critical_mean"]:.4f}, MC={region_mc[1]:.4f}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'checkpoint_metrics.csv',index=False)
    np.savez_compressed(OUT/'checkpoint_plot_data.npz',episodes=EPISODES,pm=pm,ratio=ratio,
        q=np.stack(all_heat),fixed_q=np.stack(all_fixed),mc=mc,count=count.reshape(51,51),
        curve_pm=curve_pm,curve_q=np.stack(all_curve),curve_fixed_q=np.stack(all_curve_fixed),
        curve_mc=curve_mc,curve_low=lows,curve_high=highs,curve_count=cn,
        region_mc=region_mc,region_low=mc_lo,region_high=mc_hi)
    meta=dict(reference=str(second/'metrics.csv'),reference_episode_range=[1000001,2000000],reference_samples=len(d),
        requested_episodes=list(range(250000,2000001,250000)),available_episodes=EPISODES.tolist(),
        unavailable_requested_episodes=[250000,750000,1250000,1750000],
        inference='Minimum of twins, action0; actual saved physical initial dynamics with nominal P0/ratio inputs',
        fixed_slice='Existing nominal-state NPZ with the run time encoding; supplementary comparison',
        conditions='Nominal P0=1500 MW; simulation P0 SD15 MW; ratio SD0.05 clipped0-0.4',
        curve_nominal_ratio_interval=[.19,.21],critical_pm=[420,440],critical_nominal_ratio=[0,.1],
        caveat='Common retrospective development reference. Later checkpoints trained on these data; not independent validation.',
        continuation_boundary='At 1M: models and optimizers restored, replay rebuilt, rollout RNG stream changed.',
        checkpoint_sha256=hashes)
    (OUT/'conditions.json').write_text(json.dumps(meta,indent=2))


def plot(episodes):
    z=np.load(OUT/'checkpoint_plot_data.npz');t=pd.read_csv(OUT/'checkpoint_metrics.csv')
    pm=z['pm'];ratio=z['ratio'];cp=z['curve_pm']
    indexes=[int(np.flatnonzero(z['episodes']==ep)[0]) for ep in episodes]
    with PdfPages(OUT/'checkpoint_heatmaps.pdf') as pdf:
        for i in indexes:
            ep=int(z['episodes'][i]);fig,axes=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
            for k in range(2):
                for col,(values,title) in enumerate([(z['fixed_q'][i,k],'Fixed nominal-state Q'),(z['q'][i,k],'Q mean: matched inputs'),(z['mc'][k],'MC: same reference')]):
                    im=axes[k,col].pcolormesh(grid_edges(ratio),grid_edges(pm),values,vmin=0,vmax=1,cmap='viridis',rasterized=True)
                    axes[k,col].set(title=f'{["Angle (Q0)","Slip (Q1)"][k]} | {title}',xlabel='Nominal motor_ratio',ylabel='Pm [MW]',xlim=(0,.4),ylim=(300,450))
                    from matplotlib.patches import Rectangle
                    axes[k,col].add_patch(Rectangle((0,420),.1,20,fill=False,edgecolor='red',lw=1.2))
            fig.colorbar(im,ax=axes,label='Q / terminal mechanism-safety probability')
            fig.suptitle(f'Checkpoint: {ep:,} episodes | nominal P0=1500 MW | simulation SD: P0 15 MW, ratio 0.05\nCommon reference: continuation 1M training rollouts; red box: region of interest')
            pdf.savefig(fig,dpi=150);plt.close(fig)
    with PdfPages(OUT/'checkpoint_mc_curves.pdf') as pdf:
        for i in indexes:
            ep=int(z['episodes'][i]);fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
            for k in range(2):
                a=axes[k];a.plot(cp,z['curve_q'][i,k],'o-',ms=3,label='TD3: matched-input mean')
                a.plot(cp,z['curve_fixed_q'][i,k],':',color='tab:green',label='TD3: fixed slice (ratio=0.2)')
                a.plot(cp,z['curve_mc'][k],'s--',ms=3,color='tab:orange',label='MC: common reference')
                a.fill_between(cp,z['curve_low'][k],z['curve_high'][k],color='tab:orange',alpha=.2,label='MC 95% Wilson CI')
                a.set(title=['Angle safety (Q0)','Slip safety (Q1)'][k],xlabel='Pm [MW]',ylim=(-.03,1.03));a.grid(alpha=.25);a.legend(fontsize=8)
            axes[0].set_ylabel('Q / terminal mechanism-safety probability')
            fig.suptitle(f'{ep:,} episodes | nominal P0=1500 MW | matched TD3/MC: nominal ratio=0.20 +/- 0.01\nSimulation errors: P0 SD15 MW, ratio SD0.05; action=0')
            fig.text(.5,.02,'Same continuation 1M reference on every page; in-sample for later checkpoints, not independent validation.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.05,1,.9));pdf.savefig(fig);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True);ep=t.episode/1000000
    for k in range(2):
        axes[0,0].plot(ep,t[f'q{k}_critical_mean'],'o-',label=f'Q{k}')
        axes[0,0].axhline(z['region_mc'][k],ls='--',color=f'C{k}',label=f'MC{k}')
        axes[0,0].fill_between(ep,z['region_low'][k],z['region_high'][k],color=f'C{k}',alpha=.15)
        axes[0,1].plot(ep,t[f'q{k}_critical_brier'],'o-',label=f'Q{k}')
        axes[1,0].plot(ep,t[f'q{k}_grid_mae'],'o-',label=f'Q{k}')
        axes[1,1].plot(ep,t[f'q{k}_brier'],'o-',label=f'Q{k}')
    for a,title in zip(axes.flat,['Region: mean Q vs MC','Region: Brier score (lower is better)','All grid bins: mean absolute calibration error','All reference samples: Brier score']):
        a.set(title=title,xlabel='Cumulative episodes [million]');a.axvline(1.,color='gray',ls=':');a.grid(alpha=.25);a.legend()
    axes[0,0].set_ylim(-.02,1.02)
    fig.suptitle('Checkpoint evolution on identical reference inputs\nRegion: Pm420-440 MW, nominal ratio0-0.1 | dotted line: continuation with rebuilt replay')
    fig.savefig(OUT/'learning_progress.png',dpi=180);plt.close(fig)
    meta=json.loads((OUT/'conditions.json').read_text());meta['plotted_episodes']=episodes
    (OUT/'conditions.json').write_text(json.dumps(meta,indent=2))
    print('Saved PDF pages:',len(indexes),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluate-only',action='store_true');p.add_argument('--plot-only',action='store_true')
    p.add_argument('--plot-episodes',type=int,nargs='+');a=p.parse_args();OUT.mkdir(parents=True, exist_ok=True)
    if not a.plot_only:evaluate()
    if not a.evaluate_only:plot(a.plot_episodes or EPISODES.tolist())
