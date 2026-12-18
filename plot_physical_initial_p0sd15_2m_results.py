"""Final-model plots against nominal-bin MC labels from the same training run."""
from run_td3_measurement_legacy7_1m import ROOT, completed_run
import json
import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from plot_multicritic_jointunsafe_results import load_critic, evaluate_grid, grid_edges, binned_mc, wilson


def main():
    torch.set_num_threads(1)
    run = completed_run(ROOT/'logs/TD3/case1/physical_initial_p0sd15_continue_2m')
    out = run/'evaluation_agent_2000000'
    out.mkdir(exist_ok=True)
    config = json.loads((run/'config.json').read_text())
    assert config['initial_dynamic_state_mode'] == 'physical'
    assert config['parameter_mode'] == 'nominal_input_noisy_simulation'
    assert config['measurement_p0_std'] == 15. and config['measurement_ratio_std'] == .05
    data = pd.read_csv(run/'metrics.csv')
    assert len(data) == 1000000 and data.episode.min() == 1000001 and data.episode.max() == 2000000
    assert (data.initial_P0_pu == 15.).all()
    labels = data[['angle_safe','slip_safe']].to_numpy()
    assert np.isin(labels,[0,1]).all()
    px = data.initial_Pm_pu.to_numpy()*100
    rx = data.initial_motor_ratio.to_numpy()
    net = load_critic(run/'agent-2000000')
    caches = [ROOT/'initial_state_data/initial_states_pm300-450_51_mr0-0p4_51.npz',
              ROOT/'initial_state_data/initial_states_pm300-450_31_mr0p2.npz']
    for cache in caches:
        with np.load(cache) as d:
            np.testing.assert_allclose(d['p0_mw'],1500.)
    pm,ratio,fixed_q = evaluate_grid(net,caches[0],config)
    states=data[['initial_'+n for n in config['state_names']]].to_numpy(np.float32)
    with torch.no_grad():
        predictions=np.concatenate([torch.minimum(*net(torch.from_numpy(chunk),torch.zeros(len(chunk),1))).numpy()
                                   for chunk in np.array_split(states,100)])
    assert np.isfinite(predictions).all()
    q,_=binned_mc(px,rx,predictions,pm,ratio)
    mc,count = binned_mc(px,rx,labels,pm,ratio)
    assert count.sum() == len(data) and (count>0).all()
    assert np.isfinite(q).all() and np.isfinite(mc).all()
    fig,axes=plt.subplots(2,3,figsize=(16,10),constrained_layout=True)
    for k,hazard in enumerate(['Generator angle','Motor slip']):
        for col,values,title in [(0,fixed_q[k],f'Q{k}: fixed nominal-state slice'),(1,q[k],f'Q{k}: mean on actual initial inputs'),(2,mc[k],f'MC: {hazard}')]:
            im=axes[k,col].pcolormesh(grid_edges(ratio),grid_edges(pm),values,
                shading='flat',vmin=0,vmax=1,cmap='viridis')
            axes[k,col].set(title=title,xlabel='Nominal motor_ratio',ylabel='Pm [MW]',xlim=(0,.4),ylim=(300,450))
    fig.colorbar(im,ax=axes,label='Q / terminal mechanism-safety probability')
    fig.suptitle('2,000,000 episodes | nominal P0=1500 MW | action=0\n'
        'Simulation errors: P0 SD15 MW, ratio SD0.05 (clipped 0-0.4)\n'
        'Left: fixed slice | Middle/right: identical saved initial inputs and terminal labels')
    fig.savefig(out/'td3_mc_heatmap_comparison.png',dpi=200);plt.close(fig)
    np.savez_compressed(out/'heatmap_values.npz',pm_mw=pm,motor_ratio=ratio,q=q,fixed_q=fixed_q,mc=mc,mc_samples=count)
    curve_pm,curve_ratio,curve_q=evaluate_grid(net,caches[1],config)
    np.testing.assert_allclose(curve_ratio,[.2])
    selected=np.abs(rx-.2)<=.01
    bins=grid_edges(curve_pm)
    n=np.histogram(px[selected],bins=bins)[0]
    assert (n>0).all()
    table=pd.DataFrame(dict(pm_mw=curve_pm,nominal_p0_mw=1500.,td3_motor_ratio=.2,mc_samples=n))
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
    for k,hazard in enumerate(['angle','slip']):
        s=np.histogram(px[selected],bins=bins,weights=labels[selected,k])[0]
        probability=s/n;lo,hi=wilson(s,n)
        mean_q=np.histogram(px[selected],bins=bins,weights=predictions[selected,k])[0]/n
        axes[k].plot(curve_pm,mean_q,'o-',ms=3,label=f'TD3 Q{k}: matched-input mean',color='tab:blue')
        axes[k].plot(curve_pm,curve_q[k,:,0],':',label=f'TD3 Q{k}: fixed nominal slice',color='tab:green')
        axes[k].plot(curve_pm,probability,'s--',ms=3,label='MC (saved rollouts)',color='tab:orange')
        axes[k].fill_between(curve_pm,lo,hi,color='tab:orange',alpha=.2,label='95% Wilson CI')
        axes[k].set(title=hazard.capitalize()+' safety',xlabel='Pm [MW]',ylim=(-.03,1.03))
        axes[k].grid(alpha=.25);axes[k].legend()
        table[f'q{k}_matched_mean']=mean_q
        table[f'q{k}_fixed_slice']=curve_q[k,:,0]
        table[f'mc_{hazard}']=probability
        table[f'mc_{hazard}_low']=lo;table[f'mc_{hazard}_high']=hi
    axes[0].set_ylabel('Q / terminal mechanism-safety probability')
    fig.suptitle('TD3 vs MC | 2,000,000 episodes | nominal P0=1500 MW\n'
        'Matched TD3/MC: nominal ratio=0.20 +/- 0.01; fixed slice: ratio=0.2\n'
        'Simulation errors: P0 SD15 MW, ratio SD0.05; action=0')
    fig.text(.5,.015,'MC: additional 1M training rollouts; local Pm bins (5 MW spacing); not independent validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.88))
    fig.savefig(out/'td3_mc_pm_curve_motor_ratio_0p2.png',dpi=200);plt.close(fig)
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(out/'td3_mc_pm_curve_motor_ratio_0p2.csv',index=False)
    info=dict(run=str(run),checkpoint=str(run/'agent-2000000'),config=config,
        td3='min of twins; matched mean uses actual saved physical initial dynamics and nominal parameter columns; fixed slice uses nominal NPZ',
        mc='Additional 1M training terminal labels (episodes 1000001-2000000), grouped by nominal inputs; not independent validation',
        curve_mc_ratio_interval=[.19,.21],curve_mc_samples=int(n.sum()),curve_mc_bin_samples=[int(n.min()),int(n.max())],
        heatmap_mc_bin_samples=[int(count.min()),int(count.max())],
        safety='At first angle>=10 OR slip>=1 termination, or t=390; separate mechanism labels, not separate full-horizon safety',
        grid_mean_absolute_q_mc_difference=np.abs(q-mc).mean(axis=(1,2)).tolist(),
        critical_region={'pm_mw':[420,440],'nominal_ratio':[0,.1],
            'samples':int(((px>=420)&(px<=440)&(rx>=0)&(rx<=.1)).sum()),
            'q_mean':predictions[(px>=420)&(px<=440)&(rx>=0)&(rx<=.1)].mean(0).tolist(),
            'mc_mean':labels[(px>=420)&(px<=440)&(rx>=0)&(rx<=.1)].mean(0).tolist()},
        caveat='Matched-input bin averages are in-sample calibration; fixed nominal-state slice is supplementary.',
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [run/'agent-2000000',*caches]})
    prior=completed_run(ROOT/'logs/TD3/case1/physical_initial_p0sd15_r200k_u30_1m') / 'agent-1000000'
    prior_net=load_critic(prior)
    region=(px>=420)&(px<=440)&(rx>=0)&(rx<=.1)
    with torch.no_grad():
        old_q=torch.minimum(*prior_net(torch.from_numpy(states[region]),torch.zeros(int(region.sum()),1))).numpy()
    info['critical_region']['prior_1m_q_on_same_inputs']=old_q.mean(0).tolist()
    info['comparison_checkpoint']=str(prior)
    (out/'evaluation_conditions.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({k:info[k] for k in ['curve_mc_samples','curve_mc_bin_samples','heatmap_mc_bin_samples','grid_mean_absolute_q_mc_difference','critical_region']},indent=2))
    print(out)


if __name__=='__main__':
    main()
