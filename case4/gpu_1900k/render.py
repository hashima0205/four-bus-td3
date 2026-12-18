from pathlib import Path
import sys,json,numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'thesis_4_4_2/4bus_learning/code'))
import evaluate_checkpoints as e,plot as p
from plot import style,plt
from PIL import Image
path=next(root.glob('case4/logs/*gpu*/1215_104754/agent-1900000'))
model,_=e.read_model(root,path,json.loads(path.with_name('config.json').read_text()))
x,y,s=e.load_grid(root/e.STATE_GRID)
t=e.forecast(model,s).transpose(0,2,1).reshape(2,2,51,51)
q=t.min(0)
print(q.mean((1,2)),q[:,x>=420][:,:,y<=.1].mean((1,2)))
np.savez_compressed(out/'gpu_1900k.npz',pm_mw=x,nominal_motor_ratio=y,states=s,twins=t,probability=q,hazards=e.HAZARDS,action=0,checkpoint=str(path),episode=1900000)
p.FORMATS=['png']
plt.rcParams.update({
    "font.family": style.FONT, "font.size": style.FONT_SIZE, "mathtext.fontset": "cm",
    "axes.linewidth": style.AXIS_WIDTH, "axes.unicode_minus": False,
    "xtick.major.size": style.TICK_LENGTH, "ytick.major.size": style.TICK_LENGTH,
    "xtick.major.width": style.TICK_WIDTH, "ytick.major.width": style.TICK_WIDTH,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
for f in (p.pair,p.individual):
 f(out,out,'gpu_1900k',(p.grid_edges(x),p.grid_edges(y)),q,'スケジューリング','190万エピソード')
im=Image.open(out/'combined/gpu_1900k.png')
im.thumbnail((1050,550))
im.save(out/'preview.png')
for img in f.rglob('*.png'):
    if 'individual' in img.parts or '_a4' in img.name: continue
    if img.name.endswith(('progress_unlabeled.png','sequence_unlabeled.png')) or img.name=='scheduled_horizon_final_stage_mae.png' or (img.name.startswith(('mae_vs_training_time','mae_vs_critic_updates','mae_vs_episodes_stage_switches')) and img.stem.endswith(('motor','generator'))):
        dst=o/'overleaf_upload'/img.relative_to(f).parts[0]/img.name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(img,dst)
