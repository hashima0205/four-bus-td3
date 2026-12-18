import sys,numpy as np,pandas as pd
from pathlib import Path
from PIL import Image
o=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(o.parent/'revision_fixed_uninterrupted/code'))
from assemble_revision import figure_pixel_audit as check,montage_rect
z=np.load(o/'data/scheduled_horizon_safety_probabilities.npz')
q=z['probability']
m=pd.read_csv(o/'data/mae_condition_a.csv')
mc=np.load(o.parent/'data/monte_carlo/independent_monte_carlo_grid.npz')['probability']
assert len(m)==60
for k,rows in m.groupby('method'):
 v=q if k=='scheduled_horizon' else np.load(o.parent/'revision_fixed_uninterrupted/data'/f'{k}_safety_probabilities.npz')['probability']
 np.testing.assert_allclose(abs(v-mc).mean((2,3)),rows[['mae_generator','mae_motor']],atol=1e-7)
d=o/'figures/scheduled_horizon'
for f in d.glob('individual/*.png'):
 n=int(f.name.split('_')[2][:-1])//100-1
 check(f,[((18.5,12,48,51),q[n,int('_motor' in f.name)])])
for f in d.glob('*progress*.png'):
 n=6 if '500k' in f.name else 5
 check(f,[(montage_rect('scheduled_horizon',i,j,n),q[-n+i,j]) for i in range(n) for j in range(2)])
for f in o.rglob('*.png'):
 with Image.open(f) as im:
  assert abs(im.info['dpi'][0]-600)<.02
  im.verify()
print('OK')
im=Image.new('RGB',(820,620),'white')
for f,xy,w in [(d/'combined/scheduled_horizon_2000k.png',(0,0),810),(d/'scheduled_horizon_final_stage_mae.png',(0,345),400),(o/'figures/comparison/mae_vs_training_time_motor.png',(410,345),400)]:
 a=Image.open(f);a.thumbnail((w,340 if w>400 else 270));im.paste(a,xy)
im.save('/tmp/gpu4check.png')
