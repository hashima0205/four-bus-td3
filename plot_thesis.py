"""Render thesis figures from the supplied grids. No training or MC runs."""
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
paper = root/'thesis_4_4_2/4bus_learning'
sys.path.insert(0, str(paper/'code'))
import plot
from plot_validation import configure


def render_mc():
    configure()
    plot.FORMATS = ('png',)
    target = paper/'revision_gpu/figures/monte_carlo'
    data = np.load(paper/'data/monte_carlo/independent_monte_carlo_grid.npz')
    pm, ratio = data['pm_mw'], data['nominal_motor_ratio']
    grid = plot.grid_edges(pm), plot.grid_edges(ratio)
    df = pd.read_csv(root/'case5/actor_mc/results/grid.csv')
    np.testing.assert_allclose(df.pm_mw, np.repeat(pm, len(ratio)))
    np.testing.assert_allclose(df.nominal_motor_ratio, np.tile(ratio, len(pm)))
    assert df.valid.eq(200).all() and (data['count']==200).all()
    q = np.stack([(df[key+'_safe']/df.valid).to_numpy().reshape(51,51)
                  for key in ('generator','motor')])
    for stem, values in [('actor_mc', q), ('monte_carlo_safety_probability', data['probability'])]:
        for draw in (plot.individual, plot.pair):
            draw(target, target, stem, grid, values, 'モンテカルロ法', '')


if __name__ == '__main__':
    render_mc()
    for script in ['compensation/code/plot.py','revision_gpu/code/render.py']:
        subprocess.run([sys.executable, str(paper/script)],check=True)
