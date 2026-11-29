"""Run with: python app.py  (after completing the training notebook)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
import torch

from src.peakrestore import load_checkpoint, mask_batch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results'
BASE_FILE = OUTPUT / 'models' / 'baseline.pt'
BEST_FILE = OUTPUT / 'models' / 'peakrestore.pt'
DEMO_FILE = OUTPUT / 'demo_windows.npz'
for filepath in [BASE_FILE, BEST_FILE, DEMO_FILE]:
    if not filepath.exists():
        raise FileNotFoundError(f'{filepath.name} is missing. Complete the Colab training notebook and copy the results folder into this project first.')

baseline, base_meta = load_checkpoint(BASE_FILE)
improved, improved_meta = load_checkpoint(BEST_FILE)
with np.load(DEMO_FILE) as obj:
    demo_raw = obj['raw'].copy()
    demo_valid = obj['valid'].copy()

SCENARIOS = ['random10', 'random20', 'block5', 'block10', 'block20']


def run_demo(window_number, scenario):
    i = int(window_number)-1
    raw = demo_raw[i:i+1]
    valid = demo_valid[i:i+1]
    masks = mask_batch(valid, scenario, np.random.default_rng(7020+i*31+SCENARIOS.index(scenario)))
    observed = valid & ~masks

    def reconstruct(model, meta):
        x = np.zeros_like(raw, dtype=np.float32)
        x[observed] = (raw[observed]-meta['mean'])/meta['std']
        inp=np.stack([x,observed.astype(np.float32)],axis=1)
        with torch.no_grad():
            pred,_=model(torch.from_numpy(inp),deterministic=True)
        return pred.numpy()[0]*meta['std']+meta['mean']

    base = reconstruct(baseline,base_meta)
    better = reconstruct(improved,improved_meta)
    positions = np.arange(60)
    fig,ax=plt.subplots(figsize=(11,4.4))
    ax.plot(positions,raw[0],label='True consumption',linewidth=1.7)
    ax.scatter(positions[~observed[0]],raw[0,~observed[0]],marker='x',s=40,label='Artificially masked readings')
    ax.plot(positions,base,'--',label='Baseline VAE',alpha=.9)
    ax.plot(positions,better,'--',label='PeakRestore-VAE',alpha=.9)
    ax.set_xlabel('Minute within 60-minute window')
    ax.set_ylabel('Global active power (kW)')
    ax.set_title('Smart-meter gap reconstruction')
    ax.legend(fontsize=8,ncol=2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    selected = masks[0] & valid[0]
    if selected.any():
        baseline_error=float(np.mean(np.abs(base[selected]-raw[0,selected])))
        improved_error=float(np.mean(np.abs(better[selected]-raw[0,selected])))
        message=f'Masked-reading MAE: baseline {baseline_error:.4f} kW; PeakRestore {improved_error:.4f} kW. Lower is better.'
    else:
        message='No valid masked readings were available in this window.'
    return fig,message

with gr.Blocks(title='PeakRestore-VAE') as app:
    gr.Markdown('# PeakRestore-VAE: Smart-Meter Gap Reconstruction')
    gr.Markdown('Compare the standard and peak-weighted variational autoencoders on held-out electricity measurements. The original values are hidden from the models at artificially masked positions.')
    with gr.Row():
        window_number=gr.Slider(1,len(demo_raw),value=1,step=1,label='Test window')
        scenario=gr.Dropdown(choices=SCENARIOS,value='block10',label='Missing-data scenario')
    button=gr.Button('Reconstruct missing readings',variant='primary')
    chart=gr.Plot(label='Reconstruction comparison')
    score=gr.Textbox(label='Result',interactive=False)
    button.click(fn=run_demo,inputs=[window_number,scenario],outputs=[chart,score])
    app.load(fn=run_demo,inputs=[window_number,scenario],outputs=[chart,score])

if __name__=='__main__':
    app.launch()
