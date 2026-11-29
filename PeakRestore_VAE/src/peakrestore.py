"""PeakRestore-VAE: reproducible preprocessing, training, and evaluation."""
from __future__ import annotations

import io
import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

URL = 'https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip'
DATA_NAME = 'household_power_consumption.txt'
WINDOW = 60
SEED = 2026


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def obtain_dataset(data_dir):
    """Download the official UCI zip only when a local text file is not present."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / DATA_NAME
    if target.exists() and target.stat().st_size > 1000:
        return target
    archive = folder / 'household_power_consumption.zip'
    if not archive.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0 PeakRestore-VAE research'})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, archive.open('wb') as out:
                import shutil
                shutil.copyfileobj(response, out)
        except Exception as exc:
            raise RuntimeError('UCI download failed. Download Dataset 235 from the UCI website and place household_power_consumption.txt in the data/ folder.') from exc
    with zipfile.ZipFile(archive) as zipped:
        names = [n for n in zipped.namelist() if n.endswith(DATA_NAME)]
        if not names:
            raise ValueError('The UCI archive did not include the expected household_power_consumption.txt file.')
        with zipped.open(names[0]) as source, target.open('wb') as output:
            import shutil
            shutil.copyfileobj(source, output)
    return target


def load_power_data(path):
    frame = pd.read_csv(path, sep=';', usecols=['Date','Time','Global_active_power'],
                        na_values=['?', ''], low_memory=False)
    timestamps = pd.to_datetime(frame['Date']+' '+frame['Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    frame = pd.DataFrame({'timestamp': timestamps,
                          'power': pd.to_numeric(frame['Global_active_power'], errors='coerce')})
    frame = frame.dropna(subset=['timestamp']).sort_values('timestamp')
    frame = frame.drop_duplicates('timestamp', keep='first').set_index('timestamp')
    # Reindexing ensures one 60-row window always represents 60 consecutive minutes.
    index = pd.date_range(frame.index.min(), frame.index.max(), freq='min')
    return frame.reindex(index)['power'].astype('float32')


def split_series(series):
    n = len(series)
    a, b = int(n*.70), int(n*.85)
    return {'train': series.iloc[:a], 'val': series.iloc[a:b], 'test': series.iloc[b:]}, {
        'train_end': str(series.index[a-1]), 'validation_end': str(series.index[b-1]),
        'test_end': str(series.index[-1])}


def window_data(series, mean, std, max_windows, seed):
    """Nonoverlapping windows; sampled in sorted order, independently in each split."""
    values = series.to_numpy(dtype=np.float32)
    n = len(values)//WINDOW
    raw = values[:n*WINDOW].reshape(n,WINDOW)
    valid = np.isfinite(raw)
    # Require at least 50 valid points; 60-minute windows retain real gaps correctly.
    good = np.flatnonzero(valid.sum(axis=1)>=50)
    if max_windows and len(good)>max_windows:
        rng = np.random.default_rng(seed)
        good = np.sort(rng.choice(good, size=max_windows, replace=False))
    raw = raw[good]
    valid = valid[good]
    norm = np.zeros_like(raw, dtype=np.float32)
    norm[valid] = (raw[valid]-mean)/std
    return {'raw':raw, 'norm':norm, 'valid':valid}


def mask_batch(valid, scenario, rng):
    valid = np.asarray(valid, dtype=bool)
    n,t = valid.shape
    masks = np.zeros_like(valid, dtype=bool)
    if scenario in ('random10','random20'):
        rate = .1 if scenario=='random10' else .2
        masks = (rng.random(valid.shape)<rate) & valid
    elif scenario in ('block5','block10','block20'):
        length = int(scenario[5:])
        starts = rng.integers(0, t-length+1, size=n)
        masks = (np.arange(t)[None,:]>=starts[:,None]) & (np.arange(t)[None,:] < starts[:,None]+length) & valid
    else:
        raise ValueError('Unknown scenario: '+str(scenario))
    # Enforce at least one valid masked position per window, if any valid readings exist.
    empty = np.flatnonzero((masks.sum(axis=1)==0) & valid.any(axis=1))
    for i in empty:
        masks[i, rng.choice(np.flatnonzero(valid[i]))] = True
    return masks


class PowerWindows(Dataset):
    def __init__(self, arrays, scenario='mixed', seed=SEED):
        self.x = arrays['norm']
        self.valid = arrays['valid']
        self.scenario = scenario
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.x)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        scenario = self.scenario
        if scenario=='mixed':
            scenario = ('random10','random20','block5','block10','block20')[(index+self.epoch)%5]
        rng = np.random.default_rng(self.seed+index*1009+self.epoch*1000003)
        mask = mask_batch(self.valid[index:index+1],scenario,rng)[0]
        observed = self.valid[index] & ~mask
        inp = np.stack([np.where(observed,self.x[index],0.0),observed.astype(np.float32)])
        return (torch.from_numpy(inp.astype(np.float32)),torch.from_numpy(self.x[index]),
                torch.from_numpy(mask.astype(np.float32)))


class DenoisingVAE(nn.Module):
    def __init__(self, latent_dim=12, hidden=128):
        super().__init__()
        self.latent_dim=latent_dim
        self.hidden=hidden
        self.encoder = nn.Sequential(nn.Flatten(),nn.Linear(2*WINDOW,hidden),nn.ReLU(),
                                     nn.Linear(hidden,hidden//2),nn.ReLU())
        self.mu = nn.Linear(hidden//2,latent_dim)
        self.logvar = nn.Linear(hidden//2,latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim,hidden//2),nn.ReLU(),
                                     nn.Linear(hidden//2,hidden),nn.ReLU(),
                                     nn.Linear(hidden,WINDOW))

    def forward(self,x,deterministic=False):
        h=self.encoder(x)
        mu=self.mu(h)
        logvar=self.logvar(h).clamp(-12,8)
        if deterministic:
            z=mu
        else:
            z=mu+torch.exp(.5*logvar)*torch.randn_like(mu)
        reconstruction=self.decoder(z)
        kl=-.5*(1+logvar-mu.square()-logvar.exp()).sum(dim=1).mean()
        return reconstruction,kl


def objective(recon,target,mask,threshold_scaled,alpha,beta,kl):
    weights=1.0+alpha*(target>threshold_scaled).float()
    wm=weights*mask
    # Per-window mean avoids bias towards rows that happen to mask more values.
    loss=((recon-target).square()*wm).sum(dim=1)/wm.sum(dim=1).clamp_min(1)
    return loss.mean()+beta*kl,loss.mean()


def train_model(train_arrays,val_arrays,threshold_scaled,alpha,beta,seed=SEED,
                epochs=10,batch_size=256,learning_rate=1e-3,patience=3,device='cpu',selection_threshold_scaled=None):
    set_seed(seed)
    model=DenoisingVAE().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    train_dataset=PowerWindows(train_arrays,scenario='mixed',seed=seed)
    val_dataset=PowerWindows(val_arrays,scenario='random20',seed=seed+47)
    train_loader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    history=[]
    best=float('inf')
    best_state=None
    no_improvement=0
    for epoch in range(epochs):
        train_dataset.set_epoch(epoch)
        model.train()
        losses=[]
        for inp,target,mask in train_loader:
            inp,target,mask=inp.to(device),target.to(device),mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction,kl=model(inp)
            loss,_=objective(reconstruction,target,mask,threshold_scaled,alpha,beta,kl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0)
            optimizer.step()
            losses.append(loss.item()*len(inp))
        model.eval()
        val_errors=[]
        val_peak=[]
        val_kl=[]
        with torch.no_grad():
            for inp,target,mask in val_loader:
                inp,target,mask=inp.to(device),target.to(device),mask.to(device)
                reconstruction,kl=model(inp,deterministic=True)
                # Selection loss is unweighted for every configuration.
                error=(reconstruction-target).abs()
                masked=mask.bool()
                peaks=masked & (target>(threshold_scaled if selection_threshold_scaled is None else selection_threshold_scaled))
                if masked.any():val_errors.extend(error[masked].cpu().tolist())
                if peaks.any():val_peak.extend(error[peaks].cpu().tolist())
                val_kl.append(kl.item())
        peak_mae=float(np.mean(val_peak)) if val_peak else float('inf')
        overall_mae=float(np.mean(val_errors)) if val_errors else float('inf')
        # Same validation target across epochs / variants; never test-set selection.
        monitor=peak_mae if np.isfinite(peak_mae) else overall_mae
        history.append({'epoch':epoch+1,'train_loss':sum(losses)/len(train_dataset),
                        'val_masked_mae_scaled':overall_mae,'val_high_load_mae_scaled':peak_mae,
                        'val_kl':float(np.mean(val_kl))})
        print(f'alpha={alpha:g} | epoch={epoch+1}/{epochs} | training={history[-1]["train_loss"]:.4f} | val MAE={overall_mae:.4f} | val high-load MAE={peak_mae:.4f}')
        if monitor < best-1e-5:
            best=monitor
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            no_improvement=0
        else:
            no_improvement+=1
            if no_improvement>=patience:break
    model.load_state_dict(best_state)
    return model,history


def predict_windows(model,arrays,scenario,seed,device,batch_size=512):
    rng=np.random.default_rng(seed)
    mask=mask_batch(arrays['valid'],scenario,rng)
    observed=arrays['valid'] & ~mask
    inp=np.stack([np.where(observed,arrays['norm'],0),observed.astype(np.float32)],axis=1).astype(np.float32)
    model.eval()
    recon=[]
    latency=[]
    with torch.no_grad():
        for i in range(0,len(inp),batch_size):
            batch=torch.from_numpy(inp[i:i+batch_size]).to(device)
            if device.startswith('cuda'):torch.cuda.synchronize()
            start=time.perf_counter()
            estimate,_=model(batch,deterministic=True)
            if device.startswith('cuda'):torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            latency.append(1000*elapsed/len(batch))
            recon.append(estimate.cpu().numpy())
    return np.concatenate(recon),mask,float(np.median(latency))


def local_peak_mask(raw,valid,threshold):
    mask=np.zeros_like(valid,dtype=bool)
    mask[:,1:-1]=(valid[:,1:-1]&valid[:,:-2]&valid[:,2:] &
                   (raw[:,1:-1]>raw[:,:-2]) & (raw[:,1:-1]>raw[:,2:]) &
                   (raw[:,1:-1]>threshold))
    return mask


def summarize_prediction(pred_scaled,arrays,mask,mean,std,threshold,latency_ms):
    raw=arrays['raw']
    pred=pred_scaled*std+mean
    truth=np.isfinite(raw)
    eligible=mask & truth
    diff=pred-raw
    high=eligible & (raw>threshold)
    peaks=eligible & local_peak_mask(raw,truth,threshold)
    result={'masked_count':int(eligible.sum()),'high_load_count':int(high.sum()),
            'masked_peak_count':int(peaks.sum()),'masked_mae':float(np.mean(np.abs(diff[eligible]))) if eligible.any() else None,
            'masked_rmse':float(np.sqrt(np.mean(diff[eligible]**2))) if eligible.any() else None,
            'high_load_mae':float(np.mean(np.abs(diff[high]))) if high.any() else None,
            'peak_magnitude_bias':float(np.mean(diff[peaks])) if peaks.any() else None,
            'peak_recovery_20pct':float(100*np.mean(np.abs(diff[peaks])/raw[peaks]<=.20)) if peaks.any() else None,
            'latency_ms_per_window':latency_ms}
    return result


def interpolation_baseline(arrays,mask):
    estimates=np.empty_like(arrays['raw'])
    for i,(row,valid,masked) in enumerate(zip(arrays['raw'],arrays['valid'],mask)):
        observed=valid & ~masked
        values=pd.Series(np.where(observed,row,np.nan))
        if observed.any():
            estimates[i]=values.interpolate(method='linear',limit_direction='both').to_numpy(dtype=np.float32)
        else: estimates[i]=np.nan
    return estimates


def save_checkpoint(path,model,mean,std,threshold,alpha,threshold_quantile):
    torch.save({'state_dict':model.cpu().state_dict(),'mean':float(mean),'std':float(std),
                'threshold':float(threshold),'alpha':float(alpha),'quantile':float(threshold_quantile),
                'latent_dim':model.latent_dim,'hidden':model.hidden},path)


def load_checkpoint(path,device='cpu'):
    # weights_only supported by PyTorch 2.1+; checkpoints are produced by this project.
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    model=DenoisingVAE(checkpoint['latent_dim'],checkpoint['hidden']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model,checkpoint
