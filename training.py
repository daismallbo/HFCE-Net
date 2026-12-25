"""Shared HFCE-Net training objective, checkpoint I/O and test metrics."""
import copy
import csv
import os
import random
import time
from uuid import uuid4

import numpy as np
import torch

from model import HFCENet


def initialize(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    net = HFCENet().to(device).train()
    return net, copy.deepcopy(net).eval(), np.random.default_rng(seed)


def objective(members, target, step, cap):
    """Supervise all eight members. Step counts completed optimizer updates."""
    error = members - target[:, None]
    risk = torch.expm1(torch.where(error < 0, -error * cap / 13, error * cap / 10))
    mse = (error.square() * torch.where(error > 0, 1.2, 1.)).mean()
    return mse + .006 * min(step / 300, 1.) * risk.mean()


def metrics(predicted, target):
    e = np.asarray(predicted, np.float64) - np.asarray(target, np.float64)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all():
        raise ValueError('Invalid prediction or label vector')
    penalty = np.expm1(np.where(e < 0, -e / 13, e / 10))
    return dict(n=len(e), rmse=float(np.sqrt(np.mean(e ** 2))), score=float(penalty.sum()))


def save_model(path, ema, scaler, **settings):
    """Store only the inference weights and fitted training statistics."""
    tmp = path.with_suffix('.' + uuid4().hex + '.tmp')
    torch.save(dict(weights=ema.cpu().state_dict(), scaler=scaler, settings=settings), tmp)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.25 * (attempt + 1))


def load_model(path, device, **settings):
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing. Run --stage train with this output directory first.')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['settings'] != settings:
        raise ValueError(f'Incompatible checkpoint: {path}')
    net = HFCENet().to(device).eval()
    net.load_state_dict(ck['weights'])
    return net, ck['scaler']


def write_metrics(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['unit']:>8}  n={row['n']:5d}  RMSE={row['rmse']:.6f}  "
              f"Score={row['score']:.6f}", flush=True)
