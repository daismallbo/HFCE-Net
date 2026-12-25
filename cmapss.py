"""C-MAPSS. Each subset has its own scaler and independently trained HFCE-Net."""
import math

import numpy as np
import torch

from model import RECENT, HISTORY, WINDOW
from training import initialize, objective, metrics, save_model, load_model, write_metrics

CAP, SEED, BATCH = 120, 42, 256
# Final update counts selected by the two engine-level validation splits (42, 123).
STEPS = {'FD001': 962, 'FD002': 1438, 'FD003': 833, 'FD004': 1176}
TEST_SIZE = {'FD001': 100, 'FD002': 259, 'FD003': 100, 'FD004': 248}
SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def setting_keys(a):
    return np.column_stack([a[:, 2].round(), a[:, 3].round(2), a[:, 4].round()])


def assign_groups(raw, centers, subset):
    if subset not in ['FD002', 'FD004'] or len(centers) == 1:
        return np.zeros(len(raw), dtype=int)
    scale = np.array([42, 1, 100], dtype=np.float64)
    distance = (((setting_keys(raw)[:, None] - centers[None]) / scale) ** 2).sum(2)
    return np.argmin(distance, axis=1)


def fit_scaler(raw, subset):
    keys = setting_keys(raw)
    centers = np.unique(keys, axis=0) if subset in ['FD002', 'FD004'] else np.zeros((1, 3))
    groups = assign_groups(raw, centers, subset)
    means, stds = [], []
    sensors = np.asarray(SENSORS) + 4
    for group in range(len(centers)):
        values = raw[groups == group][:, sensors]
        if len(values) < 2:
            raise ValueError(f'Not enough training rows for {subset} condition {group}')
        means.append(values.mean(0))
        stds.append(values.std(0).clip(1e-6))
    return {
        'centers': centers.tolist(), 'mean': np.asarray(means).tolist(),
        'std': np.asarray(stds).tolist(), 'subset': subset,
    }


def transform(raw, scaler):
    centers = np.asarray(scaler['centers'])
    groups = assign_groups(raw, centers, scaler['subset'])
    selected = raw[:, np.asarray(SENSORS) + 4]
    values = (selected - np.asarray(scaler['mean'])[groups]) / np.asarray(scaler['std'])[groups]
    return values.astype(np.float32)


def windows(raw, scaler, train):
    """Use a separate causal window for every selected endpoint within each engine."""
    ids = np.unique(raw[:, 0]).astype(int)
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError('Expected consecutive engine IDs starting at 1')
    batches = []
    for uid in ids:
        rows = raw[raw[:, 0] == uid]
        n = len(rows)
        if not np.array_equal(rows[:, 1], np.arange(1, n + 1)):
            raise ValueError(f'Nonconsecutive cycles for engine {uid}')
        values = transform(rows, scaler)
        ends = np.arange(RECENT, n + 1) if train else np.array([n])
        indices = ends[:, None] - np.arange(WINDOW, 0, -1)
        # Left-pad recent data by the first reading, and mask missing history.
        recent = values[np.maximum(indices[:, HISTORY:], 0)]
        valid = indices[:, :HISTORY] >= 0
        past = values[np.maximum(indices[:, :HISTORY], 0)]
        past[~valid] = 0
        valid = valid.astype(np.float32)
        age = np.column_stack([np.log1p(ends) / 6, valid.sum(1) / HISTORY])
        batch = (recent, past, valid, age.astype(np.float32))
        if train:
            batch += ((np.minimum(n - ends, CAP) / CAP).astype(np.float32),)
        batches.append(batch)
    return tuple(np.concatenate(parts) for parts in zip(*batches))


def train_one(data, subset, path, settings, device):
    raw = np.loadtxt(data / f'train_{subset}.txt')
    scaler = fit_scaler(raw, subset)
    net, ema, rng = initialize(SEED, device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.MultiStepLR(opt, [2000, 4000, 6000], gamma=.5)
    *inputs, labels = [torch.as_tensor(a, device=device) for a in windows(raw, scaler, True)]
    step, stop = 0, settings['steps']
    n = len(labels)
    print(f'{subset}: {n} training windows, seed {SEED}', flush=True)
    while step < stop:
        # Equalize minibatch sizes within an epoch as in the original runs.
        for batch in np.array_split(rng.permutation(n), math.ceil(n / BATCH)):
            idx = torch.as_tensor(batch, device=device)
            members = net(*(x[idx] for x in inputs), return_members=True)
            loss = objective(members, labels[idx], step, CAP)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            schedule.step()
            step += 1
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters()):
                    a.mul_(.98).add_(b, alpha=.02)
            if step % 200 == 0 or step == stop:
                print(f'{subset}  {step}/{stop}  loss={loss.item():.6f}', flush=True)
            if step == stop:
                break
    save_model(path, ema, scaler, **settings)


@torch.inference_mode()
def test_one(data, subset, path, settings, device):
    net, scaler = load_model(path, device, **settings)
    inputs = windows(np.loadtxt(data / f'test_{subset}.txt'), scaler, False)
    n = len(inputs[0])
    if n != TEST_SIZE[subset]:
        raise ValueError(f'Unexpected number of test engines for {subset}: {n}')
    pred = []
    for start in range(0, n, BATCH):
        x = [torch.as_tensor(a[start:start + BATCH], device=device) for a in inputs]
        pred.append(net(*x).cpu().numpy() * CAP)
    y = np.loadtxt(data / f'RUL_{subset}.txt', ndmin=1)
    if y.shape != (n,) or np.any(y < 0):
        raise ValueError(f'Invalid test labels for {subset}')
    return dict(unit=subset, **metrics(np.concatenate(pred), np.minimum(y, CAP)))


def run(data, out, stage, device):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for subset, steps in STEPS.items():
        path = out / f'{subset}.pt'
        settings = dict(subset=subset, seed=SEED, cap=CAP, steps=steps)
        if stage != 'test':
            train_one(data, subset, path, settings, device)
        if stage != 'train':
            rows.append(test_one(data, subset, path, settings, device))
    if rows:
        write_metrics(out / 'metrics.csv', rows)
