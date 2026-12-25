"""N-CMAPSS DS02-006. Train three seeds and test each on five paired draws."""
import math

import h5py
import numpy as np
import torch

from model import RECENT, HISTORY, WINDOW
from training import initialize, objective, metrics, save_model, load_model, write_metrics

CAP, STEPS, BATCH, HORIZON = 125, 200, 64, 1000
STRIDE, LR = 100, .002
TRAIN_IDS = (2, 5, 10, 16, 18, 20)
TEST_COUNTS = {11: 13169, 14: 3115, 15: 8639}
SEEDS = (42, 43, 44)
DRAW_SEEDS = (0, 1, 2, 3, 4)


def flight_boundaries(aux):
    return np.r_[0, np.flatnonzero(np.any(aux[1:] != aux[:-1], axis=1)) + 1, len(aux)]


def load_training(path):
    with h5py.File(path, 'r') as source:
        aux = source['A_dev'][:, :2].astype(np.int64)
        if np.unique(aux[:, 0]).tolist() != list(TRAIN_IDS):
            raise ValueError('Unexpected official DS02 training engine IDs')
        bounds = flight_boundaries(aux)
        arrays = {uid: [] for uid in TRAIN_IDS}
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            uid, cycle = map(int, aux[lo])
            offsets = np.union1d(np.arange(0, hi - lo, 10), [hi - lo - 1])
            labels = source['Y_dev'][lo:hi, 0][offsets]
            if not np.all(labels == labels[0]):
                raise ValueError(f'RUL varies within engine {uid}, flight {cycle}')
            arrays[uid].append(dict(x=source['X_s_dev'][lo:hi][offsets].astype(np.float32),
                                    w=source['W_dev'][lo:hi][offsets].astype(np.float32),
                                    offset=offsets, last=offsets == hi - lo - 1,
                                    cycle=np.full(len(offsets), cycle, np.int64), y=labels))
    return {uid: {key: np.concatenate([flight[key] for flight in flights]) for key in flights[0]}
            for uid, flights in arrays.items()}


def condition_features(w, mean, std):
    z = (np.asarray(w, np.float64) - np.asarray(mean)) / np.asarray(std)
    pairs = [z[:, i] * z[:, j] for i in range(4) for j in range(i + 1, 4)]
    return np.column_stack([np.ones(len(z)), z, z * z, *pairs])


def fit_scaler(series, ids):
    """Quadratic ridge regression with an unpenalized intercept on training units only."""
    x = np.concatenate([series[uid]['x'] for uid in ids]).astype(np.float64)
    w = np.concatenate([series[uid]['w'] for uid in ids]).astype(np.float64)
    mean, std = w.mean(0), w.std(0).clip(1e-6)
    features = condition_features(w, mean, std)
    penalty = np.eye(features.shape[1]) * (.001 * len(x))
    penalty[0, 0] = 0
    beta = np.linalg.solve(features.T @ features + penalty, features.T @ x)
    x -= features @ beta
    return dict(train_ids=list(ids), w_mean=mean.tolist(), w_std=std.tolist(), coefficients=beta.tolist(),
                mean=x.mean(0).tolist(), std=x.std(0).clip(1e-6).tolist())


def transform(x, w, scaler):
    features = condition_features(w, scaler['w_mean'], scaler['w_std'])
    residual = x.astype(np.float64) - features @ np.asarray(scaler['coefficients'])
    return ((residual - np.asarray(scaler['mean'])) / np.asarray(scaler['std'])).astype(np.float32)


def training_windows(series, ids, scaler, stride, device):
    """Use the 10 s grid as input and train at every 100 s plus each flight endpoint."""
    values, ends, starts, cycles, targets = [], [], [], [], []
    cursor = 0
    for uid in ids:
        item = series[uid]
        indices = np.flatnonzero((item['offset'] % stride == 0) | item['last'])
        values.append(transform(item['x'], item['w'], scaler))
        ends.append(indices + cursor)
        starts.append(np.full(len(indices), cursor, np.int64))
        cycles.append(item['cycle'][indices])
        targets.append(item['y'][indices])
        cursor += len(item['x'])
    return GridWindows(*(np.concatenate(parts) for parts in (values, ends, starts, cycles, targets)), device)


class SampledWindows:
    """Use the exact test anchor plus only earlier observations from the 10-second grid."""

    def __init__(self, values, aux, labels, anchors, grid, device):
        requested = np.union1d(anchors, grid)
        preceding = np.searchsorted(grid, anchors, side='left')
        starts = np.r_[0, np.flatnonzero(aux[1:, 0] != aux[:-1, 0]) + 1]
        source_start = starts[np.searchsorted(starts, anchors, side='right') - 1]
        grid_start = np.searchsorted(grid, source_start)
        history_count = np.clip(preceding - grid_start + 1 - RECENT, 0, HISTORY)
        age = np.column_stack((np.log1p(aux[anchors, 1]) / 6, history_count / HISTORY)).astype(np.float32)
        self.values = torch.as_tensor(values, device=device)
        self.grid = torch.as_tensor(np.searchsorted(requested, grid), device=device)
        self.anchor_values = torch.as_tensor(np.searchsorted(requested, anchors), device=device)
        self.before = torch.as_tensor(preceding, device=device)
        self.start = torch.as_tensor(grid_start, device=device)
        self.age = torch.as_tensor(age, device=device)
        self.lags = torch.arange(WINDOW - 1, 0, -1, device=device)
        self.meta = np.column_stack((aux[anchors, :2], anchors))
        self.target = labels[anchors].astype(np.float64)

    def __len__(self):
        return len(self.meta)

    def batch(self, indices):
        ix = torch.as_tensor(indices, device=self.values.device)
        grid_ix = self.before[ix, None] - self.lags
        start = self.start[ix, None]
        previous = self.values[self.grid[torch.maximum(grid_ix, start)]]
        valid = grid_ix[:, :HISTORY] >= start
        recent = torch.cat((previous[:, HISTORY:], self.values[self.anchor_values[ix, None]]), dim=1)
        return recent, previous[:, :HISTORY] * valid[..., None], valid.to(recent.dtype), self.age[ix]


def draw_indices(units):
    """Uniform sampling without replacement in each engine's raw observation stream."""
    populations = {uid: np.flatnonzero(units == uid) for uid in TEST_COUNTS}
    draws = {}
    for seed in DRAW_SEEDS:
        rng = np.random.default_rng(seed)
        samples = [rng.choice(populations[uid], count, replace=False)
                   for uid, count in TEST_COUNTS.items()]
        draws[seed] = np.sort(np.concatenate(samples))
    return draws


def testing_windows(path, scaler, device):
    """Pool unique anchors to share inference across draws. Score each draw separately."""
    with h5py.File(path, 'r') as source:
        aux = source['A_test'][:, :2].astype(np.int64)
        labels = source['Y_test'][:, 0]
        if np.unique(aux[:, 0]).tolist() != list(TEST_COUNTS):
            raise ValueError('Unexpected official DS02 testing engine IDs')
        draws = draw_indices(aux[:, 0])
        anchors = np.unique(np.concatenate(list(draws.values())))
        for draw in draws.values():
            counts = {int(uid): int(n) for uid, n in zip(*np.unique(aux[draw, 0], return_counts=True))}
            if counts != TEST_COUNTS or len(np.unique(draw)) != len(draw):
                raise ValueError('Invalid DS02 test draw')
        bounds = flight_boundaries(aux)
        grid = np.concatenate([np.union1d(np.arange(lo, hi, 10), [hi - 1]) for lo, hi in zip(bounds[:-1], bounds[1:])])
        # Match the original full-model inference batch ordering. These extra
        # check points never enter a metric unless they are in the five draws.
        check = np.union1d(np.linspace(0, len(grid) - 1, 1024, dtype=np.int64),
                           np.searchsorted(grid, np.r_[bounds[:-1], bounds[1:] - 1]))
        anchors = np.union1d(anchors, grid[check])
        wanted = np.union1d(anchors, grid)
        x = source['X_s_test'][:].astype(np.float32)[wanted]
        w = source['W_test'][:].astype(np.float32)[wanted]
    if len(grid) != 125646 or len(bounds) - 1 != 202:
        raise ValueError('Unexpected DS02 flight boundaries')
    for uid in TEST_COUNTS:
        unit = aux[:, 0] == uid
        if not np.array_equal(labels[unit], aux[unit, 1].max() - aux[unit, 1]):
            raise ValueError(f'DS02 testing RUL does not match flight records for engine {uid}')
    pack = SampledWindows(transform(x, w, scaler), aux, labels, anchors, grid, device)
    return pack, {seed: np.searchsorted(anchors, draw) for seed, draw in draws.items()}


class GridWindows:
    """Gather observed prefixes without materializing all 100-point windows."""

    def __init__(self, values, end, start, cycle, target, device):
        self.values = torch.as_tensor(values, device=device)
        self.end = torch.as_tensor(end, device=device)
        self.start = torch.as_tensor(start, device=device)
        self.target = np.asarray(target, dtype=np.float64)
        history_count = np.clip(end - start + 1 - RECENT, 0, HISTORY)
        age = np.column_stack((np.log1p(cycle) / 6, history_count / HISTORY)).astype(np.float32)
        self.age = torch.as_tensor(age, device=device)
        self.y = torch.as_tensor(np.minimum(self.target, CAP).astype(np.float32) / CAP, device=device)
        self.recent_lags = torch.arange(RECENT - 1, -1, -1, device=device)
        self.history_lags = torch.arange(WINDOW - 1, RECENT - 1, -1, device=device)

    def __len__(self):
        return len(self.end)

    def batch(self, indices):
        index = torch.as_tensor(indices, device=self.values.device)
        end, start = self.end[index, None], self.start[index, None]
        recent = self.values[torch.maximum(end - self.recent_lags, start)]
        history_index = end - self.history_lags
        valid = history_index >= start
        past = self.values[torch.maximum(history_index, start)] * valid[..., None]
        return recent, past, valid.to(recent.dtype), self.age[index]


def settings(seed):
    return dict(subset='DS02-006', seed=seed, steps=STEPS, horizon=HORIZON, cap=CAP, lr=LR)


def train_one(pack, seed, device, path, scaler):
    net, ema, rng = initialize(seed, device)
    params, avg = list(net.parameters()), list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=.001, fused=device.type == 'cuda')
    # The selected checkpoint is at step 200 of a 1000-step cosine schedule.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, HORIZON, eta_min=LR * .1)
    count = math.ceil(HORIZON * BATCH / len(pack))
    order = np.concatenate([rng.permutation(len(pack)) for _ in range(count)])
    order = order[:HORIZON * BATCH].reshape(HORIZON, BATCH)
    for step in range(STEPS):
        idx = torch.as_tensor(order[step], device=device)
        opt.zero_grad(set_to_none=True)
        members = net(*pack.batch(idx), return_members=True)
        loss = objective(members, pack.y[idx], step, CAP)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, .02)
        if (step + 1) % 50 == 0:
            print(f'DS02 seed={seed}  {step + 1}/{STEPS}  loss={loss.item():.6f}', flush=True)
    save_model(path, ema, scaler, **settings(seed))


@torch.inference_mode()
def predict(pack, net):
    chunks = []
    for start in range(0, len(pack), 256):
        x = pack.batch(np.arange(start, min(start + 256, len(pack))))
        chunks.append((net(*x) * CAP).cpu().numpy())
    pred = np.concatenate(chunks)
    if not np.all((pred >= 0) & (pred <= CAP)):
        raise FloatingPointError('Invalid DS02 prediction')
    return pred


def evaluate(h5, out, device):
    # Compute scores within each seed-draw pair first. WT pools all three units.
    groups = [*TEST_COUNTS, 'WT']
    scores = {group: [] for group in groups}
    pack = None
    for seed in SEEDS:
        net, scaler = load_model(out / f'DS02_seed_{seed}.pt', device, **settings(seed))
        if pack is None:
            shared_scaler = scaler
            pack, draws = testing_windows(h5, scaler, device)
        elif shared_scaler != scaler:
            raise ValueError('All DS02 checkpoints must use the same training scaler')
        print(f'DS02 test  seed={seed}', flush=True)
        pred = predict(pack, net)
        for idx in draws.values():
            for group in groups:
                take = idx if group == 'WT' else idx[pack.meta[idx, 0] == group]
                scores[group].append(metrics(pred[take], pack.target[take]))
    rows = []
    for group, samples in scores.items():
        rows.append(dict(unit='WT' if group == 'WT' else f'Unit {group}', n=samples[0]['n'],
                         rmse=np.mean([s['rmse'] for s in samples]),
                         score=np.mean([s['score'] for s in samples])))
    write_metrics(out / 'metrics.csv', rows)


def run(h5, out, stage, device):
    if not h5.is_file():
        raise FileNotFoundError(f'Missing {h5}. Pass the original DS02-006 file via --h5.')
    out.mkdir(exist_ok=True, parents=True)
    if stage != 'test':
        print('DS02: fitting condition correction using six training engines', flush=True)
        series = load_training(h5)
        scaler = fit_scaler(series, TRAIN_IDS)
        pack = training_windows(series, TRAIN_IDS, scaler, STRIDE, device)
        if len(pack) != 53297:
            raise ValueError(f'Unexpected number of DS02 training windows: {len(pack)}')
        print(f'DS02: {len(pack)} training windows', flush=True)
        for seed in SEEDS:
            train_one(pack, seed, device, out / f'DS02_seed_{seed}.pt', scaler)
        del pack, series
    if stage != 'train':
        evaluate(h5, out, device)
