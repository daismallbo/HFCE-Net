"""Run HFCE-Net on C-MAPSS and N-CMAPSS DS02-006.

Run this file directly, or use python run.py --help for dataset paths.
Tested environment: Python 3.9.23, PyTorch 2.7.1+cu118, NumPy 1.26.4 (OpenBLAS), h5py 3.14.0.
The original training and test files are included under data/.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
# Match the training-only ridge fit used for DS02, including the BLAS reduction order.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
if os.name == 'nt':
    # Avoid loading a second OpenMP runtime from the Windows NumPy/MKL build.
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')


def default_data():
    return ROOT / 'data' / 'C-MAPSS'


def default_h5():
    return ROOT / 'data' / 'N-CMAPSS' / 'N-CMAPSS_DS02-006.h5'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='?', default='all', choices=['all', 'cmapss', 'ds02'])
    parser.add_argument('--stage', default='both', choices=['train', 'test', 'both'],
                        help='both always fits fresh models and reloads them for testing')
    parser.add_argument('--data', '--cmapss-dir', type=Path, default=default_data(),
                        help='Directory containing train_FD001.txt, test_FD001.txt, RUL_FD001.txt, etc.')
    parser.add_argument('--h5', type=Path, default=default_h5(), help='Original N-CMAPSS_DS02-006.h5')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()

    import numpy as np
    import torch
    if args.dataset in ('all', 'cmapss'):
        for subset in ('FD001', 'FD002', 'FD003', 'FD004'):
            for prefix in ('train', 'test', 'RUL'):
                if (args.stage == 'train' and prefix != 'train') or (args.stage == 'test' and prefix == 'train'):
                    continue
                path = args.data / f'{prefix}_{subset}.txt'
                if not path.is_file():
                    parser.error(f'Missing {path}. Extract the full archive including the data folder.')
    if args.dataset in ('all', 'ds02') and not args.h5.is_file():
        parser.error(f'Missing {args.h5}. Extract the full archive including the data folder.')
    if args.dataset != 'cmapss' and np.__version__ != '1.26.4':
        print('For the reference DS02 setup, use the pip build of NumPy 1.26.4 with OpenBLAS.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA not available in this PyTorch installation.')
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'Device: {device}   PyTorch: {torch.__version__}   Output: {args.output.resolve()}', flush=True)
    if args.dataset in ('all', 'cmapss'):
        import cmapss
        torch.use_deterministic_algorithms(False)
        cmapss.run(args.data, args.output / 'cmapss', args.stage, device)
    if args.dataset in ('all', 'ds02'):
        import ds02
        torch.use_deterministic_algorithms(True)
        ds02.run(args.h5, args.output / 'ds02', args.stage, device)


if __name__ == '__main__':
    main()
