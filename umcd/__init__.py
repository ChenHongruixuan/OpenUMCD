"""OpenUMCD: unsupervised multimodal change detection.

    import umcd
    pair = umcd.load('shuguang')                      # or umcd.read('before.tif', 'after.tif', types=('sar', 'opt'))
    result = umcd.detect(pair, 'im4cd')
    print(umcd.evaluate(result['change_map'], pair))"""
import os

os.environ.setdefault('OMP_NUM_THREADS', str(min(os.cpu_count() or 1, 8)))        # threads of a run; libraries read it when they are loaded

from .data import Pair, datasets, load, read
from .methods import METHODS, detect, settings
from .metrics import auc, evaluate
from .plot import overview

__version__ = '1.1.0'
__all__ = ['METHODS', 'Pair', 'auc', 'datasets', 'detect', 'evaluate', 'load', 'overview', 'read', 'settings']
