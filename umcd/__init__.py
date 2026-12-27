"""OpenUMCD: unsupervised multimodal change detection.

    import umcd
    pair = umcd.load('shuguang')                      # or umcd.read('before.tif', 'after.tif', types=('sar', 'opt'))
    result = umcd.detect(pair, 'im4cd')
    print(umcd.evaluate(result['change_map'], pair))"""
from .data import Pair, datasets, load, read
from .methods import METHODS, detect, settings
from .metrics import auc, evaluate
from .plot import overview

__version__ = '1.0.0'
__all__ = ['METHODS', 'Pair', 'auc', 'datasets', 'detect', 'evaluate', 'load', 'overview', 'read', 'settings']
