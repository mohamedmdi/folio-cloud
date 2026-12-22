"""Small, offline CPU inference runtime for the two Folio encoders."""
from functools import lru_cache
from threading import Lock
import numpy as np
import onnxruntime as ort
from scipy.special import softmax
from tokenizers import Tokenizer
from src.preprocess import ROOT

MODELS = ROOT / 'models'
# Limit concurrent inference and keep private documents out of shared caches.
inference_lock = Lock()


@lru_cache(maxsize=1)
def resources():
    tokenizer = Tokenizer.from_file(str(MODELS/'tokenizer.json'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    shards = [np.load(MODELS/f'words{i}.npy', mmap_mode='r') for i in range(4)]
    return tokenizer, shards


class Encoder:
    def __init__(self, name):
        self.tokenizer, self.shards = resources()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(MODELS/(name+'.onnx')), opts, providers=['CPUExecutionProvider'])

    def run(self, ids, mask):
        inputs = np.empty((*ids.shape, 384), dtype=np.float32)
        offset = 0
        for shard in self.shards:
            used = (ids >= offset) & (ids < offset + len(shard))
            inputs[used] = shard[ids[used] - offset]
            offset += len(shard)
        with inference_lock:
            return self.session.run(None, {'inputs': inputs, 'mask': mask})[0]


class TunedHead:
    def __init__(self, labels):
        self.classes_ = labels
        with np.load(MODELS/'tuned.npz') as params:
            self.params = dict(params)

    def predict_proba(self, x):
        p = self.params
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
        x = x * p['0.weight'] + p['0.bias']
        return softmax(x @ p['2.weight'].T + p['2.bias'], axis=1).astype(np.float64)
