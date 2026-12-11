"""Atomic artifacts, reproducible resume and explicitly scoped CUDA metrics."""
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


class RuntimeMeter:
    def __init__(self, model, device):
        self.device = device
        self.parameters = sum(p.numel() for p in model.parameters())
        self.trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.elapsed = 0.
        self.samples = 0
        self.device_used_peak = 0
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

    def start(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.started = time.perf_counter()

    def stop(self, samples):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.elapsed += time.perf_counter() - self.started
        self.samples += samples
        self.sample_memory()

    def sample_memory(self):
        if self.device.type == 'cuda':
            free, total = torch.cuda.mem_get_info(self.device)
            self.device_used_peak = max(self.device_used_peak, total - free)

    def report(self):
        result = dict(parameters=self.parameters, trainable_parameters=self.trainable,
                      device=str(self.device), timed_samples=self.samples,
                      inference_ms_per_sample=1000 * self.elapsed / self.samples if self.samples else None,
                      timing_scope='synchronized forward only; excludes data loading, transfers, metrics and plots',
                      gpu_peak_allocated_mib=None, gpu_peak_reserved_mib=None,
                      gpu_peak_allocated_pct=None, gpu_device_used_peak_pct=None)
        if self.device.type == 'cuda':
            total = torch.cuda.get_device_properties(self.device).total_memory
            allocated = torch.cuda.max_memory_allocated(self.device)
            result.update(gpu_peak_allocated_mib=allocated / 2**20,
                          gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20,
                          gpu_peak_allocated_pct=100 * allocated / total,
                          gpu_device_used_peak_pct=100 * self.device_used_peak / total,
                          gpu_memory_total_mib=total / 2**20,
                          gpu_memory_scope='allocated/reserved: this process; device used: sampled, includes other jobs')
        return result
