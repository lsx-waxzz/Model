"""Runtime checks without dataset training or access to a physical GPU."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import torch

from scripts.run_hilbert import build_commands
from utils.hilbert_runtime import configure_device, parse_bool


ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def config(self, **kwargs):
        values = dict(use_gpu=True, gpu_type='cuda', gpu=0,
                      use_multi_gpu=False, devices='0,1', use_amp=True)
        values.update(kwargs)
        return SimpleNamespace(**values)

    def test_explicit_cpu_and_cuda_fallback(self):
        self.assertFalse(parse_bool('False'))
        self.assertFalse(parse_bool('0'))
        self.assertTrue(parse_bool('true'))
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.set_device') as select:
            args = self.config(use_gpu=False)
            configure_device(args)
            self.assertEqual(args.device, torch.device('cpu'))
            select.assert_not_called()
        with patch('torch.cuda.is_available', return_value=False):
            args = self.config(use_multi_gpu=True)
            configure_device(args)
            self.assertEqual(args.device, torch.device('cpu'))
            self.assertFalse(args.use_gpu or args.use_multi_gpu or args.use_amp)

    def test_cuda_selection_and_validation(self):
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.device_count', return_value=4), \
             patch('torch.cuda.set_device') as select:
            args = self.config(gpu=2)
            configure_device(args)
            self.assertEqual(args.device, torch.device('cuda:2'))
            select.assert_called_with(2)
            args = self.config(use_multi_gpu=True, devices='3,1')
            configure_device(args)
            self.assertEqual(args.device_ids, [3, 1])
            self.assertEqual(args.device, torch.device('cuda:3'))
            with self.assertRaises(ValueError):
                configure_device(self.config(gpu=4))

    def test_run_py_trains_then_tests_and_logs_each_model(self):
        directory = ROOT / 'results' / ('runtime_check_' + uuid.uuid4().hex)
        # Exercise the real entry point and logging without dataset training.
        code = '''
import runpy, sys, types
module = types.ModuleType('exp.exp_long_term_forecasting')
class Experiment:
    def __init__(self, args):
        pass
    def train(self, setting):
        print('TRAIN_CALLED')
    def test(self, setting, test=0):
        print('TEST_CALLED')
module.Exp_Long_Term_Forecast = Experiment
sys.modules[module.__name__] = module
sys.argv = ['run.py'] + sys.argv[1:]
runpy.run_path('run.py', run_name='__main__')
'''
        for model in ('HilbertSVDDirect', 'HilbertSVDDirectNoGate'):
            command = build_commands('ETTh1', [96], env={}, overrides=[
                '--model', model,
                '--use_gpu', 'false', '--log_dir', str(directory)])[0]
            result = subprocess.run([sys.executable, '-c', code, *command[3:]],
                                    cwd=ROOT, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout + result.stderr, b'')
            logs = list((directory / model / 'ETTh1').glob('*.log'))
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0].name, 'ETTh1_96_96.log')
            output = logs[0].read_text(encoding='utf-8')
            self.assertIn('Using device: cpu', output)
            self.assertLess(output.index('TRAIN_CALLED'), output.index('TEST_CALLED'))
            self.assertNotIn('Search:', output)
            self.assertIn('0.9', output)

    def test_colorama_exit_rebinds_stale_console_and_replaces_previous_log(self):
        directory = ROOT / 'results' / ('runtime_colorama_' + uuid.uuid4().hex)
        log = directory / 'HilbertSVDDirect' / 'ETTh1' / 'ETTh1_96_96.log'
        log.parent.mkdir(parents=True)
        log.write_text('OLD_RUN_SENTINEL', encoding='utf-8')
        code = '''
import sys, colorama
from types import SimpleNamespace
from utils.hilbert_runtime import redirect_experiment_output
class Console:
    invalid = False
    def write(self, value):
        if self.invalid:
            raise OSError(6, 'invalid console handle')
        return len(value)
    def flush(self):
        pass
    def isatty(self):
        return True
    @property
    def closed(self):
        return False
console = Console()
sys.stdout = console
colorama.init(convert=False, strip=False)
redirect_experiment_output(SimpleNamespace(log_dir=sys.argv[1], model='HilbertSVDDirect',
    data_path='ETTh1.csv', seq_len=96, pred_len=96, is_training=1))
console.invalid = True
assert colorama.initialise.orig_stdout is not console
colorama.reinit()
print('TRAIN_DONE')
print('TEST_DONE')
# Also runs automatically at process exit, as in the reported failure.
colorama.initialise.reset_all()
'''
        result = subprocess.run([sys.executable, '-c', code, str(directory)],
                                cwd=ROOT, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout + result.stderr, b'')
        output = log.read_text(encoding='utf-8')
        for token in ('TRAIN_DONE', 'TEST_DONE'):
            self.assertIn(token, output)
        for token in ('Exception ignored', 'Traceback', 'OLD_RUN_SENTINEL'):
            self.assertNotIn(token, output)

    def test_native_output_and_unhandled_exception_go_only_to_log(self):
        directory = ROOT / 'results' / ('runtime_error_check_' + uuid.uuid4().hex)
        code = '''
import os, sys
from types import SimpleNamespace
from utils.hilbert_runtime import redirect_experiment_output
redirect_experiment_output(SimpleNamespace(log_dir=sys.argv[1], model='HilbertSVDDirect',
    data_path='fixture.csv', seq_len=24, pred_len=96, search=False, is_training=1))
print('python_stdout')
print('stdout_raw_type=' + type(sys.stdout.buffer.raw).__name__)
print('stderr_raw_type=' + type(sys.stderr.buffer.raw).__name__)
os.write(1, b'native_stdout\\n')
os.write(2, b'native_stderr\\n')
raise RuntimeError('intentional_runtime_check')
'''
        result = subprocess.run([sys.executable, '-c', code, str(directory)],
                                cwd=ROOT, capture_output=True, timeout=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout + result.stderr, b'')
        logs = list(directory.rglob('*.log'))
        self.assertEqual(len(logs), 1)
        output = logs[0].read_text(encoding='utf-8')
        for token in ('python_stdout', 'native_stdout', 'native_stderr',
                      'stdout_raw_type=FileIO', 'stderr_raw_type=FileIO',
                      'RuntimeError: intentional_runtime_check'):
            self.assertIn(token, output)


if __name__ == '__main__':
    unittest.main()
