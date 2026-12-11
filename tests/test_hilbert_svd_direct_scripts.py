"""Check every shell configuration without launching a training job.

On Windows set BASH_EXE to the Git Bash executable before running this test.
"""

import argparse
import ast
import csv
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = os.environ.get('BASH_EXE') or (shutil.which('bash') if os.name != 'nt' else None)
CASES = [
    ('ETT_script/HilbertSVDDirect_ETTh1.sh', 'ETTh1', 'ETT-small/ETTh1.csv', 7, 'h'),
    ('ETT_script/HilbertSVDDirect_ETTh2.sh', 'ETTh2', 'ETT-small/ETTh2.csv', 7, 'h'),
    ('ETT_script/HilbertSVDDirect_ETTm1.sh', 'ETTm1', 'ETT-small/ETTm1.csv', 7, '15min'),
    ('ETT_script/HilbertSVDDirect_ETTm2.sh', 'ETTm2', 'ETT-small/ETTm2.csv', 7, '15min'),
    ('ECL_script/HilbertSVDDirect.sh', 'custom', 'electricity/electricity.csv', 321, 'h'),
    ('Exchange_script/HilbertSVDDirect.sh', 'custom', 'exchange_rate/exchange_rate.csv', 8, 'd'),
    ('Traffic_script/HilbertSVDDirect.sh', 'custom', 'traffic/traffic.csv', 862, 'h'),
    ('Weather_script/HilbertSVDDirect.sh', 'custom', 'weather/weather.csv', 21, '10min'),
    ('ILI_script/HilbertSVDDirect.sh', 'custom', 'illness/national_illness.csv', 7, 'w'),
    ('NN5_script/HilbertSVDDirect.sh', 'custom', 'NN5/nn5.csv', 111, 'd'),
    ('US_Birth_script/HilbertSVDDirect.sh', 'custom', 'US_Birth/us_births.csv', 1, 'd'),
    ('ZafNoo_script/HilbertSVDDirect.sh', 'custom', 'ZafNoo/ZafNoo.csv', 11, '30min'),
    ('Wind_script/HilbertSVDDirect.sh', 'custom', 'Wind/Wind.csv', 7, '15min'),
    ('Solar_script/HilbertSVDDirect.sh', 'custom', 'Solar/Solar.csv', 137, '10min'),
]


@unittest.skipUnless(BASH, 'Bash unavailable; on Windows set BASH_EXE to Git Bash')
class ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use run.py's actual argument declarations, without reaching its
        # experiment initialization or touching any training/validation data.
        tree = ast.parse((ROOT / 'run.py').read_text(encoding='utf-8-sig'))
        main = next(node for node in tree.body if isinstance(node, ast.If))
        declarations = [node for node in main.body if (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'parser' for t in node.targets)
        ) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == 'parser' and node.value.func.attr == 'add_argument'
        )]
        from utils.hilbert_runtime import parse_bool
        namespace = {'argparse': argparse, 'parse_bool': parse_bool}
        exec(compile(ast.Module(body=declarations, type_ignores=[]), str(ROOT / 'run.py'), 'exec'), namespace)
        cls.parser = namespace['parser']

    def commands(self, relative_path, overrides=None, extra_args=()):
        script = ROOT / 'scripts' / 'long_term_forecast' / relative_path
        self.assertNotIn(b'\r\n', script.read_bytes())
        subprocess.run([BASH, '-n', str(script)], check=True, capture_output=True)
        env = os.environ.copy()
        # Give every test a clean default configuration.
        for name in ('PRED_LENS', 'SEQ_LEN', 'LABEL_LEN', 'IS_TRAINING', 'ROOT_PATH',
                     'DATA_PATH', 'D_MODEL', 'DES', 'PHASE_ENERGY', 'PHASE_INIT_SAMPLES',
                     'AUTO_SEARCH', 'MODEL', 'USE_GPU', 'GPU', 'LOG_DIR'):
            env.pop(name, None)
        env.update(PYTHON='echo')  # Print arguments; never launch Python/training.
        env.update(overrides or {})
        result = subprocess.run([BASH, str(script), *extra_args], check=True,
                                env=env, cwd=tempfile.gettempdir(),
                                capture_output=True, text=True)
        commands = []
        for command in result.stdout.splitlines():
            command = shlex.split(command)
            self.assertEqual(command[:2], ['-u', 'run.py'])
            tokens = command[2:]
            parsed = self.parser.parse_args(tokens)
            commands.append({token: str(getattr(parsed, token[2:]))
                             for token in tokens if token.startswith('--')})
        return commands

    def test_all_datasets_and_horizons(self):
        for script, loader, data_file, channels, freq in CASES:
            with self.subTest(script=script):
                commands = self.commands(script)
                horizons = [24, 36, 48, 60] if script.startswith('ILI') else [96, 192, 336, 720]
                if script.startswith('NN5'):
                    horizons = [24, 36, 48, 60]
                if script.startswith('Weather'):
                    horizons = [192, 336, 720]  # Existing partial rerun preset.
                self.assertEqual([int(c['--pred_len']) for c in commands], horizons)
                for command in commands:
                    self.assertEqual(command['--task_name'], 'long_term_forecast')
                    self.assertEqual(command['--model'], 'HilbertSVDDirect')
                    self.assertEqual(command['--checkpoints'], './checkpoints/hilbert_svd_direct/')
                    self.assertEqual(command['--des'], 'direct_phase_prediction')
                    self.assertNotIn('--phase_shared_weight', command)
                    self.assertEqual(command['--phase_energy'], '0.7')
                    self.assertEqual(command['--new_output'], 'True')
                    self.assertEqual(command['--use_gpu'], 'True')
                    self.assertEqual(command['--log_dir'], './logs')
                    self.assertEqual(command['--phase_init_batch_size'], command['--batch_size'])
                    self.assertNotIn('--phase_init_samples', command)
                    self.assertEqual(command['--data'], loader)
                    self.assertEqual(command['--freq'], freq)
                    self.assertEqual(command['--is_training'], '1')
                    self.assertEqual(int(command['--enc_in']), channels)
                    path = Path(command['--root_path']) / command['--data_path']
                    self.assertEqual(path.as_posix(), 'dataset/' + data_file)
                local_csv = ROOT / 'dataset' / data_file
                if local_csv.exists():
                    with local_csv.open(encoding='utf-8', newline='') as handle:
                        self.assertEqual(len(next(csv.reader(handle))) - 1, channels)

    def test_explicit_overrides_and_no_ambient_experiment_mode(self):
        commands = self.commands(CASES[0][0], overrides={'IS_TRAINING': '0', 'PRED_LENS': '24'})
        self.assertEqual(len(commands), 4)
        self.assertTrue(all(command['--is_training'] == '1' for command in commands))
        commands = self.commands(CASES[0][0], extra_args=('--is_training', '0', '--train_epochs', '1'))
        for command in commands:
            self.assertEqual(command['--is_training'], '0')
            self.assertEqual(command['--train_epochs'], '1')


if __name__ == '__main__':
    unittest.main()
