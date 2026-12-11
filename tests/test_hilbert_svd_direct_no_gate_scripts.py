"""Validate all no-gate presets with echo instead of training."""
import unittest
import test_hilbert_svd_direct_scripts as helpers


@unittest.skipUnless(helpers.BASH, 'Set BASH_EXE on Windows')
class NoGateScriptTests(unittest.TestCase):
    setUpClass = classmethod(helpers.ScriptTests.setUpClass.__func__)
    commands = helpers.ScriptTests.commands

    def test_presets_keep_common_training_settings_and_explicit_overrides(self):
        for path, _, _, _, _ in helpers.CASES:
            with self.subTest(path=path):
                reference = self.commands(path)
                actual = self.commands(path.replace('HilbertSVDDirect', 'HilbertSVDDirectNoGate'))
                expected_count = 2 if path.startswith('Solar') else 4
                self.assertEqual(len(actual), expected_count)
                reference = {c['--pred_len']: c for c in reference}
                for command in actual:
                    self.assertEqual(command['--model'], 'HilbertSVDDirectNoGate')
                    self.assertEqual(command['--phase_energy'], '0.9')
                    self.assertNotIn('--new_output', command)
                    if command['--pred_len'] not in reference:
                        continue  # Direct Weather preset omits its completed H=96.
                    expected = dict(reference[command['--pred_len']])
                    expected.pop('--new_output', None)
                    expected.update({'--model': 'HilbertSVDDirectNoGate',
                                     '--checkpoints': './checkpoints/hilbert_svd_direct_no_gate/',
                                     '--des': 'direct_phase_no_horizon',
                                     '--phase_energy': '0.9'})
                    self.assertEqual(command, expected)
                    self.assertFalse(any(key.startswith('--search') for key in command))


if __name__ == '__main__':
    unittest.main()
