"""Exercise VAE dispatch and job identity with simulated ComfyUI nodes."""
import logging
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from check_assets import load_node


class VaeTests(unittest.TestCase):
    def setUp(self):
        self.node = load_node()
        self.node.folder_paths.get_output_directory.return_value = '/output'
        self.node.mm.get_torch_device.return_value.type = 'cpu'
        self.node.comfy.utils.PROGRESS_BAR_HOOK = None

    def simulate(self, tile=512, debug=False, **options):
        node = self.node
        vae = object()
        calls = []
        frame = MagicMock()
        frame.to().clamp().mul_().round_().numpy.return_value = np.zeros((8, 8, 3))
        output = MagicMock(shape=(5, 8, 8, 3))
        output.detach.return_value = [frame] * 5

        def dispatch(name, **kwargs):
            if name.startswith('VAE'):
                self.assertIs(kwargs.pop('vae'), vae)
                kwargs.pop('pixels' if 'Encode' in name else 'samples')
                calls.append((name, kwargs))
            return output, None

        def run(source, root, settings, size, process, *args, **kwargs):
            perf = kwargs['perf']
            self.assertEqual(perf is not None, debug)
            if perf is not None:
                perf.begin(perf.clock())
            result = process(np.zeros((5, 8, 8, 3)), (8, 8))
            self.assertEqual(result.shape, (5, 8, 8, 3))
            return Path(root) / 'job' / 'final.mp4'

        logger = logging.getLogger(node.__name__)
        self.addCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.DEBUG if debug else logging.INFO)
        with patch.object(node, 'call', dispatch), patch.object(node, 'run', side_effect=run) as runner:
            node.SeedVideoParts().save(MagicMock(), None, vae, 1.2, 33, tile, False, 'test',
                                       save_disk_space=True, **options)
        return runner.call_args.args[2], calls

    def test_defaults(self):
        inputs = self.node.SeedVideoParts.INPUT_TYPES()
        self.assertTrue(inputs['optional']['tiled_vae'][1]['default'])
        self.assertNotIn('vae_temporal_size', inputs['optional'])
        self.assertNotIn('benchmark_mode', inputs['optional'])
        sizes = inputs['required']['frames_per_part'][1]
        self.assertEqual([sizes[k] for k in ('min', 'max', 'step', 'default')], [5, 129, 4, 9])
        self.assertEqual(inputs['required']['tile_size'][1]['max'], 1024)
        settings, calls = self.simulate()
        self.node.mm.get_torch_device.assert_not_called()
        self.assertEqual((settings, calls), self.simulate(debug=True))
        self.assertEqual(settings, dict(scale=1.2, tile=512, name='test'))
        params = dict(tile_size=512, overlap=128, temporal_size=16, temporal_overlap=4)
        self.assertEqual(calls, [('VAEEncodeTiled', params), ('VAEDecodeTiled', params)])

    def test_standard(self):
        settings, calls = self.simulate(tiled_vae=False)
        self.assertEqual(settings, dict(scale=1.2, name='test', tiled_vae=False))
        self.assertEqual(calls, [('VAEEncode', {}), ('VAEDecode', {})])
        self.assertEqual((settings, calls), self.simulate(1024, tiled_vae=False))

    def test_large_tiles(self):
        settings, calls = self.simulate(1024)
        self.assertEqual(settings['tile'], 1024)
        self.assertEqual(len(calls), 2)
        for name, params in calls:
            self.assertEqual(params, dict(tile_size=1024, overlap=256, temporal_size=16, temporal_overlap=4))


if __name__ == '__main__':
    unittest.main()
