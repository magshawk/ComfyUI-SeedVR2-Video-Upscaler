"""Check UI output routing without a ComfyUI installation or GPU."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def load_node():
    source = Path(__file__).resolve().parents[1] / '__init__.py'
    spec = importlib.util.spec_from_file_location('upscaler_test', source)
    module = importlib.util.module_from_spec(spec)
    stubs = {key: MagicMock() for key in (
        'torch', 'folder_paths', 'comfy', 'comfy.utils', 'comfy.model_management',
        'nodes', 'comfy_api', 'comfy_api.latest')}
    stubs[spec.name] = module
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = load_node()

    def test_input(self):
        node = self.node
        workflow = Path(__file__).resolve().parents[1] / 'SeedVR2_Video_Upscaler.json'
        graph = json.loads(workflow.read_text(encoding='utf-8'))
        by_id = {entry['id']: entry for entry in graph['nodes']}
        widgets = by_id[126]['widgets_values_named']
        self.assertEqual(widgets['temporal_overlap'], '5')
        self.assertTrue(widgets['temporal_blend'])
        self.assertTrue(widgets['tiled_vae'])
        self.assertEqual(by_id[126]['widgets_values'][-3:], ['5', True, True])
        loader = node.NODE_CLASS_MAPPINGS[by_id[73]['type']]()
        self.assertIn([1, 73, 0, 126, 0, 'VIDEO'], graph['links'])
        self.assertIn([4, 126, 0, 127, 0, 'VIDEO'], graph['links'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'input'
            root.mkdir()
            src = root / 'Ga\u030ar i snøstorm 3.mp4'
            src.touch()
            (Path(tmp) / 'outside.mp4').touch()
            node.folder_paths.get_input_directory.return_value = str(root)
            node.folder_paths.filter_files_content_types.side_effect = lambda files, types: files
            choices, options = loader.INPUT_TYPES()['required']['file']
            self.assertEqual(choices, [src.name])
            self.assertTrue(options['video_upload'])
            self.assertEqual(loader.IS_CHANGED(src.name), src.stat().st_mtime_ns)
            node.InputImpl.VideoFromFile.side_effect = Path
            node.ui.PreviewVideo.reset_mock()
            self.assertEqual(loader.load(src.name), (src.resolve(),))
            node.ui.PreviewVideo.assert_not_called()
            with self.assertRaises(ValueError):
                loader.load('../outside.mp4')

    def test_output(self):
        node = self.node
        node.InputImpl.VideoFromFile.side_effect = Path
        node.ui.PreviewVideo.return_value.as_dict.side_effect = lambda: {'images': ['preview']}
        video = SimpleNamespace(get_stream_source=lambda: 'input.mp4')
        with TemporaryDirectory() as root:
            node.folder_paths.get_output_directory.return_value = root
            for name in ('final.mp4', 'final.mkv', 'part_000001.mkv'):
                master = Path(root) / 'SeedVR2' / 'job' / name
                master.parent.mkdir(parents=True, exist_ok=True)
                master.write_bytes(b'master')
                for kind, link, delegated in (
                    ('SaveVideo', ['126', 0], True),
                    ('SaveVideo', [126, 0], True),
                    ('SaveVideo', ['125', 0], False),
                    ('SaveVideo', ['126', 1], False),
                    ('OtherNode', ['126', 0], False),
                    (None, None, False),
                ):
                    prompt = {'127': {'class_type': kind, 'inputs': {'video': link}}} if kind else None
                    with self.subTest(name=name, kind=kind, link=link), \
                            patch.object(node, 'run', return_value=master), \
                            patch.object(node, 'preview_file', return_value=master.with_suffix('.mp4')) as preview:
                        result = node.SeedVideoParts().save(
                            video, None, None, 2, 9, 256, name.startswith('part'), 'v1',
                            prompt=prompt, unique_id='126', save_disk_space=name.endswith('.mp4'))
                        self.assertEqual(result['result'], (master,))
                        self.assertEqual(master.read_bytes(), b'master')
                        self.assertEqual('images' in result['ui'], not delegated)
                        self.assertEqual(preview.call_count, int(not delegated))


if __name__ == '__main__':
    unittest.main()
