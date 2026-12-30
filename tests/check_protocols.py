"""Verify input restrictions without opening network connections."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parts


class LocalInputs(unittest.TestCase):
    def test_protocols(self):
        self.assertEqual(parts.FILE_INPUT, ('-protocol_whitelist', 'file', '-i'))
        self.assertEqual(parts.PIPE_INPUT, ('-protocol_whitelist', 'pipe', '-i', 'pipe:0'))

    def test_reject_non_files_before_probe(self):
        with patch.object(parts, 'probe') as probe:
            for path in (Path(__file__).parent, '//server/share/clip.mp4', r'\\server\share\clip.mp4'):
                with self.assertRaises(ValueError):
                    parts.run(path, '.', {}, 9, None)
            probe.assert_not_called()

    def test_merge_limits_both_inputs(self):
        root = Path('job')
        with patch.object(Path, 'write_text'), patch.object(parts, 'finish_video') as finish, \
                patch.object(parts, 'check'), patch.object(Path, 'replace'):
            from fractions import Fraction
            parts.merge(root, Path('source.mp4'), [root / 'part_000001.mp4'], 5, False, Fraction(24))
        args = finish.call_args.args[0]
        self.assertEqual([args[i-2:i+2] for i, v in enumerate(args) if v == '-i'],
                         [[*parts.FILE_INPUT, str(root / 'parts.txt')],
                          [*parts.FILE_INPUT, 'source.mp4']])


if __name__ == '__main__':
    unittest.main()
