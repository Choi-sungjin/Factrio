"""Run with python3 -m unittest discover -s robot/pa18/tests."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jog_keyboard import TerminalKeys


class KeyboardTest(unittest.TestCase):
    def decode(self, stream):
        parser = TerminalKeys()
        reader, writer = os.pipe()
        with os.fdopen(writer, 'wb') as input_stream:
            input_stream.write(stream)
        with os.fdopen(reader, 'rb') as output:
            events = [parser.read(output.fileno()) for _ in stream]
            self.assertEqual(parser.read(output.fileno()), b'q')  # disconnect
        return parser, list(filter(None, events))

    def test_keypad_arrows_and_plain_controls(self):
        _, events = self.decode(b'1\x1bOr\x1bOs\x1bOt\x1bOu\x1bOk\x1bOm\x1b[A\x1bOB\x1b[C\x1bOD q')
        self.assertEqual(events, [b'1', b'2', b'3', b'4', b'5', b'+', b'-',
                                  b'up', b'down', b'right', b'left', b' ', b'q'])

    def test_keyboard_protocol(self):
        parser, events = self.decode(b'\x1b[?2u\x1b[1;1:1A\x1b[1;1:2A\x1b[1;1:3A\x1b[O')
        self.assertTrue(parser.releases)
        self.assertEqual(events, [b'up', b'up', b'release-up', b'focus-lost'])

    def test_unknown_modified_or_overlong_sequence(self):
        parser, events = self.decode(b'\x1b[?0u\x1b[1;5A\x1b[' + b'9'*100 + b'A5')
        self.assertFalse(parser.releases)
        self.assertEqual(events, [b'5'])
