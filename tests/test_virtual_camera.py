"""Tests for VirtualCameraOutput with a stand-in camera."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.virtual_camera import VirtualCameraOutput  # noqa: E402


class _FakeCam:
    device = "OBS Virtual Camera"

    def __init__(self, width, height, fps, log):
        self.size = (width, height)
        self.fps = fps
        self.frames = []
        self.closed = False
        log.append(self)

    def send(self, frame):
        assert frame.shape[:2] == (self.size[1], self.size[0])
        self.frames.append(frame.copy())

    def close(self):
        self.closed = True


def _frame(w=64, h=48, value=0):
    return np.full((h, w, 3), value, np.uint8)


class VirtualCameraOutputTest(unittest.TestCase):
    def setUp(self):
        self.cams, self.errors, self.starts = [], [], []
        self.out = VirtualCameraOutput(
            fps=25,
            on_error=self.errors.append,
            on_start=self.starts.append,
            camera_factory=lambda **kw: _FakeCam(log=self.cams, **kw),
        )

    def test_opens_on_first_frame_and_sends(self):
        self.out.send(_frame(value=7))
        self.out.send(_frame(value=8))
        self.assertEqual(len(self.cams), 1)
        cam = self.cams[0]
        self.assertEqual((cam.size, cam.fps), ((64, 48), 25))
        self.assertEqual([f[0, 0, 0] for f in cam.frames], [7, 8])
        self.assertEqual(len(self.starts), 1)
        self.assertIn("OBS Virtual Camera", self.starts[0])

    def test_reopens_when_frame_size_changes(self):
        self.out.send(_frame(64, 48))
        self.out.send(_frame(32, 24))
        self.assertEqual(len(self.cams), 2)
        self.assertTrue(self.cams[0].closed)
        self.assertEqual(self.cams[1].size, (32, 24))

    def test_open_failure_reported_once_then_noop(self):
        def broken(**kw):
            raise RuntimeError("no extension")
        out = VirtualCameraOutput(on_error=self.errors.append, camera_factory=broken)
        out.send(_frame())
        out.send(_frame())
        self.assertTrue(out.failed)
        self.assertEqual(len(self.errors), 1)
        self.assertIn("OBS", self.errors[0])

    def test_send_failure_disables_and_close_resets(self):
        self.out.send(_frame())
        self.cams[0].send = lambda f: (_ for _ in ()).throw(RuntimeError("gone"))
        self.out.send(_frame())
        self.assertTrue(self.out.failed)
        self.assertTrue(self.cams[0].closed)
        self.out.close()
        self.assertFalse(self.out.failed)
        self.out.send(_frame())
        self.assertEqual(len(self.cams), 2)

    def test_ignores_non_bgr_frames(self):
        self.out.send(np.zeros((4, 4), np.uint8))
        self.out.send(None)
        self.assertEqual(self.cams, [])

    def test_float_frames_converted_to_uint8(self):
        self.out.send(np.full((48, 64, 3), 300.0))
        self.assertEqual(self.cams[0].frames[0].dtype, np.uint8)
        self.assertEqual(self.cams[0].frames[0][0, 0, 0], 255)


if __name__ == "__main__":
    unittest.main()
