"""Tests for AsyncLiveEnhancer with stand-in enhancer modules.

The fake enhancer's model can be held on a gate, so the tests control exactly
when inferences finish.
"""
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.processors.frame import _onnx_enhancer  # noqa: E402
from modules.processors.frame.async_enhancer import (  # noqa: E402
    AsyncLiveEnhancer,
    apply_correction,
)

KPS = np.float32([[130, 110], [190, 110], [160, 140], [135, 170], [185, 170]])


def _face(kps=KPS):
    return SimpleNamespace(kps=np.array(kps, dtype=np.float32))


class _FakeEnhancer:
    """Crops are 8x8 copies of a frame region; the model adds ``delta``.
    Each inference waits for ``gate`` and raises while ``fail`` is set."""

    def __init__(self, name="FAKE", delta=50):
        self.NAME = name
        self.delta = delta
        self.gate = threading.Event()
        self.fail = False
        self.done = threading.Event()

    def live_align(self, frame, face):
        return frame[:8, :8].copy(), (0, 0)

    def live_infer(self, crop):
        assert self.gate.wait(5)
        try:
            if self.fail:
                raise RuntimeError("boom")
            return crop + self.delta
        finally:
            self.done.set()

    def live_paste(self, frame, enhanced, ctx):
        out = frame.copy()
        out[:8, :8] = enhanced
        return out


def _frame(value=10):
    return np.full((32, 32, 3), value, dtype=np.uint8)


def _wait_for_result(enhancer, fake, frame, face, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        out = enhancer.enhance(fake, frame, face)
        if not np.array_equal(out, frame):
            return out
        time.sleep(0.01)
    raise AssertionError("no enhanced result arrived")


class AsyncLiveEnhancerTest(unittest.TestCase):
    def setUp(self):
        self.enhancer = AsyncLiveEnhancer()

    def tearDown(self):
        self.enhancer.close()

    def test_passes_frames_through_until_first_result(self):
        fake = _FakeEnhancer()
        frame = _frame()
        out = self.enhancer.enhance(fake, frame, _face())
        self.assertTrue(np.array_equal(out, frame))

        fake.gate.set()
        out = _wait_for_result(self.enhancer, fake, frame, _face())
        self.assertTrue((out[:8, :8] == 60).all())
        self.assertTrue((out[8:, 8:] == 10).all())

    def test_result_of_other_enhancer_is_not_pasted(self):
        first = _FakeEnhancer("FIRST")
        first.gate.set()
        _wait_for_result(self.enhancer, first, _frame(), _face())

        second = _FakeEnhancer("SECOND")
        frame = _frame()
        out = self.enhancer.enhance(second, frame, _face())
        self.assertTrue(np.array_equal(out, frame))
        second.gate.set()

    def test_clear_drops_result(self):
        fake = _FakeEnhancer()
        fake.gate.set()
        _wait_for_result(self.enhancer, fake, _frame(), _face())

        fake.gate.clear()
        self.enhancer.clear()
        frame = _frame()
        out = self.enhancer.enhance(fake, frame, _face())
        self.assertTrue(np.array_equal(out, frame))
        fake.gate.set()

    def test_failed_inference_shows_unenhanced_frame(self):
        fake = _FakeEnhancer()
        fake.gate.set()
        _wait_for_result(self.enhancer, fake, _frame(), _face())

        fake.fail = True
        fake.done.clear()
        self.enhancer.enhance(fake, _frame(), _face())
        self.assertTrue(fake.done.wait(5))
        time.sleep(0.05)
        frame = _frame()
        out = self.enhancer.enhance(fake, frame, _face())
        self.assertTrue(np.array_equal(out, frame))

    def test_target_switch_drops_result(self):
        fake = _FakeEnhancer()
        fake.gate.set()
        _wait_for_result(self.enhancer, fake, _frame(), _face())

        fake.gate.clear()
        far = KPS + np.float32([400, 0])
        frame = _frame()
        out = self.enhancer.enhance(fake, frame, _face(far))
        self.assertTrue(np.array_equal(out, frame))
        fake.gate.set()

    def test_missing_face_or_landmarks_pass_through(self):
        fake = _FakeEnhancer()
        fake.live_align = lambda frame, face: (None, None)
        frame = _frame()
        self.assertIs(self.enhancer.enhance(fake, frame, None), frame)
        self.assertIs(self.enhancer.enhance(fake, frame, _face()), frame)


class ApplyCorrectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.source = rng.integers(60, 190, (64, 64, 3), dtype=np.uint8)
        self.enhanced = np.clip(self.source.astype(int) + 30, 0, 255).astype(np.uint8)

    def test_unchanged_face_gets_full_enhancement(self):
        out = apply_correction(self.source, self.source, self.enhanced)
        self.assertTrue(np.array_equal(out, self.enhanced))

    def test_changed_region_shows_current_face(self):
        current = self.source.copy()
        current[:, 32:] = 250  # right half changed a lot (e.g. mouth opened)
        out = apply_correction(current, self.source, self.enhanced)
        # Away from the boundary: left half enhanced, right half current.
        self.assertTrue(np.array_equal(out[:, :20], self.enhanced[:, :20]))
        self.assertTrue(np.array_equal(out[:, 44:], current[:, 44:]))


class _IdentitySession:
    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, feed):
        return [feed["input"]]


class OnnxEnhancerSplitTest(unittest.TestCase):
    def test_split_steps_match_enhance_face_onnx(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        face = _face()
        session = _IdentitySession()

        whole = _onnx_enhancer.enhance_face_onnx(frame.copy(), face, session, 64)
        crop, inv_m = _onnx_enhancer.align_face_onnx(frame, face, 64)
        enhanced = _onnx_enhancer.infer_face_onnx(session, crop, 64)
        split = _onnx_enhancer.paste_face_onnx(frame.copy(), enhanced, inv_m, 64)
        self.assertTrue(np.array_equal(whole, split))

    def test_align_without_landmarks(self):
        crop, inv_m = _onnx_enhancer.align_face_onnx(
            np.zeros((10, 10, 3), np.uint8), SimpleNamespace(kps=None), 64
        )
        self.assertIsNone(crop)
        self.assertIsNone(inv_m)


if __name__ == "__main__":
    unittest.main()
