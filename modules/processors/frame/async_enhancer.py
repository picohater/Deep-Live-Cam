"""Run a face enhancer off the live preview's processing thread.

The enhancers (GFPGAN, GPEN) take 90-500 ms per face on Apple Silicon, so
running them inline caps the live preview at a few FPS. ``AsyncLiveEnhancer``
works like ``face_swapper.AsyncLiveSwapper``: each frame's aligned face crop
goes to a background thread that only ever works on the newest crop, and the
most recent enhanced crop is pasted using the *current* frame's alignment.
The preview runs at swap speed.

Pasting the old enhanced face as-is would show an old expression on top of
the current one. Instead only the enhancer's *correction* (enhanced crop minus
the crop it was given) is applied to the current crop, and only where the
current crop still matches that older one: parts that moved since, such as an
opening mouth, show the current face at once and are enhanced again on the
next inference.

An enhancer module takes part by providing:

* ``live_align(frame, face) -> (crop, ctx)`` (``(None, None)`` on failure),
  cheap, called on the preview thread;
* ``live_infer(crop) -> enhanced_crop``, the model call, run on the
  background thread (it may load the model on first use);
* ``live_paste(frame, enhanced_crop, ctx) -> frame``, cheap.
"""

import queue
import threading
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from modules.typing import Face, Frame


def _put_latest(jobs: queue.Queue, job: Any) -> None:
    """Put ``job`` in the one-slot queue ``jobs``, replacing a waiting one."""
    while True:
        try:
            jobs.put_nowait(job)
            return
        except queue.Full:
            try:
                jobs.get_nowait()
            except queue.Empty:
                pass


# Mean absolute difference (0-255, after a light blur) between the current
# crop and the crop the enhancer last saw: at or below STABLE the correction
# applies in full, at or above MOVED not at all, linearly in between.
STABLE_DIFF = 6.0
MOVED_DIFF = 22.0


def apply_correction(current: np.ndarray, source: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    """Apply the enhancer's correction for ``source`` to ``current``.

    All three are aligned crops of the same size. Returns ``enhanced`` where
    ``current`` equals ``source`` and ``current`` where the face has changed.
    """
    size = current.shape[0]
    k = max(3, (size // 64) | 1)  # odd blur kernel scaled to the crop size
    cur_b = cv2.GaussianBlur(current, (k, k), 0)
    src_b = cv2.GaussianBlur(source, (k, k), 0)
    diff = cv2.absdiff(cur_b, src_b).astype(np.float32).mean(axis=2)
    weight = np.clip((MOVED_DIFF - diff) / (MOVED_DIFF - STABLE_DIFF), 0.0, 1.0)
    # Soften the weight map so moving areas fade in rather than show seams.
    weight = cv2.GaussianBlur(weight, (k * 2 + 1, k * 2 + 1), 0)[:, :, None]
    correction = enhanced.astype(np.float32) - source.astype(np.float32)
    out = current.astype(np.float32) + weight * correction
    return np.clip(out, 0, 255).astype(np.uint8)


class AsyncLiveEnhancer:
    # Same target-switch thresholds as AsyncLiveSwapper: beyond these changes
    # since the previous frame the detector is taken to have switched people.
    MAX_TARGET_JUMP = 2.0
    MAX_TARGET_SCALE = 1.5

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        # Bumped by clear(); a result from an older generation is dropped.
        self._generation = 0
        # (enhancer module, crop it was given, enhanced crop)
        self._result: Optional[Tuple[Any, np.ndarray, np.ndarray]] = None
        self._last_eyes: Optional[Tuple[np.ndarray, float]] = None
        self._thread = threading.Thread(
            target=self._run, name="DLC.ASYNC-ENHANCE", daemon=True
        )
        self._thread.start()

    def enhance(self, enhancer: Any, temp_frame: Frame, face: Optional[Face]) -> Frame:
        """Paste the latest result of ``enhancer`` onto ``face``.

        Returns ``temp_frame`` unchanged until a first result is ready.
        """
        if face is None:
            return temp_frame
        try:
            crop, ctx = enhancer.live_align(temp_frame, face)
        except Exception as e:
            print(f"{enhancer.NAME}: Error aligning face: {e}")
            return temp_frame
        if crop is None:
            return temp_frame

        kps = getattr(face, "kps", None)
        if kps is not None and self._is_new_target(np.asarray(kps, dtype=np.float32)):
            self.clear()
        with self._lock:
            job = (self._generation, enhancer, crop)
            result = self._result
        _put_latest(self._jobs, job)

        # A result from another enhancer (the user switched models) or for a
        # differently sized crop must not be pasted.
        if result is None or result[0] is not enhancer:
            return temp_frame
        _, source, enhanced = result
        if source.shape != crop.shape or enhanced.shape != crop.shape:
            return temp_frame
        try:
            corrected = apply_correction(crop, source, enhanced)
            return enhancer.live_paste(temp_frame, corrected, ctx)
        except Exception as e:
            print(f"{enhancer.NAME}: Error pasting enhanced face: {e}")
            return temp_frame

    def clear(self) -> None:
        """Forget the current result and any waiting crop, e.g. because the
        face was lost."""
        with self._lock:
            self._generation += 1
            self._result = None
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        """Stop the background thread, waiting for an inference in progress."""
        self.clear()
        _put_latest(self._jobs, None)
        self._thread.join()

    def _is_new_target(self, kps: np.ndarray) -> bool:
        if kps.shape[0] < 2:
            return False
        center = kps[:2].mean(axis=0)
        distance = float(np.linalg.norm(kps[0] - kps[1]))
        previous = self._last_eyes
        self._last_eyes = (center, distance)
        if previous is None or previous[1] <= 0 or distance <= 0:
            return previous is not None
        scale = distance / previous[1]
        return (
            float(np.linalg.norm(center - previous[0])) > self.MAX_TARGET_JUMP * previous[1]
            or not 1 / self.MAX_TARGET_SCALE <= scale <= self.MAX_TARGET_SCALE
        )

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            generation, enhancer, crop = job
            with self._lock:
                if generation != self._generation:
                    continue
            try:
                enhanced = enhancer.live_infer(crop)
            except Exception as e:
                print(f"{enhancer.NAME}: Error during face enhancement: {e}")
                enhanced = None
            with self._lock:
                if generation == self._generation:
                    self._result = (
                        None if enhanced is None else (enhancer, crop, enhanced)
                    )
