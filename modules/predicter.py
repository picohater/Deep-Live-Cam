"""NSFW detection (opennsfw2 on Keras 3).

opennsfw2 needs a Keras backend (torch, tensorflow or jax). None of them is
guaranteed to be installed, so opennsfw2 is imported lazily: a missing backend
makes the filter report itself unavailable instead of crashing the app.
"""
import importlib.util
import os
from typing import Any, Callable, Optional

import numpy
import cv2
from PIL import Image

import modules.globals
from modules.gpu_processing import gpu_cvt_color
from modules.typing import Frame
from modules.utilities import has_image_extension

MAX_PROBABILITY = 0.85

_opennsfw2: Any = None
_unavailable_reason: Optional[str] = None
model = None


class NsfwFilterUnavailable(RuntimeError):
    """Raised when opennsfw2 or a Keras backend cannot be imported."""


def _load_opennsfw2() -> Any:
    global _opennsfw2, _unavailable_reason
    if _opennsfw2 is not None:
        return _opennsfw2
    if _unavailable_reason is not None:
        raise NsfwFilterUnavailable(_unavailable_reason)

    # Keras 3 defaults to the TensorFlow backend, which has no Python 3.14
    # wheels. opennsfw2 only runs inference, so any installed backend works;
    # pick one that is actually present before opennsfw2 imports keras.
    if "KERAS_BACKEND" not in os.environ:
        for backend in ("torch", "tensorflow", "jax"):
            if importlib.util.find_spec(backend) is not None:
                os.environ["KERAS_BACKEND"] = backend
                break
    try:
        import opennsfw2
    except ImportError as error:
        _unavailable_reason = (
            f"NSFW filter unavailable: {error}. "
            "Install a Keras backend, e.g. `pip install jax`."
        )
        raise NsfwFilterUnavailable(_unavailable_reason) from error
    _opennsfw2 = opennsfw2
    return opennsfw2


def is_available() -> bool:
    try:
        _load_opennsfw2()
        return True
    except NsfwFilterUnavailable:
        return False


def predict_frame(target_frame: Frame) -> bool:
    opennsfw2 = _load_opennsfw2()
    # Convert the frame to RGB before processing if color correction is enabled
    if modules.globals.color_correction:
        target_frame = gpu_cvt_color(target_frame, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(target_frame)
    image = opennsfw2.preprocess_image(image, opennsfw2.Preprocessing.YAHOO)
    global model
    if model is None:
        model = opennsfw2.make_open_nsfw_model()

    views = numpy.expand_dims(image, axis=0)
    _, probability = model.predict(views)[0]
    return probability > MAX_PROBABILITY


def predict_image(target_path: str) -> bool:
    return _load_opennsfw2().predict_image(target_path) > MAX_PROBABILITY


def predict_video(target_path: str) -> bool:
    _, probabilities = _load_opennsfw2().predict_video_frames(video_path=target_path, frame_interval=100)
    return any(probability > MAX_PROBABILITY for probability in probabilities)


def is_nsfw(target: Any) -> bool:
    """Return True if the target (path or frame) is NSFW.

    Raises NsfwFilterUnavailable if opennsfw2 cannot be loaded.
    """
    if isinstance(target, str):
        return predict_image(target) if has_image_extension(target) else predict_video(target)
    if isinstance(target, numpy.ndarray):
        return predict_frame(target)
    return False


def check_and_ignore_nsfw(
    target: Any,
    update_status: Callable[[str], None] = print,
    destroy: Optional[Callable[..., None]] = None,
) -> bool:
    """Return True if processing of `target` should be skipped.

    Skips when the target is NSFW, or when the filter is enabled but cannot
    run (failing closed, since the user asked for filtering).
    """
    try:
        nsfw = is_nsfw(target)
    except NsfwFilterUnavailable as error:
        update_status(str(error))
        return True
    if nsfw:
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False
