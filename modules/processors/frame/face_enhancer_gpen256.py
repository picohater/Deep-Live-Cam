"""GPEN-BFR-256 face enhancer — ONNX-based face restoration at 256x256.

The implementation is shared with the other GPEN size in _gpen.py.
"""
from modules.processors.frame._gpen import GpenEnhancer

_ENHANCER = GpenEnhancer(256)

NAME = _ENHANCER.name
INPUT_SIZE = _ENHANCER.input_size
MODEL_FILE = _ENHANCER.model_file

pre_check = _ENHANCER.pre_check
pre_start = _ENHANCER.pre_start
get_enhancer = _ENHANCER.get_enhancer
enhance_face = _ENHANCER.enhance_face
live_align = _ENHANCER.live_align
live_infer = _ENHANCER.live_infer
live_paste = _ENHANCER.live_paste
process_frame = _ENHANCER.process_frame
process_frame_v2 = _ENHANCER.process_frame_v2
process_frames = _ENHANCER.process_frames
process_image = _ENHANCER.process_image
process_video = _ENHANCER.process_video
