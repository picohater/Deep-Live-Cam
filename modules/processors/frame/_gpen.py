"""Shared implementation of the GPEN-BFR face enhancer processors.

face_enhancer_gpen256.py and face_enhancer_gpen512.py differ only in model
size, so each builds a GpenEnhancer and exposes its bound methods as the
module-level frame processor interface (see processors/frame/core.py).
"""

import os
import threading
from typing import Any, List, Optional

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.face_analyser import get_one_face
from modules.paths import MODELS_DIR
from modules.typing import Face, Frame
from modules.utilities import is_image, is_video
from modules.processors.frame._onnx_enhancer import (
    align_face_onnx,
    create_onnx_session,
    enhance_face_onnx,
    infer_face_onnx,
    paste_face_onnx,
    warmup_session,
)

MIRROR_BASE_URL = "https://github.com/harisreedhar/Face-Upscalers-ONNX/releases/download/GPEN-BFR/"


class GpenEnhancer:
    def __init__(self, input_size: int) -> None:
        self.input_size = input_size
        self.name = f"DLC.FACE-ENHANCER-GPEN{input_size}"
        self.model_file = f"GPEN-BFR-{input_size}.onnx"
        self.mirror_url = MIRROR_BASE_URL + self.model_file
        self.session: Any = None
        self._lock = threading.Lock()

    def _obtain_model(self) -> Optional[str]:
        from modules.model_downloader import ensure_model
        from modules.utilities import conditional_download

        model_path = ensure_model(self.model_file)
        if model_path is not None:
            return model_path

        update_status(f"Retrying {self.model_file} from the mirror...", self.name)
        try:
            conditional_download(MODELS_DIR, [self.mirror_url])
        except Exception as error:
            update_status(f"Mirror download failed: {error}", self.name)
            return None
        fallback = os.path.join(MODELS_DIR, self.model_file)
        return fallback if os.path.exists(fallback) else None

    def pre_check(self) -> bool:
        if self._obtain_model() is None:
            update_status(
                f"Could not obtain {self.model_file}. Place it in the models folder "
                "manually or check your internet connection.",
                self.name,
            )
            return False
        return True

    def pre_start(self) -> bool:
        if not is_image(modules.globals.target_path) and not is_video(modules.globals.target_path):
            update_status("Select an image or video for target path.", self.name)
            return False
        return True

    def get_enhancer(self) -> Any:
        with self._lock:
            if self.session is None:
                model_path = self._obtain_model()
                if model_path is None:
                    raise FileNotFoundError(
                        f"Model file not found: {os.path.join(MODELS_DIR, self.model_file)}"
                    )
                print(f"{self.name}: Loading ONNX model from {model_path}")
                self.session = create_onnx_session(model_path)
                warmup_session(self.session)
                print(f"{self.name}: Model loaded successfully.")
        return self.session

    def enhance_face(self, temp_frame: Frame, face: Face) -> Frame:
        try:
            session = self.get_enhancer()
        except Exception as e:
            print(f"{self.name}: {e}")
            return temp_frame
        try:
            return enhance_face_onnx(temp_frame, face, session, self.input_size)
        except Exception as e:
            print(f"{self.name}: Error during face enhancement: {e}")
            return temp_frame

    # Live-preview API used by AsyncLiveEnhancer: align on the caller's thread,
    # infer on the background thread, paste with the current frame's alignment.
    def live_align(self, temp_frame: Frame, face: Face):
        return align_face_onnx(temp_frame, face, self.input_size)

    def live_infer(self, face_crop):
        return infer_face_onnx(self.get_enhancer(), face_crop, self.input_size)

    def live_paste(self, temp_frame: Frame, enhanced, inv_M) -> Frame:
        return paste_face_onnx(temp_frame, enhanced, inv_M, self.input_size)

    def process_frame(self, source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
        target_face = detected_faces[0] if detected_faces else get_one_face(temp_frame)
        if target_face is None:
            return temp_frame
        return self.enhance_face(temp_frame, target_face)

    def process_frame_v2(self, temp_frame: Frame) -> Frame:
        target_face = get_one_face(temp_frame)
        if target_face:
            temp_frame = self.enhance_face(temp_frame, target_face)
        return temp_frame

    def process_frames(
        self, source_path: str | None, temp_frame_paths: List[str], progress: Any = None
    ) -> None:
        for temp_frame_path in temp_frame_paths:
            temp_frame = imread_unicode(temp_frame_path)
            if temp_frame is not None:
                imwrite_unicode(temp_frame_path, self.process_frame(None, temp_frame))
            if progress:
                progress.update(1)

    def process_image(self, source_path: str | None, target_path: str, output_path: str) -> None:
        target_frame = imread_unicode(target_path)
        if target_frame is None:
            print(f"{self.name}: Error: Failed to read target image {target_path}")
            return
        imwrite_unicode(output_path, self.process_frame(None, target_frame))
        print(f"{self.name}: Enhanced image saved to {output_path}")

    def process_video(self, source_path: str | None, temp_frame_paths: List[str]) -> None:
        modules.processors.frame.core.process_video(source_path, temp_frame_paths, self.process_frames)
