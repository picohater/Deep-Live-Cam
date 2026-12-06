"""Send processed live frames to a virtual camera (e.g. for Discord or Zoom).

Uses pyvirtualcam. On macOS that writes into the OBS Virtual Camera system
extension, which OBS Studio installs: OBS must be installed (and its virtual
camera set up once), but the OBS app does not need to be running. Other apps
then see the swapped video as the camera "OBS Virtual Camera".
"""

from typing import Callable, Optional, Tuple

import numpy as np

OUTPUT_FPS_DEFAULT = 30.0


class VirtualCameraOutput:
    """Lazily opened virtual camera that accepts BGR frames of any size.

    The camera is opened on the first frame, and reopened when the frame size
    changes. If it cannot be opened (pyvirtualcam or OBS missing) the reason is
    reported once through ``on_error`` and later sends are no-ops until
    ``close()`` resets it, so a failure never interrupts the live preview.
    """

    def __init__(
        self,
        fps: float = OUTPUT_FPS_DEFAULT,
        on_error: Optional[Callable[[str], None]] = None,
        on_start: Optional[Callable[[str], None]] = None,
        camera_factory: Optional[Callable[..., object]] = None,
    ) -> None:
        self._fps = fps if fps and fps > 0 else OUTPUT_FPS_DEFAULT
        self._on_error = on_error
        self._on_start = on_start
        self._factory = camera_factory
        self._cam = None
        self._size: Optional[Tuple[int, int]] = None
        self._failed = False

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def device(self) -> Optional[str]:
        return getattr(self._cam, "device", None) if self._cam is not None else None

    def send(self, frame: np.ndarray) -> None:
        if self._failed or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return
        height, width = frame.shape[:2]
        if self._cam is not None and self._size != (width, height):
            self._close_camera()
        if self._cam is None and not self._open(width, height):
            return
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        try:
            self._cam.send(np.ascontiguousarray(frame))
        except Exception as e:
            self._fail(f"Virtual camera stopped: {e}")

    def close(self) -> None:
        """Release the camera; the next send() tries to open it again."""
        self._close_camera()
        self._failed = False

    def _open(self, width: int, height: int) -> bool:
        try:
            if self._factory is not None:
                factory = self._factory
            else:
                import pyvirtualcam

                def factory(**kwargs):
                    return pyvirtualcam.Camera(
                        fmt=pyvirtualcam.PixelFormat.BGR, **kwargs
                    )

            self._cam = factory(width=width, height=height, fps=self._fps)
        except ImportError:
            self._fail(
                "Virtual camera needs the pyvirtualcam package. "
                "Run setup-macos.sh (or pip install pyvirtualcam)."
            )
            return False
        except Exception as e:
            self._fail(
                "Could not start the virtual camera. Install OBS Studio and "
                "start its Virtual Camera once so macOS enables it. "
                f"({e})"
            )
            return False
        self._size = (width, height)
        if self._on_start is not None:
            self._on_start(
                f"Virtual camera on: choose '{self.device or 'OBS Virtual Camera'}' "
                f"as the camera in Discord ({width}x{height})."
            )
        return True

    def _close_camera(self) -> None:
        cam, self._cam, self._size = self._cam, None, None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass

    def _fail(self, message: str) -> None:
        self._close_camera()
        self._failed = True
        print(f"[virtual-camera] {message}", flush=True)
        if self._on_error is not None:
            self._on_error(message)
