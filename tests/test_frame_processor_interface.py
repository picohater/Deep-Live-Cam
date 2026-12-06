"""Every allowed frame processor must import and expose the processor interface.

load_frame_processor_module() calls sys.exit() on a missing module or method,
so this catches a broken processor before the app does. No model is loaded.
"""
import unittest

from modules.processors.frame.core import (
    ALLOWED_PROCESSORS,
    FRAME_PROCESSORS_INTERFACE,
    load_frame_processor_module,
)


class FrameProcessorInterfaceTest(unittest.TestCase):
    def test_every_allowed_processor_loads_with_full_interface(self) -> None:
        for name in sorted(ALLOWED_PROCESSORS):
            with self.subTest(processor=name):
                try:
                    module = load_frame_processor_module(name)
                except SystemExit:
                    self.fail(f"{name} failed to load or misses part of the interface")
                for method in FRAME_PROCESSORS_INTERFACE:
                    self.assertTrue(callable(getattr(module, method)), f"{name}.{method}")
                self.assertIsInstance(module.NAME, str)
                self.assertTrue(module.NAME.startswith("DLC."))

    def test_gpen_processors_are_distinct(self) -> None:
        gpen256 = load_frame_processor_module("face_enhancer_gpen256")
        gpen512 = load_frame_processor_module("face_enhancer_gpen512")
        self.assertEqual((gpen256.INPUT_SIZE, gpen512.INPUT_SIZE), (256, 512))
        self.assertNotEqual(gpen256.NAME, gpen512.NAME)
        self.assertIsNot(gpen256.get_enhancer.__self__, gpen512.get_enhancer.__self__)


if __name__ == "__main__":
    unittest.main()
