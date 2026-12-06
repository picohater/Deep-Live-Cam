"""Tests for the macOS camera picker order (built-in camera first)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ui import order_mac_cameras  # noqa: E402


class OrderMacCamerasTest(unittest.TestCase):
    def test_builtin_first_virtual_last(self):
        found = [(0, "OBS Virtual Camera"), (1, "iPhone Camera"), (2, "MacBook Pro Camera")]
        self.assertEqual(
            order_mac_cameras(found),
            ([2, 1, 0], ["MacBook Pro Camera", "iPhone Camera", "OBS Virtual Camera"]),
        )

    def test_facetime_camera_counts_as_builtin(self):
        found = [(0, "Logitech BRIO"), (1, "FaceTime HD Camera")]
        self.assertEqual(order_mac_cameras(found)[1], ["FaceTime HD Camera", "Logitech BRIO"])

    def test_keeps_index_order_within_a_group(self):
        found = [(1, "USB Camera B"), (0, "USB Camera A")]
        self.assertEqual(order_mac_cameras(found), ([0, 1], ["USB Camera A", "USB Camera B"]))


if __name__ == "__main__":
    unittest.main()
