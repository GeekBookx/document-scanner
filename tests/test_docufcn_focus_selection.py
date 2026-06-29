import unittest

import numpy as np

from src.docufcn_detector import DocUFCNDetection, select_docufcn_candidate


def candidate(confidence, x1, y1, x2, y2):
    return {
        "confidence": confidence,
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    }


class DocUFCNFocusSelectionTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((400, 600, 3), dtype=np.uint8)

    def test_focus_point_prefers_containing_candidate(self):
        result = select_docufcn_candidate(
            [
                candidate(0.99, 10, 10, 250, 250),
                candidate(0.70, 320, 120, 560, 360),
            ],
            self.image,
            min_confidence=0.50,
            focus_point=(420, 220),
        )

        self.assertIsInstance(result, DocUFCNDetection)
        self.assertEqual(result.selection_reason, "focus_contains")
        self.assertEqual(result.raw_polygon, [[320, 120], [560, 120], [560, 360], [320, 360]])

    def test_focus_point_penalizes_full_frame_surface(self):
        result = select_docufcn_candidate(
            [
                candidate(0.95, 0, 0, 599, 399),
                candidate(0.80, 180, 90, 430, 310),
            ],
            self.image,
            min_confidence=0.50,
            focus_point=(260, 180),
        )

        self.assertIsInstance(result, DocUFCNDetection)
        self.assertEqual(result.raw_polygon, [[180, 90], [430, 90], [430, 310], [180, 310]])

    def test_focus_point_uses_nearest_candidate_when_none_contains(self):
        result = select_docufcn_candidate(
            [
                candidate(0.95, 10, 10, 160, 160),
                candidate(0.85, 360, 180, 520, 340),
            ],
            self.image,
            min_confidence=0.50,
            focus_point=(300, 210),
        )

        self.assertIsInstance(result, DocUFCNDetection)
        self.assertEqual(result.selection_reason, "focus_nearest")
        self.assertEqual(result.raw_polygon, [[360, 180], [520, 180], [520, 340], [360, 340]])

    def test_no_focus_keeps_confidence_selection(self):
        result = select_docufcn_candidate(
            [
                candidate(0.70, 10, 10, 160, 160),
                candidate(0.90, 360, 180, 520, 340),
            ],
            self.image,
            min_confidence=0.50,
        )

        self.assertIsInstance(result, DocUFCNDetection)
        self.assertEqual(result.selection_reason, "confidence")
        self.assertEqual(result.raw_polygon, [[360, 180], [520, 180], [520, 340], [360, 340]])


if __name__ == "__main__":
    unittest.main()
