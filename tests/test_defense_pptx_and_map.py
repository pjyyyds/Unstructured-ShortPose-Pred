"""Automated layout, figure, link, and JSON-metric verification for the 20-slide defense PPTX."""
from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from scripts.build_defense_final_pptx import build_defense_pptx
    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False


class TestDefensePptxAndReviewLinks(unittest.TestCase):
    @unittest.skipUnless(HAS_PPTX, "python-pptx installed in system python")
    def test_defense_pptx_20_slides_bounds_figures_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = build_defense_pptx(Path(td) / "defense_20.pptx")
            prs = Presentation(str(out))
            self.assertEqual(len(prs.slides), 20)
            self.assertAlmostEqual(prs.slide_width.inches, 13.3333333, places=3)
            self.assertAlmostEqual(prs.slide_height.inches, 7.5, places=3)

            pic_slides: list[int] = []
            full_text_chunks: list[str] = []
            for idx, sl in enumerate(prs.slides, 1):
                for sh in sl.shapes:
                    self.assertGreaterEqual(sh.left.inches, -0.01, f"Slide {idx} left overflow")
                    self.assertGreaterEqual(sh.top.inches, -0.01, f"Slide {idx} top overflow")
                    self.assertLessEqual(sh.left.inches + sh.width.inches, 13.35, f"Slide {idx} right overflow")
                    self.assertLessEqual(sh.top.inches + sh.height.inches, 7.51, f"Slide {idx} bottom overflow")
                    if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        pic_slides.append(idx)
                        self.assertGreaterEqual(sh.top.inches, 1.20)
                        self.assertLessEqual(sh.top.inches + sh.height.inches, 6.90)
                    if sh.has_text_frame:
                        full_text_chunks.append(sh.text_frame.text)

            self.assertEqual(pic_slides, [9, 10, 11, 12, 13, 14])
            joined = "\n".join(full_text_chunks)
            for expected in (
                "0.4505 / 1.0085 m",
                "0.4382 / 0.9778 m",
                "0.5249 / 1.1011 m",
                "0.2803 m",
                "0.2772 m",
                "22/431=5.10%",
                "p=0.125",
                "+250.0 ms / +500.0 ms",
                "0.3545 / 0.8491 m",
                "+0.7301",
                "89.76% / 95.50%",
                "88.89% / 94.20%",
                "4.782 / 5.231 ms",
                "86 份",
                "0.5210 m",
                "0.9852 m",
                "0.3050",
                "18/82",
                "9.55->9.21 cm",
                "0.2396 vs CV 0.2552 / Official_ST 0.2653 m",
                "11/60",
                "7/82",
                "0.5164 / 1.0753 m",
                "-3.29 cm",
                "0.5300 m",
                "0.5294 m",
                "-0.92 cm",
                "0.4451 m",
                "0.3636 m",
                "0.3599 m",
                "0.3458 / 0.8220 m",
                "5/12",
                "6/12",
                "8/12",
                "3/10",
                "4/10",
                "6/10",
                "6/29",
                "4/29",
                "0.5369",
                "0.3725",
                "6.96%",
                "9.05%",
                "7.19%",
                "15.78%",
                "4.64%",
                "2.78%",
                "8.83 / 9.83 ms",
                "0.03125",
                "两站 61 转向窗",
                "自动姿态增加了小样本中的动作命中，在以转向为主的遮挡初现窗口中降低了轨迹误差；严格恢复后的停步早报、以及极低位移场景中稳定优于匀速，仍待验证。",
            ):
                self.assertIn(expected, joined)
            self.assertNotIn("0.3536", joined)
            self.assertNotIn("0.26%", joined)
            self.assertNotIn("0.2764", joined)
            self.assertNotIn("+873.1 ms", joined)
            self.assertIsNone(re.search(r"(?<![0-9])(?:6|4|1)/30\b", joined))

    def test_project_review_summary_links_and_waves_19_20(self) -> None:
        root = Path(__file__).resolve().parents[1]
        rev = root / "reviews" / "PROJECT_REVIEW_SUMMARY.md"
        txt = rev.read_text(encoding="utf-8")
        links = re.findall(r"\]\((?!https?://|#|file://)([^)]+)\)", txt)
        missing = [lk for lk in links if not (rev.parent / lk.split("#")[0]).exists()]
        self.assertEqual(missing, [], f"Broken links in PROJECT_REVIEW_SUMMARY.md: {missing}")
        self.assertIn("0.4505 / 1.0085 m", txt)
        self.assertIn("88.89% / 94.20%", txt)


if __name__ == "__main__":
    unittest.main()
