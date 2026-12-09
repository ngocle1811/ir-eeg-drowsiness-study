import unittest

import numpy as np

from tools.assisted_event_review.proposals import check_clip, clip_proposals
from tools.event_label_audit.audit import ClipMap


class ProposalTests(unittest.TestCase):
    def run_clip(self, source, *, player=None, scores=None, status=None,
                 cache_times=None, cache_ids=None, extra_gaps=None):
        source = np.asarray(source, dtype=float)
        player = np.asarray(source if player is None else player, dtype=float)
        ids = np.arange(len(source))
        mapping = ClipMap("EV001", "example", "fixture", player, source, ids, ids,
                          (float(player[0]), float(player[-1])), extra_gaps or [])
        times = np.asarray(source if cache_times is None else cache_times, dtype=float)
        result = clip_proposals(mapping, {
            "source_s": times,
            "frame_index": np.arange(len(times)) if cache_ids is None else np.asarray(cache_ids),
            "stride": 1,
            "status_code": np.zeros(len(times)) if status is None else np.asarray(status),
            "p_closed_pair": np.full(len(times), .8) if scores is None else np.asarray(scores),
        })
        check_clip(mapping, result)
        return result

    def test_compressed_player_time_uses_source_duration(self):
        result = self.run_clip([10, 10.08, 10.16, 10.24], player=[0, .04, .08, .12],
                               scores=[.25, .4, .3, .05])
        proposal, = result["proposals"]
        self.assertEqual(proposal["id"], "EV001-P001")
        self.assertAlmostEqual(proposal["end_s"], .08)
        self.assertAlmostEqual(proposal["source_duration_s"], .16)
        self.assertAlmostEqual(proposal["source_resolution_s"], .08)
        self.assertAlmostEqual(proposal["context_end_s"], .12)

    def test_source_gap_remains_visible_in_compressed_player_time(self):
        result = self.run_clip([0, .07, .14, .40, .47, .54],
                               player=[0, .05, .10, .15, .20, .25])
        self.assertEqual(result["gap_intervals_s"], [[.10, .15]])
        self.assertEqual(result["source_gap_intervals_s"], [[.10, .15]])
        left, right = result["proposals"]
        self.assertEqual(left["context_end_s"], .10)
        self.assertEqual(right["context_start_s"], .15)

    def test_cache_gap_splits_dense_catalog_frames(self):
        result = self.run_clip(np.arange(13) * .05, cache_times=[0, .07, .14, .45, .52, .59])
        self.assertEqual(len(result["proposals"]), 2)
        self.assertTrue(any(np.allclose(gap, [.14, .45]) for gap in result["gap_intervals_s"]))

    def test_unknown_status_and_nonfinite_score_split(self):
        times = np.arange(7) * .07
        for status, scores in (([0, 0, 0, 99, 0, 0, 0], [.8] * 7),
                               ([0] * 7, [.8, .8, .8, np.nan, .8, .8, .8])):
            with self.subTest(status=status):
                result = self.run_clip(times, status=status, scores=scores)
                self.assertEqual(len(result["proposals"]), 2)
                self.assertTrue(np.allclose(result["gap_intervals_s"], [[.14, .28]]))
                self.assertEqual(result["source_gap_intervals_s"], [])
                self.assertFalse(any("Video nguồn có" in line for line in result["warnings"]))
                self.assertTrue(any("không dùng được" in line for line in result["warnings"]))

    def test_extra_mapping_gap_prevents_crossing_even_with_dense_samples(self):
        result = self.run_clip(np.arange(7) * .07, extra_gaps=[(.16, .25)])
        self.assertEqual(len(result["proposals"]), 2)
        self.assertTrue(np.allclose(result["gap_intervals_s"], [[.14, .28]]))
        self.assertTrue(np.allclose(result["source_gap_intervals_s"], [[.16, .25]]))

    def test_missing_frame_index_splits_despite_short_timestamp_step(self):
        result = self.run_clip(np.arange(6) * .07, cache_ids=[0, 1, 2, 4, 5, 6])
        self.assertEqual(len(result["proposals"]), 2)
        self.assertTrue(np.allclose(result["gap_intervals_s"], [[.14, .21]]))

    def test_zero_candidates_preserves_frames_and_warns(self):
        result = self.run_clip([0, .07, .14], scores=[.3, .3, .3])
        self.assertEqual(result["proposals"], [])
        self.assertEqual(result["frame_times_s"], [0, .07, .14])
        self.assertEqual(result["gap_intervals_s"], [])
        self.assertTrue(any("Không có gợi ý" in line for line in result["warnings"]))

    def test_no_usable_cache_explicitly_marks_whole_clip(self):
        result = self.run_clip([0, .07, .14], status=[2, 2, 2])
        self.assertEqual(result["proposals"], [])
        self.assertEqual(result["gap_intervals_s"], [[0, .14]])


if __name__ == "__main__":
    unittest.main()
