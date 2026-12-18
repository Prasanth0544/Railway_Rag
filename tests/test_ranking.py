import unittest
from types import SimpleNamespace

from app.ranking import _reciprocal_rank_fusion as fuse


def doc(text, collection="train_routes", score=0.0):
    return SimpleNamespace(page_content=text, metadata={
        "collection": collection, "relevance_score": score
    })


class RankingTests(unittest.TestCase):
    def test_shared_prefix(self):
        prefix = "x" * 100
        self.assertEqual(len(fuse([[doc(prefix + "A"), doc(prefix + "B")]])), 2)

    def test_collection_boundary(self):
        self.assertEqual(len(fuse([[doc("A"), doc("A", "stations")]])), 2)

    def test_one_vote_per_list_and_best_metadata(self):
        best = doc("A", score=0.9)
        result = fuse([[doc("A"), best], [doc("B"), doc("A")]])
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], best)
        self.assertAlmostEqual(best.metadata["rrf_score"], 1 / 61 + 1 / 62, places=6)

    def test_empty(self):
        self.assertEqual(fuse([[], []]), [])
