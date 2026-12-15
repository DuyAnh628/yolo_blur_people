import unittest


class UnifaceImportTest(unittest.TestCase):
    def test_skimage_similarity_transform(self):
        from skimage.transform import SimilarityTransform

        self.assertTrue(callable(SimilarityTransform))

    def test_uniface_imports(self):
        from uniface import AdaFace, RetinaFace
        from uniface.face_utils import compute_similarity
        from uniface.landmark import Landmark106

        for obj in (AdaFace, RetinaFace, compute_similarity, Landmark106):
            self.assertTrue(callable(obj))


if __name__ == "__main__":
    unittest.main()
