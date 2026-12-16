def test_skimage_similarity_transform():
    from skimage.transform import SimilarityTransform

    assert callable(SimilarityTransform)


def test_uniface_imports():
    from uniface import AdaFace, RetinaFace
    from uniface.face_utils import compute_similarity
    from uniface.landmark import Landmark106

    for obj in (AdaFace, RetinaFace, compute_similarity, Landmark106):
        assert callable(obj)
