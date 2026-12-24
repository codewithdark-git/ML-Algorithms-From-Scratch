import numpy as np
import pytest

from ml_from_scratch import KMeans, adjusted_rand_score


def test_recovers_separated_blobs(three_blobs) -> None:
    X, y = three_blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) == pytest.approx(1.0)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    centers = model.cluster_centers_[model.labels_]
    assert model.inertia_ == pytest.approx(np.sum((X - centers) ** 2))


def test_one_cluster_is_the_mean(three_blobs) -> None:
    X, _ = three_blobs
    model = KMeans(n_clusters=1, random_state=0).fit(X)
    np.testing.assert_allclose(model.cluster_centers_[0], X.mean(axis=0))


def test_both_spellings_of_kmeans_plusplus_agree(three_blobs) -> None:
    X, _ = three_blobs
    first, second = (
        KMeans(3, init=name, random_state=1).fit(X).cluster_centers_
        for name in ("k-means++", "kmeans++")
    )
    np.testing.assert_array_equal(first, second)


def test_more_clusters_than_samples_is_rejected() -> None:
    with pytest.raises(ValueError, match="n_clusters"):
        KMeans(n_clusters=3).fit([[0.0], [1.0]])
