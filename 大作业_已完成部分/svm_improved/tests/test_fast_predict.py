"""同一 sklearn.SVC 模型的原生推断与向量化推断必须一致。"""
import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from svm_pipeline.fast_predict import FastSVCPredictor, predict_pipeline


def _data(n, dimensions, classes, seed):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % classes
    centers = rng.normal(size=(classes, dimensions))
    return rng.normal(size=(n, dimensions)) + centers[y], y


@pytest.mark.parametrize('kernel', ['linear', 'rbf', 'poly', 'sigmoid'])
def test_multiclass_matches_original_with_preprocessing(kernel):
    X, y = _data(240, 12, 6, 42)
    X = np.column_stack((X, np.ones(len(X)))).astype(np.float32)
    with threadpool_limits(limits=1):
        model = Pipeline([('constant', VarianceThreshold()), ('scale', StandardScaler()),
                          ('pca', PCA(n_components=8)),
                          ('svc', SVC(kernel=kernel, C=0.1, gamma=0.1, coef0=0.3, max_iter=20000))]).fit(X, y)
    probes = np.concatenate((X, np.random.RandomState(1).normal(size=(2000, 13)).astype(np.float32)))
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(predict_pipeline(model, probes, batch_size=113), model.predict(probes))


def test_boundary_fallback_and_binary():
    X, y = _data(100, 6, 3, 12)
    model = Pipeline([('scale', StandardScaler()), ('svc', SVC())]).fit(X, y)
    predictor = FastSVCPredictor(model, boundary_tolerance=np.inf)
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(predictor.predict(X), model.predict(X))
    binary = SVC().fit(X, y > 0)
    np.testing.assert_array_equal(predict_pipeline(binary, X), binary.predict(X))
