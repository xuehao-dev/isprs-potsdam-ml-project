"""对已训练 sklearn.SVC 做同一核函数与 OVO 投票的分块向量化推断。

训练器、支持向量、对偶系数、截距和预处理器均直接来自原 SVC，
不重新拟合、不近似核、不减少支持向量。只把 libsvm 逐样本的计算
重排为 float64 BLAS 矩阵运算；距离边界极近的样本回退原生 predict。

公式和系数布局依据 sklearn 1.3.2 的官方实现：
https://github.com/scikit-learn/scikit-learn/blob/1.3.2/sklearn/svm/src/libsvm/svm.cpp
https://github.com/scikit-learn/scikit-learn/blob/1.3.2/sklearn/svm/_base.py
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted


class FastSVCPredictor:
    """可在线程间只读复用的 SVC 推断器，临时核矩阵按 batch_size 限制。"""

    def __init__(self, pipeline, batch_size=8192, boundary_tolerance=1e-7):
        self.pipeline = pipeline
        self.batch_size = int(batch_size)
        self.boundary_tolerance = float(boundary_tolerance)
        if self.batch_size < 1 or self.boundary_tolerance < 0:
            raise ValueError('batch_size 必须为正且 boundary_tolerance 不得为负')
        self.svc = pipeline.steps[-1][1] if isinstance(pipeline, Pipeline) else pipeline
        if not isinstance(self.svc, SVC):
            raise TypeError('向量化推断只接受真实 sklearn.svm.SVC')
        check_is_fitted(self.svc)
        self.transformer = pipeline[:-1] if isinstance(pipeline, Pipeline) and len(pipeline.steps) > 1 else None
        self.classes = self.svc.classes_
        self.kernel = self.svc.kernel
        self.support = np.ascontiguousarray(self.svc.support_vectors_, dtype=np.float64)
        # binary 的公开 dual_coef/intercept 与 libsvm 内部符号约定不同；
        # 非本实验的 binary、稀疏、precomputed、callable、break_ties 情况直接原生推断。
        self.native_only = (len(self.classes) < 3 or self.kernel not in ('linear', 'rbf', 'poly', 'sigmoid')
                            or bool(self.svc.break_ties) or bool(getattr(self.svc, '_sparse', False)))
        self.pairs = [(i, j) for i in range(len(self.classes)) for j in range(i + 1, len(self.classes))]
        if self.native_only:
            return
        starts = np.r_[0, np.cumsum(self.svc.n_support_)]
        # 每个二分类器仅使用两类支持向量，布局与官方 _one_vs_one_coef 一致。
        coefficients = np.zeros((len(self.support), len(self.pairs)), dtype=np.float64)
        for p, (i, j) in enumerate(self.pairs):
            si, sj = slice(starts[i], starts[i + 1]), slice(starts[j], starts[j + 1])
            coefficients[si, p] = self.svc.dual_coef_[j - 1, si]
            coefficients[sj, p] = self.svc.dual_coef_[i, sj]
        self.coefficients = np.ascontiguousarray(coefficients)
        # 六分类时，每一类支持向量只参与五个二分类器；跳过其余零系数列，
        # 保留原有全部支持向量与非零系数，避免对 15 列稠密零块做重复乘法。
        self.coefficient_blocks = []
        for i in range(len(self.classes)):
            section = slice(starts[i], starts[i + 1])
            columns = np.array([p for p, pair in enumerate(self.pairs) if i in pair])
            block = np.ascontiguousarray(self.coefficients[section][:, columns])
            self.coefficient_blocks.append((section, columns, block))
        self.intercept = np.asarray(self.svc.intercept_, dtype=np.float64)
        self.support_norm = np.einsum('ij,ij->i', self.support, self.support)
        self.linear_weights = self.support.T @ self.coefficients if self.kernel == 'linear' else None
        self.max_coefficient_l1 = float(np.abs(self.coefficients).sum(axis=0).max())
        # 本机实测低维 cdist 较快，高维 BLAS 距离恒等式较快；两者都为
        # float64 的完整平方欧氏距离，无核近似或支持向量截断。
        self.distance_backend = 'cdist' if self.support.shape[1] <= 6 else 'blas'

    def _decision(self, transformed):
        if self.kernel == 'linear':
            return transformed @ self.linear_weights + self.intercept
        if self.kernel == 'rbf':
            if self.distance_backend == 'cdist':
                kernel = cdist(transformed, self.support, metric='sqeuclidean')
            else:
                kernel = transformed @ self.support.T
                kernel *= -2.0
                kernel += np.einsum('ij,ij->i', transformed, transformed)[:, None]
                kernel += self.support_norm[None, :]
                np.maximum(kernel, 0.0, out=kernel)
            kernel *= -self.svc._gamma
            np.exp(kernel, out=kernel)
            decisions = np.zeros((len(transformed), len(self.pairs)), dtype=np.float64)
            for section, columns, coefficients in self.coefficient_blocks:
                decisions[:, columns] += kernel[:, section] @ coefficients
            return decisions + self.intercept
        kernel = transformed @ self.support.T
        if self.kernel == 'poly':
            kernel *= self.svc._gamma
            kernel += self.svc.coef0
            np.power(kernel, self.svc.degree, out=kernel)
        elif self.kernel == 'sigmoid':
            kernel *= self.svc._gamma
            kernel += self.svc.coef0
            np.tanh(kernel, out=kernel)
        return kernel @ self.coefficients + self.intercept

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError('X 必须为二维特征数组')
        if self.native_only:
            return self.pipeline.predict(X)
        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), self.batch_size):
            end = min(len(X), start + self.batch_size)
            original = X[start:end]
            # 保持预处理器的原始输入精度：float32 样本先按原 pipeline 变换，
            # 然后才与原生 libsvm 一样转为 float64，避免标准化舍入方式变化。
            transformed = self.transformer.transform(original) if self.transformer is not None else original
            transformed = np.ascontiguousarray(transformed, dtype=np.float64)
            decisions = self._decision(transformed)
            votes = np.zeros((len(original), len(self.classes)), dtype=np.int16)
            for p, (i, j) in enumerate(self.pairs):
                positive = decisions[:, p] > 0.0
                votes[:, i] += positive
                votes[:, j] += ~positive
            predicted = self.classes[np.argmax(votes, axis=1)]
            # 与 libsvm 相同：相同票数取 classes_ 顺序中的第一类。
            # float64 的求和顺序可能影响极近零决策，因此保守回退原生模型。
            norm = np.max(np.einsum('ij,ij->i', transformed, transformed), initial=0.0)
            tolerance = max(self.boundary_tolerance,
                            32 * np.finfo(np.float64).eps * max(1.0, norm, float(self.support_norm.max()))
                            * max(1.0, self.max_coefficient_l1))
            uncertain = np.any(np.abs(decisions) <= tolerance, axis=1) | ~np.all(np.isfinite(decisions), axis=1)
            if uncertain.any():
                predicted[uncertain] = self.pipeline.predict(original[uncertain])
            result[start:end] = predicted
        return result


def predict_pipeline(pipeline, X, batch_size=8192):
    """一次调用的便捷接口；重复预测推荐复用 FastSVCPredictor 实例。"""
    return FastSVCPredictor(pipeline, batch_size=batch_size).predict(X)
