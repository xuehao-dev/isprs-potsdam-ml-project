"""随源码发布的默认计算配置；JSON 配置可显式覆盖。"""
DEFAULT_CONFIG = {
    'seed': 20261128, 'train_samples': 1800, 'validation_per_image': 1200,
    'candidate_per_image': 50000, 'block': 608, 'halo': 32,
    'glcm_cell': 32, 'glcm_levels': 16, 'cv_folds': 3, 'jobs': 4,
    'svc_cache_mb': 64, 'pca_components': None,
    'prediction_jobs': 6, 'inference_batch_size': 1024, 'inference_engine': 'vectorized_svc',
    'linear_C': [0.1, 1.0, 10.0], 'rbf_C': [1.0, 10.0, 100.0],
    'rbf_gamma': ['scale', 0.01, 0.1], 'learning_sizes': [300, 600, 1200, 1800],
    'rationale': '可用内存约2GiB；1800训练像素，每类300；按原图三折CV，四线程；测试全有效像素。'
}
