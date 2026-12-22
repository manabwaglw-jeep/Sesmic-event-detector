"""
ml/__init__.py
==============
Machine-Learning module placeholder.

This package is intentionally empty at Stage 1.

Planned contents (Stage 2+)
----------------------------
classifiers/
    earthquake_noise_classifier.py
        - Binary classifier: seismic event vs. ambient noise
        - Input: preprocessed waveform windows (numpy arrays)
        - Models to explore: CNN-1D, Random Forest, SVM

detectors/
    phase_picker.py
        - P-wave and S-wave arrival time detection
        - Enables hypocenter localisation when combined with multi-station data
        - Algorithms: STA/LTA (classical), PhaseNet (deep learning)

estimators/
    magnitude_estimator.py
        - Estimate local magnitude (Ml) from peak amplitude
        - Later: moment magnitude (Mw) from waveform inversion

pipelines/
    training_pipeline.py
        - Orchestrates data loading, feature extraction, training, evaluation
        - Uses scikit-learn Pipeline or PyTorch Lightning (TBD)

IMPORTANT: Do NOT add prediction claims to this module.
The goal is signal classification and parameter estimation, not
real-time earthquake forecasting, which is a separate (unsolved) problem.
"""

from app.ml.dataset import (
    DEFAULT_OUTPUT_CSV,
    create_feature_dataset,
    extract_window_features,
    find_raw_waveform_files,
    preprocess_trace,
    process_waveform_file,
)
from app.ml.instance_loader import (
    COMPONENT_INDEX_MAP,
    COMPONENT_ORDER,
    DEFAULT_EVENTS_COUNTS_HDF5,
    DEFAULT_EVENTS_METADATA,
    DEFAULT_NOISE_HDF5,
    DEFAULT_NOISE_METADATA,
    EXPECTED_SHAPE,
    SAMPLING_INTERVAL_S,
    SAMPLING_RATE_HZ,
    WAVEFORM_DURATION_S,
    InstanceDatasetLoader,
    InstanceEventsLoader,
    InstanceHDF5Reader,
    InstanceNoiseLoader,
    load_earthquake_waveform,
    load_events_metadata,
    load_instance_metadata,
    load_noise_metadata,
    load_noise_waveform,
)
from app.ml.splitter import (
    DEFAULT_SPLITS_DIR,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    MANIFEST_FILE,
    RANDOM_SEED,
    InstanceSplitter,
)

__all__ = [
    # dataset.py exports
    "create_feature_dataset",
    "extract_window_features",
    "find_raw_waveform_files",
    "preprocess_trace",
    "process_waveform_file",
    "DEFAULT_OUTPUT_CSV",
    # instance_loader.py exports
    "InstanceDatasetLoader",
    "InstanceEventsLoader",
    "InstanceNoiseLoader",
    "InstanceHDF5Reader",
    "load_instance_metadata",
    "load_events_metadata",
    "load_noise_metadata",
    "load_earthquake_waveform",
    "load_noise_waveform",
    "SAMPLING_RATE_HZ",
    "SAMPLING_INTERVAL_S",
    "WAVEFORM_DURATION_S",
    "EXPECTED_SHAPE",
    "COMPONENT_ORDER",
    "COMPONENT_INDEX_MAP",
    "DEFAULT_EVENTS_METADATA",
    "DEFAULT_NOISE_METADATA",
    "DEFAULT_EVENTS_COUNTS_HDF5",
    "DEFAULT_NOISE_HDF5",
    # splitter.py exports
    "InstanceSplitter",
    "RANDOM_SEED",
    "DEFAULT_TRAIN_RATIO",
    "DEFAULT_VAL_RATIO",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_SPLITS_DIR",
    "MANIFEST_FILE",
]
