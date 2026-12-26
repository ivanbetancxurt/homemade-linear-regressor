import sys
from ctypes import c_double, c_int, c_size_t, cdll, Structure, POINTER
from pathlib import Path
import numpy as np

class Model(Structure):
    _fields_ = [
        ("weights", POINTER(c_double)),
        ("bias", c_double),
        ("epochs", c_int),
        ("learning_rate", c_double),
        ("means", POINTER(c_double)),
        ("stds", POINTER(c_double)),
        ("n_features", c_size_t)
    ]

def _load_library():
    platform = sys.platform
    path = f"{Path(__file__).parent}/liblinreg"

    if platform not in ("darwin", "linux"):
        raise RuntimeError(f"Platform {platform} is unsupported.")

    try:
        lib = cdll.LoadLibrary(f"{path}.dylib" if platform == "darwin" else f"{path}.so")
    except OSError as e:
        raise OSError("Could not find liblinreg. Did you run 'make'?") from e

    _set_api(lib)
    return lib

def _set_api(lib):
    model_p = POINTER(Model)

    # LR_CREATE
    lib.lr_create.restype = model_p

    # LR_DESTROY
    lib.lr_destroy.restype = None
    lib.lr_destroy.argtypes = [model_p]

    # LR_FREE
    lib.lr_free.restype = None
    lib.lr_free.argtypes = [POINTER(c_double)]

    # LR_FIT
    lib.lr_fit.restype = c_int
    lib.lr_fit.argtypes = [model_p, POINTER(c_double), c_size_t, POINTER(c_double), c_size_t]

    # LR_PREDICT
    lib.lr_predict.restype = POINTER(c_double)
    lib.lr_predict.argtypes = [model_p, POINTER(c_double), c_size_t]

_lib = _load_library()

class LinearRegression:
    def __init__(self):
        self._model = _lib.lr_create();

        if not self._model:
            raise MemoryError("Failed to allocate memory for the model.")

    def _validate_features(self, features):
        np_features = np.ascontiguousarray(features, dtype=np.double)
        if np_features.ndim == 1:
            np_features = np_features.reshape(-1, 1)
        elif np_features.ndim > 2:
            raise ValueError("Features must be array-like with 1 or 2 dimensions.")

        return np_features

    def _validate_training_data(self, features, targets):
        np_features = self._validate_features(features)
        np_targets = np.ascontiguousarray(targets, dtype=np.double)

        if np_targets.ndim != 1:
            raise ValueError("Targets must be array-like with 1 dimension.")

        if np_features.shape[0] != len(np_targets):
            raise ValueError(f"Features has {np_features.shape[0]} rows but targets have {len(np_targets)} entries.")

        return np_features, np_targets

    def fit(self, features, targets):
        np_features, np_targets = self._validate_training_data(features, targets)

        c_features = np_features.ctypes.data_as(POINTER(c_double))
        c_targets = np_targets.ctypes.data_as(POINTER(c_double))

        res = _lib.lr_fit(self._model, c_features, np_features.shape[1], c_targets, len(np_targets))
        
        if res == -1:
            raise RuntimeError("lr_fit failed. See details in stderr.")
        
        return self

    def predict(self, X):
        if not self._model.contents.weights:
            raise RuntimeError("Model must be trained before inference.")

        np_X = self._validate_features(X)
        if np_X.shape[1] != self._model.contents.n_features:
            raise ValueError(f"Data has {np_X.shape[1]} features but the model was trained on {self._model.contents.n_features} features.")

        n_samples = np_X.shape[0]
        c_X = np_X.ctypes.data_as(POINTER(c_double))
        
        preds = _lib.lr_predict(self._model, c_X, n_samples)

        if not preds:
            raise RuntimeError("lr_predict failed. See details in stderr.")

        np_preds = np.array(preds[:n_samples])
        _lib.lr_free(preds)

        return np_preds

    @property
    def weights(self):
        weights_ptr = self._model.contents.weights
        if not weights_ptr:
            return None

        n = self._model.contents.n_features

        weights = np.array(weights_ptr[:n])        
        stds = np.array(self._model.contents.stds[:n])

        return weights / stds

    @property
    def bias(self):
        weights_ptr = self._model.contents.weights
        if not weights_ptr:
            return None

        n = self._model.contents.n_features

        weights = np.array(weights_ptr[:n])        
        means = np.array(self._model.contents.means[:n])
        stds = np.array(self._model.contents.stds[:n])

        return float(self._model.contents.bias - np.sum((weights * means) / stds))

    @property
    def epochs(self):
        return self._model.contents.epochs

    @epochs.setter
    def epochs(self, epochs):
        self._model.contents.epochs = epochs

    @property
    def learning_rate(self):
        return self._model.contents.learning_rate

    @learning_rate.setter
    def learning_rate(self, learning_rate):
        self._model.contents.learning_rate = learning_rate

    def __del__(self):
        if getattr(self, "_model", None):
            _lib.lr_destroy(self._model)
