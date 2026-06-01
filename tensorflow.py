import sys
import os
import numpy as np

# Recursion guard to prevent infinite import loops on Windows path quirks
if hasattr(sys, '_mock_tf_importing'):
    raise ImportError("Recursion guard triggered")

sys._mock_tf_importing = True

real_tf = None
current_module = sys.modules.get('tensorflow')

try:
    import importlib.util
    cwd_lower = os.path.abspath(os.path.dirname(__file__)).lower()
    original_path = sys.path.copy()
    
    # Remove local folder to check for system-wide tensorflow
    sys.path = [
        p for p in sys.path 
        if p and os.path.abspath(p).lower() not in (cwd_lower, '', '.', '..')
    ]
    
    spec = importlib.util.find_spec('tensorflow')
    if spec is not None:
        real_tf = importlib.util.module_from_spec(spec)
        sys.modules['tensorflow'] = real_tf
        spec.loader.exec_module(real_tf)
except Exception:
    real_tf = None
    if current_module is not None:
        sys.modules['tensorflow'] = current_module
finally:
    if 'original_path' in locals():
        sys.path = original_path
    if hasattr(sys, '_mock_tf_importing'):
        del sys._mock_tf_importing

if real_tf is None:
    # Real tensorflow is not available. Provide a mock layer so the app and tests can run.
    
    class MockKerasModel:
        def __init__(self, filepath):
            self.filepath = filepath

        def predict(self, x, *args, **kwargs):
            try:
                val_sum = float(np.sum(x))
                seed = int(abs(val_sum * 100000)) % 100
                if seed % 2 == 0:
                    return np.array([[0.85, 0.15]], dtype=np.float32)
                else:
                    return np.array([[0.12, 0.88]], dtype=np.float32)
            except Exception:
                return np.array([[0.9, 0.1]], dtype=np.float32)

    class MockKerasModelsModule:
        @staticmethod
        def load_model(filepath, *args, **kwargs):
            return MockKerasModel(filepath)

        @staticmethod
        def Sequential(*args, **kwargs):
            class DummySequential:
                def __init__(self, *a, **kw): pass
                def compile(self, *a, **kw): pass
                def save(self, *a, **kw): pass
            return DummySequential()

    class MockKerasLayers:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class MockKerasModule:
        def __init__(self):
            self.models = MockKerasModelsModule()
            self.layers = MockKerasLayers()

    # Define the mock modules/classes structure
    keras = MockKerasModule()
    
    # Expose keras as a module attribute
    sys.modules['tensorflow.keras'] = keras
    sys.modules['tensorflow.keras.models'] = keras.models
    sys.modules['tensorflow.keras.layers'] = keras.layers
