"""PyTorch compatibility helpers (PyTorch 2.6+ weights_only=True default)."""

from contextlib import contextmanager
import inspect
import threading
import torch


_TORCH_LOAD_LOCK = threading.RLock()
_SAFE_GLOBALS_REGISTERED = False


def register_xtts_safe_globals() -> None:
    """Register XTTS config classes with torch.serialization.add_safe_globals when available."""
    global _SAFE_GLOBALS_REGISTERED
    if _SAFE_GLOBALS_REGISTERED:
        return

    add_safe_globals = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
    if not callable(add_safe_globals):
        _SAFE_GLOBALS_REGISTERED = True
        return

    candidates = []
    imports = (
        ("TTS.tts.configs.xtts_config", "XttsConfig"),
        ("TTS.tts.models.xtts", "XttsAudioConfig"),
        ("TTS.tts.models.xtts", "XttsArgs"),
        ("TTS.config.shared_configs", "BaseDatasetConfig"),
    )
    for module_name, attr_name in imports:
        try:
            module = __import__(module_name, fromlist=[attr_name])
            obj = getattr(module, attr_name, None)
            if obj is not None:
                candidates.append(obj)
        except Exception:
            continue

    if candidates:
        try:
            add_safe_globals(candidates)
        except Exception:
            pass

    _SAFE_GLOBALS_REGISTERED = True


def _torch_load_supports_weights_only(load_fn) -> bool:
    try:
        sig = inspect.signature(load_fn)
    except (TypeError, ValueError):
        return False
    return "weights_only" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


@contextmanager
def torch_load_weights_only_false():
    """Temporarily default torch.load(..., weights_only=False) for legacy XTTS checkpoints.

    PyTorch 2.6 changed the default of ``torch.load`` from ``weights_only=False`` to
    ``weights_only=True``, which breaks loading Coqui XTTS checkpoints in older and
    custom checkpoint layouts. This context manager registers XTTS safe globals and
    defaults ``weights_only=False`` only when the caller did not pass it explicitly.
    """
    register_xtts_safe_globals()
    with _TORCH_LOAD_LOCK:
        original_load = torch.load
        supports_weights_only = _torch_load_supports_weights_only(original_load)

        if not supports_weights_only:
            yield
            return

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            yield
        finally:
            torch.load = original_load
