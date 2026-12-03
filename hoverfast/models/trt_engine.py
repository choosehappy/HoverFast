#!/usr/bin/env python3
"""TensorRT engine lifecycle for HoverFast.

This module owns every TensorRT-specific concern so that the rest of the
pipeline never crashes when the compiled engine is missing or was built for a
different machine:

* :func:`tensorrt_available` probes whether ``torch_tensorrt`` + the TensorRT
  runtime can be imported.
* :func:`load_eager_model` builds the plain PyTorch network from a
  ``.safetensors``/``.pth`` checkpoint. This is the portable fallback that works
  on any machine.
* :func:`load_engine` loads a compiled ``.ts`` engine.
* :func:`build_engine` compiles an engine for the *current* GPU and is exposed
  through the ``HoverFast build`` sub-command.
* :func:`resolve_model` is the single entry point used by inference: it prefers
  the compiled engine, and degrades gracefully to eager PyTorch with an explicit
  message telling the user how to build a compatible engine.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import sys
import warnings
from collections.abc import Iterator
from importlib.util import find_spec
from typing import Any

import torch

#: Default file name of the compiled TensorRT engine (matches historical name).
DEFAULT_ENGINE_NAME = "unet_trt.ts"

DEFAULT_MIN_BATCH = 1
DEFAULT_OPT_BATCH = 7
DEFAULT_MAX_BATCH = 16
DEFAULT_WORKSPACE_BYTES = 8 << 30

#: Model tensor shape expected by the exported graph (N, C, H, W).
_INPUT_CHANNELS = 3
_INPUT_SIZE = 1024


#: Messages that TensorRT / PyTorch print on every run but that need no action for
#: HoverFast, keyed by the logger that emits them. Only these exact messages are dropped;
#: anything else those loggers report still comes through.
_EXPECTED_LOG_MESSAGES = {
    # Triton is removed from the Docker images; HoverFast does not use it.
    "torch.utils.flop_counter": ("triton not found",),
    # PyTorch 2.14 deprecations that torch_tensorrt 2.14 still calls internally.
    "torch._opaque_base": ("is deprecated",),
    "torch._library.opaque_object": ("is deprecated",),
    # modelopt is only needed to compile INT8/FP8-quantized models; HoverFast compiles FP16.
    "torch_tensorrt.dynamo.conversion.aten_ops_converters": ("Please install modelopt",),
    # torch.export always records a minimum batch of 1 as 2 ("0/1 specialization");
    # torch_tensorrt itself calls it "not a user error", and a batch of 1 still runs.
    "torch_tensorrt.dynamo._compiler": ("0/1 specialization",),
}

#: (category, message regex) of Python warnings with no action for HoverFast.
_EXPECTED_WARNINGS = (
    # Only applies to TensorRT-RTX builds; HoverFast uses regular TensorRT.
    (UserWarning, r"RuntimeSettings is only honored on TRT-RTX builds"),
)


class _DropMessages(logging.Filter):
    def __init__(self, fragments: tuple[str, ...]) -> None:
        super().__init__()
        self.fragments = fragments

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(fragment in message for fragment in self.fragments)


def _filter_expected_library_messages() -> None:
    """Install the filters for :data:`_EXPECTED_LOG_MESSAGES` and :data:`_EXPECTED_WARNINGS` (idempotent)."""
    for name, fragments in _EXPECTED_LOG_MESSAGES.items():
        logger = logging.getLogger(name)
        if not any(isinstance(f, _DropMessages) for f in logger.filters):
            logger.addFilter(_DropMessages(fragments))
    for category, message in _EXPECTED_WARNINGS:
        warnings.filterwarnings("ignore", message=message, category=category)


@contextlib.contextmanager
def _output_to_devnull() -> Iterator[None]:
    """Silence everything written to stdout and stderr, including from C++, inside the block."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, saved_fd in zip((1, 2), saved):
            os.dup2(saved_fd, fd)
            os.close(saved_fd)


def _import_torch_tensorrt() -> Any:
    """Import ``torch_tensorrt`` without TensorRT's import-time noise.

    Importing ``torch_tensorrt`` loads ``tensorrt.plugin``, which prints "Functionality provided
    through tensorrt.plugin module is experimental" (to stdout, through TensorRT's logger) and,
    when its bytecode is not precompiled, nine ``SyntaxWarning``s about ``'\\s'`` in TensorRT's
    own docstrings. That one module is pre-imported with its output muted; import errors are
    still raised normally by the ``torch_tensorrt`` import that follows.
    """
    _filter_expected_library_messages()
    if "tensorrt.plugin" not in sys.modules:
        with _output_to_devnull(), warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            # torch_tensorrt's own import below reports any real problem
            with contextlib.suppress(Exception):
                import tensorrt.plugin  # noqa: F401
    import torch_tensorrt

    return torch_tensorrt


def tensorrt_available() -> bool:
    """Return ``True`` when ``torch_tensorrt`` and TensorRT can be imported."""
    if find_spec("torch_tensorrt") is None or find_spec("tensorrt") is None:
        return False
    try:
        _import_torch_tensorrt()
    except Exception:
        return False
    return True


def _config_from_safetensors(model_path: str) -> dict[str, Any]:
    """Read the HoverFast constructor config stored in safetensors metadata."""
    from safetensors import safe_open

    with safe_open(model_path, framework="pt") as f:
        metadata = f.metadata() or {}
    if "config" not in metadata:
        raise ValueError(f"No 'config' metadata found in {model_path!r}.")
    config: dict[str, Any] = json.loads(metadata["config"])
    return config


def load_eager_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """Load HoverFast as a plain PyTorch module (no TensorRT required).

    Supports both the modern ``.safetensors`` checkpoints and legacy ``.pth``
    training checkpoints that embed a ``model_dict`` plus the model config.
    """
    from .hoverfast import HoverFast

    if model_path.endswith(".safetensors"):
        import safetensors.torch

        config = _config_from_safetensors(model_path)
        model = HoverFast(**config).to(device, memory_format=torch.channels_last)  # type: ignore[call-overload]
        safetensors.torch.load_model(model, model_path)
    else:
        try:
            state = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older torch without weights_only
            state = torch.load(model_path, map_location="cpu")
        if not isinstance(state, dict) or "model_dict" not in state:
            raise ValueError(
                f"Unsupported checkpoint format in {model_path!r}; expected a training "
                "checkpoint containing 'model_dict' or a .safetensors file."
            )
        config_keys = ("n_classes", "in_channels", "padding", "depth", "wf", "up_mode", "batch_norm", "conv_block")
        config = {key: state[key] for key in config_keys if key in state}
        model = HoverFast(**config).to(device, memory_format=torch.channels_last)  # type: ignore[call-overload]
        model.load_state_dict(state["model_dict"])

    return model.half().eval()  # type: ignore[no-any-return]


def load_engine(engine_path: str) -> Any:
    """Load a compiled TensorRT torchscript engine.

    Raises whatever the underlying loader raises (``OSError`` for missing
    shared libraries, ``RuntimeError`` for an engine built on another machine)
    so :func:`resolve_model` can decide how to recover.
    """
    import ctypes

    from .wsi_model import _find_tensorrt_libs

    _filter_expected_library_messages()
    nvinfer_path, trt_runtime_path = _find_tensorrt_libs()
    ctypes.CDLL(nvinfer_path, mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(trt_runtime_path)  # type: ignore[no-untyped-call]
    # Engines are TorchScript files; PyTorch 2.14 flags torch.jit as deprecated but still supports it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.load` is deprecated", category=FutureWarning)
        return torch.jit.load(engine_path)  # type: ignore[no-untyped-call]


def _compile_dynamic_engine(
    model: torch.nn.Module,
    device: torch.device,
    min_batch: int,
    opt_batch: int,
    max_batch: int,
    workspace_bytes: int,
) -> tuple[Any, torch.Tensor]:
    """Export ``model`` and compile it with a dynamic batch dimension.

    Returns the compiled engine together with the example input used for the
    export (required when serialising the engine).
    """
    torch_tensorrt = _import_torch_tensorrt()

    batch = torch.export.Dim("batch", min=min_batch, max=max_batch)
    example_input = torch.randn(
        opt_batch, _INPUT_CHANNELS, _INPUT_SIZE, _INPUT_SIZE, device=device, dtype=torch.float16
    )
    exp_program = torch.export.export(model, (example_input,), dynamic_shapes={"x": {0: batch}})

    trt_model = torch_tensorrt.dynamo.compile(
        exp_program,
        inputs=[
            torch_tensorrt.Input(
                min_shape=(min_batch, _INPUT_CHANNELS, _INPUT_SIZE, _INPUT_SIZE),
                opt_shape=(opt_batch, _INPUT_CHANNELS, _INPUT_SIZE, _INPUT_SIZE),
                max_shape=(max_batch, _INPUT_CHANNELS, _INPUT_SIZE, _INPUT_SIZE),
                dtype=torch.half,
            )
        ],
        enabled_precisions={torch.half},
        optimization_level=5,
        workspace_size=workspace_bytes,
        use_python_runtime=False,
    )
    return trt_model, example_input


def build_engine(
    model_path: str,
    engine_path: str | None = None,
    device: torch.device | None = None,
    min_batch: int = DEFAULT_MIN_BATCH,
    opt_batch: int = DEFAULT_OPT_BATCH,
    max_batch: int = DEFAULT_MAX_BATCH,
    workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
) -> str:
    """Compile a TensorRT engine for the current GPU and save it to disk.

    Returns the path of the written engine. Requires ``torch_tensorrt``.

    TensorRT must pick a convolution tactic for the *largest* dynamic profile.
    On GPUs with limited VRAM the tactic for a large ``max_batch`` can exceed
    the available memory, causing ``compile`` to abort with an obscure
    "Could not find any implementation" internal error. When that happens the
    maximum batch size is halved and compilation is retried, so the command
    still produces a usable engine instead of failing outright.
    """
    if not tensorrt_available():
        raise RuntimeError(
            "TensorRT is not available. Install it first, e.g. "
            "`pip install tensorrt torch-tensorrt` in an environment matching your "
            "PyTorch/CUDA build, then re-run `HoverFast build`."
        )

    engine_path = engine_path or DEFAULT_ENGINE_NAME
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if opt_batch > max_batch:
        raise ValueError(f"opt_batch ({opt_batch}) must not exceed max_batch ({max_batch}).")

    torch_tensorrt = _import_torch_tensorrt()

    model = load_eager_model(model_path, device)

    effective_max = max_batch
    while True:
        try:
            trt_model, example_input = _compile_dynamic_engine(
                model, device, min_batch, opt_batch, effective_max, workspace_bytes
            )
            break
        except Exception as exc:  # noqa: BLE001 - retry with a smaller profile
            if effective_max <= opt_batch:
                raise RuntimeError(
                    f"Failed to compile a TensorRT engine (min={min_batch}, "
                    f"opt={opt_batch}, max={effective_max}). Last error: {exc}"
                ) from exc
            effective_max = max(opt_batch, effective_max // 2)
            print(
                f"[HoverFast] TensorRT compilation failed for max_batch={effective_max * 2}; "
                f"retrying with max_batch={effective_max}."
            )
            torch.cuda.empty_cache()

    # Saving as TorchScript goes through torch.jit.trace/save, which PyTorch 2.14 flags as
    # deprecated (still supported; moving to the torch.export format is a separate change).
    # Freeing the compiled engine prints the C++ notice "RuntimeCacheHandle::serialize() invoked
    # on a non-RTX build" (a TensorRT-RTX only feature), so it is freed here, while
    # torch_tensorrt's logging is limited to errors, rather than later by the garbage collector.
    with warnings.catch_warnings(), torch_tensorrt.logging.errors():
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.\w+` is deprecated", category=FutureWarning)
        torch_tensorrt.save(trt_model, engine_path, inputs=[example_input], output_format="torchscript")
        del trt_model
        gc.collect()
    del example_input
    torch.cuda.empty_cache()
    return engine_path


def _build_hint(model_path: str, engine_path: str) -> str:
    return (
        f"To build an engine for this machine run:\n    HoverFast build -m {model_path} -o {engine_path}\n"
        f"Then point inference at it with `-e {engine_path}`."
    )


def resolve_model(
    model_path: str,
    device: torch.device,
    engine_path: str | None = None,
    allow_eager_fallback: bool = True,
) -> Any:
    """Return a runnable model, preferring the compiled TensorRT engine.

    ``engine_path`` defaults to :data:`DEFAULT_ENGINE_NAME` (``unet_trt.ts`` in
    the current working directory) when not given.

    Resolution order:

    1. If a compiled engine exists and loads, it is returned.
    2. If it exists but cannot be loaded (e.g. built for another GPU / driver /
       TensorRT version), a clear message is printed and, when
       ``allow_eager_fallback`` is set, eager PyTorch is used instead.
    3. If no engine exists, a build hint is printed and eager PyTorch is used.

    ``allow_eager_fallback=False`` turns the mismatch into a ``RuntimeError``
    so callers can enforce TensorRT explicitly.
    """
    engine_path = engine_path or DEFAULT_ENGINE_NAME

    if os.path.exists(engine_path):
        try:
            model = load_engine(engine_path)
            print(f"[HoverFast] Loaded TensorRT engine: {engine_path}")
            return model
        except Exception as exc:  # noqa: BLE001 - any loader failure means "incompatible"
            message = (
                f"[HoverFast] TensorRT engine {engine_path!r} could not be loaded on this "
                f"machine ({type(exc).__name__}: {exc}). It was probably compiled on a "
                f"different GPU/driver/TensorRT version."
            )
            if not allow_eager_fallback:
                raise RuntimeError(f"{message}\n{_build_hint(model_path, engine_path)}") from exc
            print(message)
            print(f"[HoverFast] Falling back to eager PyTorch (slower). {_build_hint(model_path, engine_path)}")
    elif not allow_eager_fallback:
        raise RuntimeError(f"No TensorRT engine found at {engine_path!r}.\n{_build_hint(model_path, engine_path)}")
    else:
        print(
            f"[HoverFast] No compiled TensorRT engine at {engine_path!r}; using eager PyTorch "
            f"(slower).\n{_build_hint(model_path, engine_path)}"
        )

    return load_eager_model(model_path, device)


def build_main(args: Any) -> None:
    """Entry point for the ``HoverFast build`` sub-command."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not tensorrt_available():
        raise SystemExit(
            "TensorRT is not available in this environment. Install `tensorrt` and "
            "`torch-tensorrt` matching your PyTorch/CUDA build before running `HoverFast build`."
        )
    print(f"[HoverFast] Compiling TensorRT engine for device: {device}")
    engine_path = build_engine(
        model_path=args.model_path,
        engine_path=args.engine_path,
        device=device,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
        workspace_bytes=args.workspace_gb << 30,
    )
    print(f"[HoverFast] Engine written to: {engine_path}")
