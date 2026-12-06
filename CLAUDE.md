# Deep-Live-Cam

Real-time (webcam) and offline (image/video) face swap. Inference runs on ONNX models through onnxruntime; face detection and embeddings come from insightface `buffalo_l`. It has a PySide6 GUI and a headless CLI.

## Commands

```bash
# Run
python run.py                                         # GUI
python run.py --execution-provider coreml             # or cuda | dml | openvino | rocm | cpu
python run.py -s face.jpg -t target.mp4 -o out.mp4    # headless (any of -s/-t/-o => no UI)
python run.py --frame-processor face_swapper face_enhancer ...

# Setup
./setup-macos.sh [--no-run]    # macOS: .venv, requirements, ffmpeg, core models; re-runnable
./make-macos-app.sh [destdir]  # thin ~/Applications/Deep-Live-Cam.app launcher (camera permission, logs to ~/Library/Logs/Deep-Live-Cam.log)
nix develop                    # or direnv (.envrc: `use flake path:.`): python314 + ffmpeg + uv, auto-syncs .venv

# Checks
.venv/bin/python -m unittest discover -s tests -q          # tests (unittest; pytest also works)
ruff check                                                 # CI pins ruff 0.15.7
python -m compileall -q run.py benchmark_pipeline.py modules tests  # CI compile check (Python 3.11)
python scripts/check_locales.py [--fix]                    # locales vs UI strings (CI)
mypy                                                       # uses mypy.ini; not run in CI
python benchmark_pipeline.py                               # per-stage timing on 200 webcam frames
```

Ruff only enforces `E701, E711, E712, F401, F541` (`pyproject.toml`). Mark intentional side-effect imports with `# noqa: F401`.

## Startup flow

1. `run.py` puts the repo root on PATH (for a bundled ffmpeg) and registers native libraries: NVIDIA, torch and OpenVINO DLL dirs on Windows, and the venv's `nvidia/*/lib/*.so` loaded `RTLD_GLOBAL` on Linux. This **must happen before onnxruntime or torch is imported**. It then calls `platform_info.print_banner()` and `core.run()`.
2. `modules/core.py:run()` calls `parse_args()` (which writes everything into `modules.globals`), then `pre_check()` (Python ≥3.9, ffmpeg on PATH), then each processor's `pre_check()`, then `limit_resources()`.
3. If `globals.headless` is set it calls `start()`; otherwise `ui.init(start, destroy, lang).mainloop()`.
4. `start()` calls `pre_start()` on every processor. Images then go through `process_image` sequentially. Videos go through `process_video_in_memory` (ffmpeg pipes), falling back to extracting frames → `process_video` → `create_video` → `restore_audio`.

## Module map

`modules/`
- `core.py`: CLI (`parse_args`), provider helpers, `limit_resources`/`release_resources`, `start`, `destroy`, `run`.
- `globals.py`: **all mutable app state** (paths, flags, providers, mouth-mask settings, `det_size`, `capture_resolution`, `fp_ui`, `dml_lock`, `IMAGE_EXTENSIONS`/`VIDEO_EXTENSIONS`). The CLI and UI write it; everything else reads it. Tests set globals directly.
- `ui.py`: PySide6 GUI (~1900 lines). API: `init(start, destroy, lang)`, `update_status(text)` (thread-safe via a Qt signal), `check_and_ignore_nsfw`, `save_switch_states`/`load_switch_states`.
- `face_analyser.py`: insightface wrapper: `get_face_analyser`, `get_one_face`, `get_many_faces`, `detect_*_fast`, face-map helpers (`get_unique_faces_from_target_image/video`, `simplify_maps`). Optimizes the detector for CoreML.
- `model_downloader.py`: downloads from Hugging Face `hacksider/deep-live-cam`, checks sizes against `MODEL_SIZES`. Functions: `ensure_model`, `ensure_any`, `ensure_insightface_pack`. TLS goes through certifi.
- `onnx_optimize.py`: `optimize_for_coreml(model_path, input_shape)` writes cached `*_coreml[_shape].onnx` copies next to the originals.
- `platform_info.py`: one-time detection: `HAS_CUDA_PROVIDER`, `HAS_COREML_PROVIDER`, `HAS_DML_PROVIDER`, `HAS_OPENVINO_PROVIDER`, `OPENVINO_PROVIDER_CONFIG` (`AUTO:GPU,NPU,CPU`), `camera_backends()`, `print_banner()`.
- `gpu_processing.py`: OpenCV CUDA `GpuMat` wrappers with CPU fallback.
- `utilities.py`: ffmpeg helpers (`extract_frames`, `create_video`, `restore_audio`, `detect_fps`), temp files, `normalize_output_path`, `is_image`/`is_video`.
- `video_capture.py`, `capturer.py`: camera capture (pygrabber on Windows) and reading frames from files.
- `virtual_camera.py`: sends live output to pyvirtualcam.
- `predicter.py`: NSFW filter (opennsfw2 on Keras 3; `jax` is the backend because TensorFlow has no 3.14 wheels). opennsfw2 is imported lazily; `check_and_ignore_nsfw` skips processing with a message if the filter can't load.
- `cluster_analysis.py`: k-means over face embeddings, used by `--map-faces`.
- `gettext.py` (`LanguageManager`), `paths.py` (`ROOT_DIR`, `MODELS_DIR`), `metadata.py` (name/version), `typing.py` (`Frame`, `Face`).
- `__init__.py`: Unicode-safe `cv2.imread`/`imwrite` patches.

`modules/processors/frame/`
- `core.py`: `FRAME_PROCESSORS_INTERFACE`, `ALLOWED_PROCESSORS`, `load_frame_processor_module`, `get_frame_processors_modules`, `set_frame_processors_modules_from_ui`, `multi_process_frame`, `process_video`, `process_video_in_memory`.
- `face_swapper.py` (~1800 lines): inswapper. `get_face_swapper` (per-provider session options, optional CUDA-graph session), `swap_face`, `_fast_paste_back`, `AsyncLiveSwapper`, Poisson blend, mouth mask, color transfer, interpolation.
- `face_enhancer.py`: GFPGAN through onnxruntime only (no torch/gfpgan package). Live API: `live_align`, `live_infer`, `live_paste`.
- `face_enhancer_gpen256.py`, `face_enhancer_gpen512.py`: thin wrappers binding a `_gpen.GpenEnhancer(size)`'s methods as module functions; ONNX helpers in `_onnx_enhancer.py`.
- `async_enhancer.py`: `AsyncLiveEnhancer`, which runs the enhancer off the preview thread.
- `face_masking.py`: the only copy of the swapper's masks (face mask, mouth mask cut-out/paste/visualization, color transfer).

## Frame processor contract

A processor is a module `modules.processors.frame.<name>` that is listed in `ALLOWED_PROCESSORS` and defines everything in `FRAME_PROCESSORS_INTERFACE`, plus a `NAME` constant (e.g. `"DLC.FACE-SWAPPER"`):

```python
pre_check() -> bool
pre_start() -> bool
process_frame(source_face, temp_frame, target_face=None)
process_image(source_path, target_path, output_path)
process_video(source_path, temp_frame_paths)
```

Existing processors also implement `process_frames`, `process_frame_v2` and `live_*` for the live path. To add one, do all of the following:
1. Create the module.
2. Add its name to `ALLOWED_PROCESSORS`.
3. Add it to the `--frame-processor` choices in `core.parse_args`.
4. If it is an enhancer, add it to the `fp_ui` loop in `parse_args` and to the UI toggles.

## Execution providers

- CLI names are onnxruntime provider names lowercased with `ExecutionProvider` stripped (`encode_/decode_execution_providers`). Decoding matches by **substring**.
- The default (`suggest_default_execution_provider`) is the first available of cuda > rocm > coreml > openvino > dml > cpu.
- Default threads: 1 for DML/ROCm/OpenVINO, 2 for CUDA, otherwise `max(4, min(cpus-2, 16))`.
- CoreML: models are rewritten and cached by `optimize_for_coreml`. DirectML: calls are serialized with `globals.dml_lock`. OpenVINO: uses `OPENVINO_PROVIDER_CONFIG`.
- `run-cuda.bat` and `run-directml.bat` are one-line Windows launchers. Note that `*.bat` is gitignored.

## Models & data

- `models/` (`MODELS_DIR`): `inswapper_128_fp16.onnx` (or `inswapper_128.onnx`), `gfpgan-1024.onnx`, `GPEN-BFR-256.onnx`, `GPEN-BFR-512.onnx`, plus generated `*_coreml*.onnx`. They are downloaded on first use from `https://huggingface.co/hacksider/deep-live-cam/resolve/main/<file>` (see `models/instructions.txt`). Gitignored.
- insightface `buffalo_l` lives in `~/.insightface/models/buffalo_l/`, not in `models/`.
- `locales/<code>.json`: flat `{"English UI string": "translation"}`. English has no file. Selected with `-l/--lang`.
- `switch_states.json`: persisted UI toggles, written to the **current working directory**. Gitignored.

## Gotchas

- Python: the README says 3.11–3.14 (3.14 recommended), but ruff targets py310, CI compiles on 3.11, and `pre_check` accepts ≥3.9.
- onnxruntime is pinned per platform in `requirements.txt`: 1.28.0 on macOS arm64, 1.23.0 on macOS Intel, `onnxruntime-gpu==1.26.0` elsewhere. The README's DML/CoreML/OpenVINO instructions are older (1.21.0). **Never install `onnxruntime-silicon`**; `setup-macos.sh` removes it.
- torch and tensorflow are optional; `core.py` imports them inside a try block.
- UI strings: after adding or changing a translatable string (`_()`, `update_status`/`set_status` literals, `make(...)` switch labels), run `python scripts/check_locales.py --fix`. f-strings are not translatable.
- Tests that stub `sys.modules` must restore it (`patch.dict(sys.modules)`), or later tests import the stubs.
- `--max-memory` defaults to 4 GB on macOS and 16 GB elsewhere.
- On macOS the camera permission belongs to the `.app` bundle (or the terminal that launches it). `tests/test_mac_camera_order.py` covers camera ordering.
- `.gitignore` excludes `*.onnx`, `/models`, `*.png`, `*.mp4`, `*.bat`, `switch_states.json` and `/.claude`.
