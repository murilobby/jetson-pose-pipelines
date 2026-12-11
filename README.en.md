# Real-time pose estimation on the NVIDIA Jetson Orin Nano

[![CI](https://github.com/murilobby/jetson-pose-pipelines/actions/workflows/ci.yml/badge.svg)](https://github.com/murilobby/jetson-pose-pipelines/actions/workflows/ci.yml)

[Versão em português](README.md)

A comparison of video pipelines for real-time pose estimation on an NVIDIA Jetson Orin Nano (8 GB, JetPack 6.2.1, 25 W mode) with a USB camera. I measured FPS, latency from capture, CPU, GPU, power and memory for five paths, from OpenCV with PyTorch to DeepStream. Then I measured how many cameras fit on one Jetson and how much each detector costs in TensorRT.

This is the public part of the code from my undergraduate research project (PIBIC, UFRN), built for a video monitoring system. The project's data and the models trained by the lab are not here. The measurements below use public models, a Logitech C270 webcam, and recordings that are either empty or show me in front of the camera.

Code comments and identifiers are in Portuguese.

## Results at a glance

- **Camera at 30 FPS (1280×720 MJPEG, YOLO11n-pose):** DeepStream delivers keypoints 55 ms after capture (p50), using 0.28 CPU cores and 6.0 W for the whole board. The starting point, OpenCV with the model in PyTorch, took 215 ms, used almost a full core and topped out at 20.9 FPS.
- **Maximum throughput (recorded file, fixed clocks):** DeepStream 184 FPS, GStreamer with hardware decoding 103, GStreamer on the CPU 89, OpenCV with TensorRT 63, starting point 25.5.
- **Multiple cameras:** with batch 1, DeepStream processes about 180 FPS in total, which is 6 cameras at 30 FPS; with batch 4, 250 FPS. Each camera at 30 FPS costs 1.3 to 1.6 W above idle (4.6 W). With 7 cameras at batch 1 the queue grows and latency goes above 2 s.
- **TensorRT:** pure FP16 RF-DETR gives wrong output on TensorRT 10.3. Keeping only the DINOv2 backbone in FP32, RF-DETR Nano runs in 8.9 ms, half the FP32 time, with the same output as onnxruntime.
- **DeepStream parser:** I wrote the C++ `nvinfer` parser for DETR-family detectors exported from Hugging Face (RT-DETR, RT-DETRv2, D-FINE and RF-DETR). It outputs the box already enlarged for ViTPose, which runs as a secondary `nvinfer`.

## Pipelines compared

| Name | MJPEG capture and decoding | Resizing | Inference |
|---|---|---|---|
| `opencv_pt` (starting point) | `cv2.VideoCapture`, CPU | CPU (Ultralytics) | YOLO11n-pose `.pt`, PyTorch FP32 |
| `opencv_engine` | `cv2.VideoCapture`, CPU | CPU (Ultralytics) | TensorRT FP16 `.engine` |
| `gst_cpu` | GStreamer `jpegdec` | `videoscale` to 640×360, CPU | FP16 `.engine` |
| `gst_hw` | GStreamer `nvv4l2decoder mjpeg=1` (hardware) | `nvvidconv` to 640×360, hardware | FP16 `.engine` |
| `deepstream` | NVIDIA decoder → `nvstreammux` | hardware | `nvinfer` (TensorRT FP16) inside the pipeline |

In DeepStream, Python only reads the metadata: the capture PTS and the keypoints come out through `ctypes`, without `pyds`.

## Results

All measurements were taken on the Orin Nano in 25 W mode, with 3 interleaved runs per configuration; the tables show the median. Power is for the whole board (tegrastats `VDD_IN`). The CSVs are in [resultados/](resultados/).

### Camera at 30 FPS

C270 at MJPEG 1280×720, 30 FPS, with me facing the camera, 30 s per run, automatic clocks. Latency runs from the frame's capture timestamp (V4L2) until the keypoints reach Python.

| Pipeline | FPS | Latency p50 / p95 (ms) | CPU (cores) | Power | mJ per frame | System RAM |
|---|---|---|---|---|---|---|
| `deepstream` | 29.8 | 55 / 59 | 0.28 | 6.0 W | 202 | 2.9 GB |
| `gst_hw` | 29.8 | 65 / 69 | 0.62 | 6.2 W | 209 | 3.3 GB |
| `opencv_engine` | 29.9 | 70 / 116 | 0.71 | 6.3 W | 211 | 3.3 GB |
| `gst_cpu` | 29.8 | 79 / 83 | 1.12 | 6.3 W | 211 | 3.3 GB |
| `opencv_pt` | 20.9 | 216 / 231 | 0.98 | 6.9 W | 332 | 3.4 GB |

- OpenCV keeps 4 frames in its queue by default, so its latency depends on how many are waiting there: p95 ranged from 88 to 148 ms across runs. With `CAP_PROP_BUFFERSIZE=1`, latency drops, but OpenCV then grabs 1 frame out of every 2 and runs at 14.8 FPS.
- At 30 FPS the GPU stays at its minimum clock (306 MHz) in every pipeline: the load is low and the governor does not raise the clock.

### Maximum throughput

The same file for every pipeline: 1800 MJPEG 1280×720 frames recorded from the C270 (empty scene), read as fast as possible after 30 warm-up frames. Clocks fixed with `jetson_clocks` (GPU at 918 MHz).

| Pipeline | FPS | CPU (cores) | GPU | Power | mJ per frame |
|---|---|---|---|---|---|
| `deepstream` | 184.3 | 0.99 | 94% | 15.0 W | 82 |
| `gst_hw` | 102.9 | 1.04 | 51% | 11.9 W | 115 |
| `gst_cpu` | 88.7 | 1.72 | 46% | 11.5 W | 130 |
| `opencv_engine` | 62.5 | 1.02 | 32% | 10.1 W | 161 |
| `opencv_pt` | 25.5 | 1.04 | 24% | 9.4 W | 369 |

With automatic clocks, only DeepStream loads the GPU enough for the governor to raise the clock (183.7 FPS). The GStreamer pipelines stay at 306 MHz and stop at 45 FPS.

### Multiple cameras with DeepStream

The same file is fed to N sources of a single pipeline running YOLO11n-pose ([scripts/deepstream_fontes.py](scripts/deepstream_fontes.py)). For capacity, the sources run as fast as possible. For load, each source is limited to 30 FPS for 180 s, and latency runs from frame release to the `appsink`, so camera exposure and USB are not included.

| Sources | `nvinfer` batch | Capacity (total FPS) | Power, each source at 30 FPS | Above idle, per source | p50 latency at 30 FPS |
|---|---|---|---|---|---|
| 1 | 1 | 183 | 6.0 W | 1.37 W | 23 ms |
| 2 | 1 | 178 | 7.2 W | 1.28 W | 33 ms |
| 2 | 2 | 217 | 7.3 W | 1.34 W | 32 ms |
| 4 | 1 | 179 | 10.9 W | 1.57 W | 39 ms |
| 4 | 4 | 250 | 11.7 W | 1.78 W | 40 ms |
| 7 | 1 | — | 15.2 W | 1.51 W | 2227 ms (cannot sustain 30 FPS) |

A larger batch raises capacity, but at 30 FPS each camera uses slightly more energy.

### Model-only time (`trtexec`)

Batch-1 engines, median GPU Compute Time with `--warmUp=2000 --duration=15 --avgRuns=100`.

| Model | Input | Precision | ms | Correct output |
|---|---|---|---|---|
| YOLO11n-pose | 640×640 | FP16 | 4.8 | yes |
| D-FINE-N | 640×640 | FP16 | 7.3 | yes |
| D-FINE-S | 640×640 | FP16 | 12.4 | yes |
| RT-DETRv2-S | 640×640 | FP16 | 16.9 | yes |
| RF-DETR Nano | 384×384 | FP16 | 7.6 | **no** |
| RF-DETR Nano | 384×384 | FP32 | 18.0 | yes |
| RF-DETR Nano | 384×384 | mixed (FP32 backbone) | 8.9 | yes |
| RF-DETR Small | 512×512 | FP32 | 33.3 | yes |
| RF-DETR Small | 512×512 | mixed (FP32 backbone) | 15.1 | yes |

"Correct output" compares the engine with onnxruntime on the CPU on 20 images ([scripts/confere_engine.py](scripts/confere_engine.py)). In pure FP16 the person's mean confidence differs by 0.62 and the box barely overlaps the reference (mean IoU 0.07). In mixed precision the figures are 0.002 and 0.999.

## Problems I ran into

- **`jpegparse` rewrites the timestamp.** In GStreamer 1.20 it replaces the PTS with the nominal frame rate, which shifted latency by 1 to 2.4 s. I removed it from every pipeline; `nvv4l2decoder mjpeg=1` works without it.
- **`nvstreammux` also replaces the PTS** with the time each buffer reaches the mux. The capture PTS is still in `NvDsFrameMeta.buf_pts`. I read it and the keypoints through `ctypes`. The field offsets were measured with [tools/diag_offsets_nvds.c](tools/diag_offsets_nvds.c) and are pinned in the tests.
- **DeepStream dropped people cut off by the frame edge.** Without `crop-objects-to-roi-boundary=1`, the DeepStream 7.1 `nvinfer` drops, instead of clipping, any object whose box goes past the bottom of the frame. With the body cut off by the edge, the person disappeared in almost every frame.
- **`nvjpegdec` spent 130 ms per frame** in kernel time with `v4l2src` in automatic `io-mode` (dmabuf). With `io-mode=mmap` it took 2.5 ms.
- **The C270's auto exposure lowers the frame rate.** In the dark with `exposure_auto_priority=1` it drops to 15 FPS; with 0 it stays at 29.8. The scripts set the control through ioctl before opening the camera and restore it at the end.
- **The DeepStream 7.1 container does not run on JetPack 6.2.1** on the Orin Nano, because it requires a newer driver. I installed the `.deb` package instead. On JetPack 6.2, `nvvideoconvert` also needs `copy-hw=2`.
- **Destroying a pipeline that contains `nvtracker` hangs Python.** The script keeps a reference to every pipeline and exits through `os._exit`.

## Layout

```
src/jetpose/         capture (OpenCV, GStreamer, DeepStream, appsrc), measurement (timing, tegrastats, environment), OKS/AP, ViTPose heatmaps
src/deepstream/      C++ nvinfer parser for DETR detectors (built with make on the Jetson)
scripts/             one script per measurement: camera or file pipelines, multiple sources, trtexec, TensorRT engines
configs/             YAML for each pipeline and capture; nvinfer configs
resultados/          summary CSVs of the measurements above
tools/               C programs that measure DeepStream metadata field offsets
tests/               pytest (runs without a Jetson, GPU or camera)
```

## How to run

You need a Jetson with JetPack 6.2.1, DeepStream 7.1 (`.deb` package), and Python 3.10 with PyGObject, `numpy<2`, `pyyaml`, `ultralytics` and JetPack's `tensorrt`. Models go in `modelos/` and recordings in `dados/`; both are kept out of git.

```bash
# YOLO11n-pose FP16 engine for the OpenCV and GStreamer pipelines (creates modelos/yolo11n-pose.engine)
yolo export model=modelos/yolo11n-pose.pt format=engine half=True

# one camera pipeline for 30 s (output in resultados/<name>_<date>/)
python scripts/roda_pipeline.py --config configs/pipelines/gst_hw.yaml

# maximum throughput: record 60 s from the camera without re-encoding, then run the pipeline on the file
python scripts/grava_camera.py --config configs/captura/c270_60s.yaml
python scripts/roda_pipeline.py --config configs/pipelines/gst_hw.yaml --arquivo dados/<file>.mkv

# DeepStream with 4 sources
python scripts/deepstream_fontes.py --config configs/deepstream/fontes_yolo11n_pose.yaml --modo capacidade --fontes 4

# DETR parser and model-only timing
make -C src/deepstream/rtdetr
bash scripts/trtexec_detectores.sh

# RF-DETR: fixed input, mixed-precision engine and check against onnxruntime
python scripts/onnx_entrada_fixa.py onnx modelos/rfdetr_nano_original.onnx modelos/rfdetr_nano_fixo.onnx --forma 1,3,384,384
python scripts/onnx_entrada_fixa.py ort modelos/rfdetr_nano_fixo.onnx modelos/rfdetr_nano.onnx
python scripts/engine_misto.py modelos/rfdetr_nano.onnx --saida modelos/rfdetr_nano_misto.engine --fp32-nome '^/backbone'
python scripts/confere_engine.py modelos/rfdetr_nano.onnx 384 modelos/rfdetr_nano_misto.engine --imagens <folder with .jpg>
```

YOLO11n-pose in DeepStream uses the parser from [DeepStream-Yolo-Pose](https://github.com/marcoslucianops/DeepStream-Yolo-Pose); the ONNX comes from that repository's `utils/export_yolo11_pose.py`, and `nvinfer` builds the engine on the first run. The configs are in `configs/deepstream/config_infer_yolo11n_pose*.txt`; the batch 2, 4 and 8 engines come from [scripts/engines_lote.sh](scripts/engines_lote.sh).

## Tests

The tests cover pipeline construction, metadata reading through `ctypes`, tegrastats parsing, timing and energy summaries, COCO-style OKS and AP, heatmap decoding, and the C++ parser, compiled against a minimal header. They run without a Jetson, GPU or camera, and GitHub Actions runs them on every push.

```bash
pip install numpy==1.26.4 pyyaml==6.0.3 pytest==9.2.0 ruff==0.17.6
ruff check .
python -m pytest
```

## Limitations

- One camera (C270), one scene and one power mode (25 W), with 3 runs per configuration.
- DeepStream uses the engine it built itself from the DeepStream-Yolo-Pose ONNX; the other pipelines use the engine exported by Ultralytics. `trtexec` shows the two within 1% of each other (4.78 and 4.83 ms), so the throughput difference comes from the pipeline.
- Resizing is different in each pipeline, and that is part of what is being compared. DeepStream resizes in hardware. In GStreamer, the pipeline scales to 640×360 and Ultralytics finishes the job. In OpenCV, it all happens on the CPU.
- Pose accuracy for each pipeline was measured on the project's data, which is not public, so it is not included here.

## License

The code is licensed under AGPL-3.0 because the pipelines use Ultralytics YOLO, which is distributed under that license. The models mentioned have their own licenses (the onnx-community DETR detectors are Apache 2.0) and are not redistributed here. DeepStream, TensorRT and CUDA belong to NVIDIA.
