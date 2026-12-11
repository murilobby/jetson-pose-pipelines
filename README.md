# Pose em tempo real na NVIDIA Jetson Orin Nano

[![CI](https://github.com/murilobby/jetson-pose-pipelines/actions/workflows/ci.yml/badge.svg)](https://github.com/murilobby/jetson-pose-pipelines/actions/workflows/ci.yml)

[English version](README.en.md)

Comparação de pipelines de vídeo para estimativa de pose em tempo real numa NVIDIA Jetson Orin Nano (8 GB, JetPack 6.2.1, modo 25 W), com uma câmera USB. Medi FPS, latência desde a captura, CPU, GPU, potência e memória de cinco caminhos, do OpenCV com PyTorch ao DeepStream, e depois quantas câmeras cabem numa Jetson e quanto custa cada detector em TensorRT.

É a parte pública do código da minha iniciação científica (PIBIC, UFRN), feita para um sistema de monitoramento por vídeo. Os dados do projeto e os modelos treinados pelo laboratório não estão aqui: as medições abaixo usam modelos públicos, uma webcam Logitech C270 e gravações sem pessoas ou comigo na frente da câmera.

## Resultados em resumo

- **Câmera a 30 FPS (1280×720 MJPEG, YOLO11n-pose):** o DeepStream entrega os keypoints 55 ms depois da captura (p50), com 0,28 núcleo de CPU e 6,0 W na placa inteira. O ponto de partida, OpenCV com o modelo em PyTorch, levava 215 ms, usava quase um núcleo e não passava de 20,9 FPS.
- **Vazão máxima (arquivo gravado, clock fixo):** DeepStream 184 FPS, GStreamer com decodificação em hardware 103, GStreamer na CPU 89, OpenCV com TensorRT 63 e o ponto de partida 25,5.
- **Várias câmeras:** em lote 1 o DeepStream processa cerca de 180 FPS no total, ou seja, 6 câmeras a 30 FPS; em lote 4, 250 FPS. Cada câmera a 30 FPS custa de 1,3 a 1,6 W acima do repouso (4,6 W). Com 7 câmeras em lote 1 a fila cresce e a latência passa de 2 s.
- **TensorRT:** o RF-DETR em FP16 puro dá saída errada no TensorRT 10.3. Mantendo só o backbone DINOv2 em FP32, o RF-DETR Nano roda em 8,9 ms, metade do FP32, com a mesma saída do onnxruntime.
- **Parser para o DeepStream:** escrevi em C++ o parser do `nvinfer` para detectores da família DETR exportados do Hugging Face (RT-DETR, RT-DETRv2, D-FINE e RF-DETR), com a caixa já ampliada para o ViTPose rodar como `nvinfer` secundário.

## Pipelines comparados

| Nome | Captura e decodificação do MJPEG | Redimensionamento | Inferência |
|---|---|---|---|
| `opencv_pt` (ponto de partida) | `cv2.VideoCapture`, na CPU | CPU (Ultralytics) | YOLO11n-pose `.pt`, PyTorch FP32 |
| `opencv_engine` | `cv2.VideoCapture`, na CPU | CPU (Ultralytics) | `.engine` TensorRT FP16 |
| `gst_cpu` | GStreamer `jpegdec` | `videoscale` para 640×360, CPU | `.engine` FP16 |
| `gst_hw` | GStreamer `nvv4l2decoder mjpeg=1` (hardware) | `nvvidconv` para 640×360, hardware | `.engine` FP16 |
| `deepstream` | decodificador NVIDIA → `nvstreammux` | hardware | `nvinfer` (TensorRT FP16) dentro do pipeline |

No DeepStream, o Python só lê os metadados: o PTS da captura e os keypoints saem por `ctypes`, sem o `pyds`.

## Resultados

Todas as medições são da Orin Nano em 25 W, com 3 execuções intercaladas por configuração (a tabela mostra a mediana). A potência é a da placa inteira (`VDD_IN` do tegrastats). Os CSVs estão em [resultados/](resultados/).

### Câmera a 30 FPS

C270 em MJPEG 1280×720 a 30 FPS, comigo de frente para a câmera, 30 s por execução, clock automático. A latência vai do timestamp do frame na captura (V4L2) até os keypoints chegarem ao Python.

| Pipeline | FPS | Latência p50 / p95 (ms) | CPU (núcleos) | Potência | mJ por frame | RAM do sistema |
|---|---|---|---|---|---|---|
| `deepstream` | 29,8 | 55 / 59 | 0,28 | 6,0 W | 202 | 2,9 GB |
| `gst_hw` | 29,8 | 65 / 69 | 0,62 | 6,2 W | 209 | 3,3 GB |
| `opencv_engine` | 29,9 | 70 / 116 | 0,71 | 6,3 W | 211 | 3,3 GB |
| `gst_cpu` | 29,8 | 79 / 83 | 1,12 | 6,3 W | 211 | 3,3 GB |
| `opencv_pt` | 20,9 | 216 / 231 | 0,98 | 6,9 W | 332 | 3,4 GB |

- O OpenCV guarda 4 frames na fila por padrão, e a latência depende de quantos estão parados ali: o p95 variou de 88 a 148 ms entre execuções. Com `CAP_PROP_BUFFERSIZE=1` a latência cai, mas o OpenCV passa a pegar 1 frame a cada 2 e o FPS vai para 14,8.
- A 30 FPS a GPU fica no clock mínimo (306 MHz) em todos: a carga é baixa e o governador não sobe o clock.

### Vazão máxima

O mesmo arquivo para todos: 1800 frames MJPEG 1280×720 gravados da C270, cena vazia, lidos o mais rápido possível depois de 30 frames de aquecimento. Clocks fixos com `jetson_clocks` (GPU a 918 MHz).

| Pipeline | FPS | CPU (núcleos) | GPU | Potência | mJ por frame |
|---|---|---|---|---|---|
| `deepstream` | 184,3 | 0,99 | 94% | 15,0 W | 82 |
| `gst_hw` | 102,9 | 1,04 | 51% | 11,9 W | 115 |
| `gst_cpu` | 88,7 | 1,72 | 46% | 11,5 W | 130 |
| `opencv_engine` | 62,5 | 1,02 | 32% | 10,1 W | 161 |
| `opencv_pt` | 25,5 | 1,04 | 24% | 9,4 W | 369 |

Com o clock automático, só o DeepStream carrega a GPU o bastante para o governador subir o clock (183,7 FPS); os pipelines com GStreamer ficam em 306 MHz e param em 45 FPS.

### Várias câmeras no DeepStream

O mesmo arquivo em N fontes de um único pipeline com YOLO11n-pose ([scripts/deepstream_fontes.py](scripts/deepstream_fontes.py)). Na capacidade, as fontes rodam o mais rápido possível; na carga, cada fonte é limitada a 30 FPS por 180 s, e a latência vai da liberação do frame até o `appsink` (sem a exposição e o USB da câmera).

| Fontes | Lote do `nvinfer` | Capacidade (FPS total) | Potência, cada fonte a 30 FPS | Acima do repouso, por fonte | Latência p50 a 30 FPS |
|---|---|---|---|---|---|
| 1 | 1 | 183 | 6,0 W | 1,37 W | 23 ms |
| 2 | 1 | 178 | 7,2 W | 1,28 W | 33 ms |
| 2 | 2 | 217 | 7,3 W | 1,34 W | 32 ms |
| 4 | 1 | 179 | 10,9 W | 1,57 W | 39 ms |
| 4 | 4 | 250 | 11,7 W | 1,78 W | 40 ms |
| 7 | 1 | — | 15,2 W | 1,51 W | 2227 ms (não sustenta 30 FPS) |

O lote maior aumenta a capacidade, mas a 30 FPS gasta um pouco mais de energia por câmera.

### Tempo só do modelo (`trtexec`)

Engine de lote 1, mediana do GPU Compute Time com `--warmUp=2000 --duration=15 --avgRuns=100`.

| Modelo | Entrada | Precisão | ms | Saída correta |
|---|---|---|---|---|
| YOLO11n-pose | 640×640 | FP16 | 4,8 | sim |
| D-FINE-N | 640×640 | FP16 | 7,3 | sim |
| D-FINE-S | 640×640 | FP16 | 12,4 | sim |
| RT-DETRv2-S | 640×640 | FP16 | 16,9 | sim |
| RF-DETR Nano | 384×384 | FP16 | 7,6 | **não** |
| RF-DETR Nano | 384×384 | FP32 | 18,0 | sim |
| RF-DETR Nano | 384×384 | mista (backbone em FP32) | 8,9 | sim |
| RF-DETR Small | 512×512 | FP32 | 33,3 | sim |
| RF-DETR Small | 512×512 | mista (backbone em FP32) | 15,1 | sim |

"Saída correta" compara o engine com o onnxruntime na CPU em 20 imagens ([scripts/confere_engine.py](scripts/confere_engine.py)): no FP16 puro a confiança média da pessoa difere em 0,62 e a caixa quase não se sobrepõe à de referência (IoU médio de 0,07); na precisão mista, 0,002 e 0,999.

## Problemas que encontrei no caminho

- **O `jpegparse` regrava o timestamp.** No GStreamer 1.20 ele troca o PTS pelo FPS nominal, e a latência saía deslocada de 1 a 2,4 s. Tirei o elemento de todos os pipelines; o `nvv4l2decoder mjpeg=1` funciona sem ele.
- **O `nvstreammux` também troca o PTS,** pela hora de chegada ao mux. O PTS da captura continua em `NvDsFrameMeta.buf_pts`. Leio esse campo e os keypoints por `ctypes`, com as posições dos campos medidas por [tools/diag_offsets_nvds.c](tools/diag_offsets_nvds.c) e travadas nos testes.
- **O DeepStream descartava pessoas cortadas pela borda.** Sem `crop-objects-to-roi-boundary=1`, o `nvinfer` do DeepStream 7.1 descarta, em vez de cortar, o objeto cuja caixa passa da borda de baixo do frame. Com o corpo cortado pela borda, a pessoa sumia em quase todos os frames.
- **O `nvjpegdec` gastava 130 ms por frame** em tempo de kernel com o `v4l2src` em `io-mode` automático (dmabuf). Com `io-mode=mmap`, 2,5 ms.
- **A exposição automática da C270 derruba o FPS.** Com a câmera no escuro e `exposure_auto_priority=1`, ela cai para 15 FPS; com 0, fica em 29,8. Os scripts fixam o controle por ioctl antes de abrir a câmera e o restauram no fim.
- **O container do DeepStream 7.1 não roda no JetPack 6.2.1** da Orin Nano (exige um driver mais novo). Instalei pelo pacote `.deb`; no JetPack 6.2 o `nvvideoconvert` também precisa de `copy-hw=2`.
- **Destruir um pipeline com `nvtracker` trava o Python.** O script guarda a referência dos pipelines e sai por `os._exit`.

## Estrutura

```
src/jetpose/         captura (OpenCV, GStreamer, DeepStream, appsrc), medição (tempos, tegrastats, ambiente), OKS/AP, heatmaps do ViTPose
src/deepstream/      parser C++ do nvinfer para detectores DETR (make na Jetson)
scripts/             um script por medição: pipelines com câmera ou arquivo, várias fontes, trtexec, engines TensorRT
configs/             YAML de cada pipeline e captura; configs do nvinfer
resultados/          CSVs de resumo das medições acima
tools/               programas C que medem a posição dos campos dos metadados do DeepStream
tests/               pytest (roda sem Jetson, GPU ou câmera)
```

## Como rodar

Na Jetson, com JetPack 6.2.1, DeepStream 7.1 (pacote `.deb`), Python 3.10 com PyGObject, `numpy<2`, `pyyaml`, `ultralytics` e o `tensorrt` do JetPack. Os modelos ficam em `modelos/` e as gravações em `dados/`, fora do git.

```bash
# engine FP16 do YOLO11n-pose para os pipelines com OpenCV e GStreamer (gera modelos/yolo11n-pose.engine)
yolo export model=modelos/yolo11n-pose.pt format=engine half=True

# um pipeline com a câmera por 30 s (saída em resultados/<nome>_<data>/)
python scripts/roda_pipeline.py --config configs/pipelines/gst_hw.yaml

# vazão máxima: grava 60 s da câmera sem recodificar e roda o pipeline no arquivo
python scripts/grava_camera.py --config configs/captura/c270_60s.yaml
python scripts/roda_pipeline.py --config configs/pipelines/gst_hw.yaml --arquivo dados/<arquivo>.mkv

# DeepStream com 4 fontes
python scripts/deepstream_fontes.py --config configs/deepstream/fontes_yolo11n_pose.yaml --modo capacidade --fontes 4

# parser dos detectores DETR e tempo só do modelo
make -C src/deepstream/rtdetr
bash scripts/trtexec_detectores.sh

# RF-DETR: entrada fixa, engine em precisão mista e conferência com o onnxruntime
python scripts/onnx_entrada_fixa.py onnx modelos/rfdetr_nano_original.onnx modelos/rfdetr_nano_fixo.onnx --forma 1,3,384,384
python scripts/onnx_entrada_fixa.py ort modelos/rfdetr_nano_fixo.onnx modelos/rfdetr_nano.onnx
python scripts/engine_misto.py modelos/rfdetr_nano.onnx --saida modelos/rfdetr_nano_misto.engine --fp32-nome '^/backbone'
python scripts/confere_engine.py modelos/rfdetr_nano.onnx 384 modelos/rfdetr_nano_misto.engine --imagens <pasta com .jpg>
```

O YOLO11n-pose no DeepStream usa o parser do [DeepStream-Yolo-Pose](https://github.com/marcoslucianops/DeepStream-Yolo-Pose); o ONNX sai do `utils/export_yolo11_pose.py` desse repositório e o `nvinfer` gera o engine na primeira execução. As configs estão em `configs/deepstream/config_infer_yolo11n_pose*.txt`, e as de lote 2, 4 e 8 saem do [scripts/engines_lote.sh](scripts/engines_lote.sh).

## Testes

Os testes cobrem a montagem dos pipelines, a leitura dos metadados por `ctypes`, a conversão do tegrastats, os resumos de tempo e energia, o OKS e o AP como no COCO, a decodificação dos heatmaps e o parser C++, compilado com um cabeçalho mínimo. Rodam sem Jetson, GPU ou câmera, e o GitHub Actions os executa a cada envio.

```bash
pip install numpy==1.26.4 pyyaml==6.0.3 pytest==9.2.0 ruff==0.17.6
ruff check .
python -m pytest
```

## Limitações

- Uma câmera (C270), uma cena e um modo de energia (25 W), com 3 execuções por configuração.
- O DeepStream usa o engine que ele mesmo gerou do ONNX do DeepStream-Yolo-Pose; os outros pipelines usam o engine exportado pelo Ultralytics. O `trtexec` mostra os dois a 1% um do outro (4,78 e 4,83 ms), então a diferença de vazão vem do pipeline.
- O redimensionamento é diferente em cada pipeline, e é isso que se compara: no DeepStream ele acontece no hardware; no GStreamer o pipeline reduz para 640×360 e o Ultralytics completa; no OpenCV é todo na CPU.
- A precisão da pose de cada pipeline foi medida com dados do projeto, que não são públicos, por isso não está aqui.

## Licença

O código está sob a AGPL-3.0, porque os pipelines usam o Ultralytics YOLO, distribuído sob essa licença. Os modelos citados têm licenças próprias (os detectores DETR do onnx-community são Apache 2.0) e não são redistribuídos aqui. DeepStream, TensorRT e CUDA são da NVIDIA.
