"""Confere engines TensorRT do RF-DETR contra o onnxruntime (CPU) em N imagens de uma pasta: diferença de confiança da
pessoa (classe 1) na melhor query e IoU da caixa. Só números; as imagens ficam na memória. Foi assim que achei a precisão
mista que acerta (scripts/engine_misto.py).
Uso (na Jetson): python scripts/confere_engine.py <modelo.onnx> <lado> <engine> [<engine> ...] --imagens <pasta> --n 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

def melhor(logits: np.ndarray, caixas: np.ndarray, classe: int = 1) -> tuple[float, np.ndarray]:
    """Confiança (sigmoide) e caixa (cx, cy, w, h) da query de maior confiança na classe."""
    p = 1.0 / (1.0 + np.exp(-logits[:, classe]))
    q = int(p.argmax())
    return float(p[q]), caixas[q]


def iou_cxcywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    i = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    u = a[2] * a[3] + b[2] * b[3] - i
    return float(i / u) if u > 0 else 0.0


def main() -> None:  # VALIDAR-JETSON
    import cv2
    import onnxruntime as ort
    import tensorrt as trt
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("lado", type=int, help="entrada quadrada do modelo (Nano 384, Small 512)")
    ap.add_argument("engines", nargs="+")
    ap.add_argument("--imagens", required=True, help="pasta com imagens .jpg (de preferência com pessoas)")
    ap.add_argument("--n", type=int, default=20, help="imagens usadas, espaçadas na pasta")
    a = ap.parse_args()
    raiz = Path(a.imagens).expanduser()
    imagens = sorted(p.name for p in raiz.glob("*.jpg"))
    imagens = imagens[:: max(1, len(imagens) // a.n)][: a.n]
    if not imagens:
        raise SystemExit(f"nenhuma imagem .jpg em {raiz}")

    def prepara(nome: str) -> np.ndarray:  # como o nvinfer: RGB, redimensiona sem manter proporção, /255
        rgb = cv2.cvtColor(cv2.imread(str(raiz / nome)), cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (a.lado, a.lado), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    entradas = [prepara(nome) for nome in imagens]
    sessao = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    ref = [melhor(*[o[0] for o in sessao.run(["logits", "pred_boxes"], {"pixel_values": x})]) for x in entradas]
    print(f"onnxruntime: {len(ref)} frames, confiança média {np.mean([c for c, _ in ref]):.3f}")
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    for caminho in a.engines:
        engine = runtime.deserialize_cuda_engine(Path(caminho).read_bytes())
        ctx = engine.create_execution_context()
        fluxo = torch.cuda.Stream()
        difs, ious = [], []
        for x, (c0, b0) in zip(entradas, ref):
            bufs = {}
            for i in range(engine.num_io_tensors):
                nome = engine.get_tensor_name(i)
                if engine.get_tensor_mode(nome) == trt.TensorIOMode.INPUT:
                    bufs[nome] = torch.from_numpy(x).cuda()
                else:
                    bufs[nome] = torch.empty(tuple(engine.get_tensor_shape(nome)), dtype=torch.float32, device="cuda")
                ctx.set_tensor_address(nome, bufs[nome].data_ptr())
            ctx.execute_async_v3(fluxo.cuda_stream)
            fluxo.synchronize()
            c1, b1 = melhor(bufs["logits"].cpu().numpy()[0], bufs["pred_boxes"].cpu().numpy()[0])
            difs.append(abs(c1 - c0))
            ious.append(iou_cxcywh(b0, b1))
        print(f"{Path(caminho).name:34s} |conf TRT − ORT| média {np.mean(difs):.3f} máx {np.max(difs):.3f} | "
              f"IoU da caixa TRT × ORT média {np.mean(ious):.3f} mín {np.min(ious):.3f}")


if __name__ == "__main__":
    main()
