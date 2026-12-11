"""Engine TensorRT em FP16 com algumas camadas forçadas em FP32 (precisão mista). Feito para o RF-DETR, cujo engine FP16 puro dá
resultado errado no TensorRT 10.3 e o FP32 é lento.

--listar: conta as camadas por tipo e por bloco (os 2 primeiros níveis do nome, ex.: /backbone/0) para escolher o que forçar.
--fp32-nome: expressões regulares sobre o nome da camada; --fp32-tipo: tipos do TensorRT (ex.: NORMALIZATION SOFTMAX REDUCE).
Uso (na Jetson): python scripts/engine_misto.py <modelo.onnx> --listar
                 python scripts/engine_misto.py <modelo.onnx> --saida <x.engine> --fp32-nome '^/backbone' --fp32-tipo NORMALIZATION
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence


def bloco(nome: str, niveis: int = 2) -> str:
    partes = [p for p in nome.split("/") if p]
    return "/" + "/".join(partes[:niveis]) if partes else nome


def escolhe(camadas: Iterable[tuple[str, str]], regex: Sequence[str], tipos: Sequence[str]) -> list[str]:
    """Nomes das camadas (nome, tipo) que vão para FP32: nome casa com alguma regex ou o tipo está na lista."""
    pads = [re.compile(r) for r in regex]
    tipos_ = {t.upper() for t in tipos}
    return [n for n, t in camadas if t.upper() in tipos_ or any(p.search(n) for p in pads)]


def main() -> None:  # VALIDAR-JETSON
    import tensorrt as trt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--saida")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--fp32-nome", nargs="*", default=[])
    ap.add_argument("--fp32-tipo", nargs="*", default=[])
    ap.add_argument("--memoria-mb", type=int, default=2048, help="limite do workspace do build")
    a = ap.parse_args()
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    rede = builder.create_network(0)
    parser = trt.OnnxParser(rede, log)
    with open(a.onnx, "rb") as f:
        if not parser.parse(f.read()):
            sys.exit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    camadas = [(rede.get_layer(i).name, str(rede.get_layer(i).type).split(".")[-1]) for i in range(rede.num_layers)]
    if a.listar:
        print(f"{len(camadas)} camadas")
        print("por tipo:", dict(Counter(t for _, t in camadas).most_common()))
        print("por bloco:", dict(Counter(bloco(n) for n, _ in camadas).most_common(40)))
        return
    if not a.saida:
        sys.exit("--saida é obrigatória para gerar o engine")
    fp32 = set(escolhe(camadas, a.fp32_nome, a.fp32_tipo))
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, a.memoria_mb << 20)
    flutuantes = (trt.float32, trt.float16)
    forcadas = 0
    for i in range(rede.num_layers):
        c = rede.get_layer(i)
        # constantes e camadas com saída inteira (índices, formas) não aceitam precisão float
        if c.name not in fp32 or c.type == trt.LayerType.CONSTANT or \
                any(c.get_output(k).dtype not in flutuantes for k in range(c.num_outputs)):
            continue
        c.precision = trt.float32
        for k in range(c.num_outputs):
            c.set_output_type(k, trt.float32)
        forcadas += 1
    print(f"{forcadas} de {len(camadas)} camadas em FP32 ({len(fp32)} escolhidas; constantes e saídas inteiras ficam)", flush=True)
    t0 = time.monotonic()
    plano = builder.build_serialized_network(rede, cfg)
    if plano is None:
        sys.exit("o build falhou")
    with open(a.saida, "wb") as f:
        f.write(plano)
    print(f"engine: {a.saida} ({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
