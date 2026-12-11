"""ONNX com entrada fixa e contas de formato dobradas, para o TensorRT 10.3 aceitar exports com forma dinâmica (RF-DETR do
onnx-community: "IScatterLayer cannot be used to compute a shape tensor").

Etapa onnx (precisa do pacote onnx): fixa as dimensões da entrada.
Etapa ort (onnxruntime): otimização básica do onnxruntime (dobra constantes com a forma já fixa) e salva o
grafo, só com operadores padrão do ONNX.
Uso: python -B scripts/onnx_entrada_fixa.py onnx <entrada.onnx> <saída.onnx> --forma 1,3,384,384
     python scripts/onnx_entrada_fixa.py ort <entrada.onnx> <saída.onnx>
"""
from __future__ import annotations

import argparse


def fixa_entrada(entrada: str, saida: str, forma: list[int]) -> None:
    import onnx

    m = onnx.load(entrada)
    ini = {i.name for i in m.graph.initializer}
    ents = [v for v in m.graph.input if v.name not in ini]
    if len(ents) != 1:
        raise SystemExit(f"esperada 1 entrada, achei {[v.name for v in ents]}")
    dims = ents[0].type.tensor_type.shape.dim
    if len(dims) != len(forma):
        raise SystemExit(f"entrada com {len(dims)} dimensões, forma pedida com {len(forma)}")
    for d, v in zip(dims, forma):
        d.ClearField("dim_param")
        d.dim_value = v
    onnx.save(m, saida)
    print(f"{ents[0].name}: {forma} -> {saida}")


def otimiza_ort(entrada: str, saida: str) -> None:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = saida
    s = ort.InferenceSession(entrada, so, providers=["CPUExecutionProvider"])
    print(f"entradas {[(v.name, v.shape) for v in s.get_inputs()]} saídas {[(v.name, v.shape) for v in s.get_outputs()]}"
          f" -> {saida}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapa", choices=("onnx", "ort"))
    ap.add_argument("entrada")
    ap.add_argument("saida")
    ap.add_argument("--forma", help="ex.: 1,3,384,384 (etapa onnx)")
    a = ap.parse_args()
    if a.etapa == "onnx":
        if not a.forma:
            raise SystemExit("--forma é obrigatória na etapa onnx")
        fixa_entrada(a.entrada, a.saida, [int(x) for x in a.forma.split(",")])
    else:
        otimiza_ort(a.entrada, a.saida)


if __name__ == "__main__":
    main()
