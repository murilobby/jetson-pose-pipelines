"""Texto de config do nvinfer (sem GStreamer): troca de limiar para testes."""
from __future__ import annotations

import re
from pathlib import Path


def troca_limiar(texto: str, limiar: float) -> str:
    """Config do nvinfer com outro pre-cluster-threshold (exige exatamente uma linha)."""
    texto, n = re.subn(r"^pre-cluster-threshold=.*$", f"pre-cluster-threshold={limiar}", texto, flags=re.MULTILINE)
    if n != 1:
        raise ValueError(f"esperava 1 linha pre-cluster-threshold, achei {n}")
    return texto


def copia_com_limiar(config_infer: str | Path, pasta: Path, limiar: float) -> Path:
    """Copia a config do nvinfer para a pasta da execução com outro limiar; os caminhos dentro dela são absolutos."""
    origem = Path(config_infer).expanduser()
    derivada = pasta / f"limiar_{origem.name}"
    derivada.write_text(troca_limiar(origem.read_text(encoding="utf-8"), limiar), encoding="utf-8")
    return derivada
