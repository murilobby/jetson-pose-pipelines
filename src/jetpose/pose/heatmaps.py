"""Keypoints a partir dos heatmaps do ViTPose (nvinfer secundário com output-tensor-meta=1).

Decodificação "simples" do mmpose/Transformers: máximo de cada mapa + 1/4 de pixel na direção do vizinho maior; a posição no mapa
volta para a caixa que o nvinfer recortou (já ampliada pelo parser do detector). udp=True usa a conta do UDP (escala por W − 1); qual das duas o
modelo usa depende do treino (o OKS em imagens anotadas decide).
"""
from __future__ import annotations

import numpy as np


def keypoints_de_heatmaps(hm: np.ndarray, caixa: tuple[float, float, float, float], udp: bool = False) -> np.ndarray:
    """hm: K×H×W; caixa: (esquerda, topo, largura, altura) em pixels do frame. -> K×3 [x, y, confiança = valor do máximo]."""
    k, h, w = hm.shape
    plano = hm.reshape(k, -1).astype(np.float32)
    idx = plano.argmax(axis=1)
    conf = plano[np.arange(k), idx]
    py, px = np.divmod(idx, w)
    x, y = px.astype(np.float32), py.astype(np.float32)
    for j in range(k):
        if 0 < px[j] < w - 1:
            x[j] += 0.25 * np.sign(hm[j, py[j], px[j] + 1] - hm[j, py[j], px[j] - 1])
        if 0 < py[j] < h - 1:
            y[j] += 0.25 * np.sign(hm[j, py[j] + 1, px[j]] - hm[j, py[j] - 1, px[j]])
    esq, topo, larg, alt = caixa
    sx, sy = (larg / (w - 1), alt / (h - 1)) if udp else (larg / w, alt / h)
    return np.stack([esq + x * sx, topo + y * sy, conf], axis=1).astype(np.float32)
