"""OKS (COCO) e erro em pixels de keypoints previstos contra o gabarito (17 pontos, ordem COCO).

Área do OKS = área da caixa dos pontos anotados com v>0 (o gabarito não tem segmentação, que é o
que o COCO usa). Imagem sem detecção conta OKS 0 e erro NaN.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from jetpose.bench.timing import resumo_serie

N_KP = 17
SIGMAS_COCO = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                        1.07, 1.07, .87, .87, .89, .89]) / 10.0
NOMES_KP = ("nariz", "olho_esq", "olho_dir", "orelha_esq", "orelha_dir", "ombro_esq", "ombro_dir",
            "cotovelo_esq", "cotovelo_dir", "punho_esq", "punho_dir", "quadril_esq", "quadril_dir",
            "joelho_esq", "joelho_dir", "tornozelo_esq", "tornozelo_dir")
LIMIARES_OKS = (0.5, 0.75)
_EPS = np.spacing(1)


def area_gt(gt: np.ndarray) -> float:
    """Área da caixa dos pontos com v>0; NaN se não houver ponto anotado."""
    m = gt[:, 2] > 0
    if not m.any():
        return math.nan
    x, y = gt[m, 0], gt[m, 1]
    return float((x.max() - x.min()) * (y.max() - y.min()))


def erros_px(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.hypot(pred[:, 0] - gt[:, 0], pred[:, 1] - gt[:, 1])


def oks(gt: np.ndarray, pred: np.ndarray, area: float, mascara: np.ndarray | None = None) -> float:
    """OKS do COCO (cocoeval: e = d² / (2σ)² / (área + eps) / 2) sobre os pontos com v>0 e na máscara.
    NaN se nenhum ponto entra na conta ou a área é inválida."""
    m = gt[:, 2] > 0 if mascara is None else (gt[:, 2] > 0) & mascara
    if not m.any() or not area > 0:
        return math.nan
    d2 = (pred[:, 0] - gt[:, 0]) ** 2 + (pred[:, 1] - gt[:, 1]) ** 2
    e = d2 / (2 * SIGMAS_COCO) ** 2 / (area + _EPS) / 2
    return float(np.mean(np.exp(-e[m])))


def melhor_deteccao(gt: np.ndarray, preds: np.ndarray, area: float) -> tuple[int | None, float]:
    """Índice da detecção com maior OKS (v>0) e esse OKS; (None, 0) se não houver detecção."""
    if len(preds) == 0:
        return None, 0.0
    valores = [oks(gt, p, area) for p in preds]
    i = int(np.nanargmax(valores)) if not all(math.isnan(v) for v in valores) else 0
    return i, valores[i]


def avalia_imagem(gt: np.ndarray, preds: np.ndarray, confs: Sequence[float],
                  base: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Linha da imagem (OKS com v>0 e só v=2, da mesma detecção) e linhas por keypoint.
    `base` = campos de identificação copiados para todas as linhas."""
    area = area_gt(gt)
    i, oks_todos = melhor_deteccao(gt, preds, area)
    img = {**base, "n_det": len(preds), "area_gt": area, "oks_todos": oks_todos,
           "oks_v2": 0.0 if i is None else oks(gt, preds[i], area, gt[:, 2] == 2),
           "conf_det": math.nan if i is None else float(confs[i])}
    if i is None:
        pred = np.full((N_KP, 3), np.nan)
        erros = np.full(N_KP, np.nan)
    else:
        pred = np.asarray(preds[i], dtype=np.float64)
        erros = erros_px(gt, pred)
    escala = math.sqrt(area) if area > 0 else math.nan
    kps = [{**base, "kp": k, "nome": NOMES_KP[k], "v": int(gt[k, 2]), "gt_x": float(gt[k, 0]),
            "gt_y": float(gt[k, 1]), "pred_x": float(pred[k, 0]), "pred_y": float(pred[k, 1]),
            "conf_kp": float(pred[k, 2]), "erro_px": float(erros[k]),
            "erro_norm": float(erros[k]) / escala}
           for k in range(N_KP) if gt[k, 2] > 0]
    return img, kps


LIMIARES_AP = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def oks_deteccoes(gt: np.ndarray, preds: np.ndarray, confs: Sequence[float], area: float) -> list[tuple[float, float]]:
    """(confiança, OKS) de todas as detecções da imagem, para o AP."""
    return [(float(c), oks(gt, np.asarray(p, dtype=np.float64), area)) for p, c in zip(preds, confs)]


def ap_coco(deteccoes: Iterable[tuple[Any, float, float]], n_gt: int, max_det: int = 20) -> dict[str, Any]:
    """AP de keypoints como o COCOeval, com um gabarito por imagem: detecções (imagem, confiança, OKS); em cada imagem,
    por confiança decrescente (até max_det), a primeira com OKS ≥ limiar casa com o gabarito e as outras são falsos
    positivos; precisão interpolada em 101 pontos de recall; média nos limiares 0,50:0,05:0,95. n_gt = imagens com
    ponto anotado (as sem ponto são ignoradas, como no COCOeval)."""
    por_img: dict[Any, list[tuple[float, float]]] = defaultdict(list)
    for img, conf, valor in deteccoes:
        por_img[img].append((conf, valor))
    dets = []
    for img, ds in por_img.items():
        for conf, valor in sorted(ds, key=lambda x: -x[0])[:max_det]:
            dets.append((img, conf, valor))
    dets.sort(key=lambda x: -x[1])  # estável, como o mergesort do COCOeval
    recalls = np.linspace(0, 1, 101)
    por_limiar = {}
    for lim in LIMIARES_AP:
        casada: set[Any] = set()
        tp = np.zeros(len(dets))
        for k, (img, _conf, valor) in enumerate(dets):
            if img not in casada and not math.isnan(valor) and valor >= lim:
                casada.add(img)
                tp[k] = 1
        if n_gt == 0 or not len(dets):
            por_limiar[lim] = math.nan if n_gt == 0 else 0.0
            continue
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec, prec = ctp / n_gt, ctp / (ctp + cfp)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, recalls, side="left")
        por_limiar[lim] = float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))
    validos = [v for v in por_limiar.values() if not math.isnan(v)]
    return {"ap": sum(validos) / len(validos) if validos else math.nan, "ap50": por_limiar[0.5],
            "ap75": por_limiar[0.75], "por_limiar": {str(k): v for k, v in por_limiar.items()},
            "n_gt": n_gt, "n_det": len(dets)}


def _agrupa(linhas: Iterable[dict[str, Any]], chaves: Sequence[str]) -> dict[tuple, list[dict[str, Any]]]:
    grupos: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for linha in linhas:
        grupos[tuple(linha[c] for c in chaves)].append(linha)
    return grupos


def _resumo_oks(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    todos = [x["oks_todos"] for x in linhas]
    validos = [v for v in todos if not math.isnan(v)]
    saida = {"n_imagens": len(linhas), "sem_deteccao": sum(x["n_det"] == 0 for x in linhas),
             "mais_de_uma_deteccao": sum(x["n_det"] > 1 for x in linhas),
             "oks_todos": resumo_serie(todos), "oks_v2": resumo_serie(x["oks_v2"] for x in linhas)}
    for lim in LIMIARES_OKS:
        saida[f"frac_oks_{lim}"] = sum(v >= lim for v in validos) / len(validos) if validos else math.nan
    return saida


def diferencas_entre_condicoes(kps: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    """Distância em pixels entre as previsões das condições a e b no mesmo (vídeo, frame, kp) e a
    diferença de erro (b − a). Só pontos detectados nas duas."""
    pa = {(x["video"], x["frame"], x["kp"]): x for x in kps if x["condicao"] == a}
    dist, derro = [], []
    for x in kps:
        y = pa.get((x["video"], x["frame"], x["kp"])) if x["condicao"] == b else None
        if y is None or math.isnan(x["pred_x"]) or math.isnan(y["pred_x"]):
            continue
        dist.append(math.hypot(x["pred_x"] - y["pred_x"], x["pred_y"] - y["pred_y"]))
        derro.append(x["erro_px"] - y["erro_px"])
    return {"a": a, "b": b, "dist_px": resumo_serie(dist), "dif_erro_px": resumo_serie(derro)}


def resume(imgs: list[dict[str, Any]], kps: list[dict[str, Any]],
           pares: Sequence[tuple[str, str]] = ()) -> dict[str, Any]:
    """Resumo por condição; por condição × v; por condição × v × keypoint; por condição × sujeito;
    e diferenças entre os pares de condições."""
    por_cond = {c: _resumo_oks(g) for (c,), g in _agrupa(imgs, ["condicao"]).items()}
    erro_v = [{"condicao": c, "v": v, "erro_px": resumo_serie(x["erro_px"] for x in g),
               "erro_norm": resumo_serie(x["erro_norm"] for x in g)}
              for (c, v), g in sorted(_agrupa(kps, ["condicao", "v"]).items())]
    erro_kp = [{"condicao": c, "v": v, "kp": k, "nome": NOMES_KP[k],
                "erro_px": resumo_serie(x["erro_px"] for x in g),
                "erro_norm": resumo_serie(x["erro_norm"] for x in g)}
               for (c, v, k), g in sorted(_agrupa(kps, ["condicao", "v", "kp"]).items())]
    por_sujeito = [{"condicao": c, "sujeito": s, **_resumo_oks(g)}
                   for (c, s), g in sorted(_agrupa(imgs, ["condicao", "sujeito"]).items())]
    return {"por_condicao": por_cond, "erro_por_v": erro_v, "erro_por_keypoint": erro_kp,
            "por_sujeito": por_sujeito, "pares": [diferencas_entre_condicoes(kps, a, b) for a, b in pares]}


def pares_padrao(modelos: Sequence[str], decods: Sequence[str]) -> list[tuple[str, str]]:
    """Modelos comparados dentro de cada decodificação e decodificações dentro de cada modelo."""
    pares = [(f"{a}_{d}", f"{b}_{d}") for d in decods for a, b in itertools.combinations(modelos, 2)]
    pares += [(f"{m}_{a}", f"{m}_{b}") for m in modelos for a, b in itertools.combinations(decods, 2)]
    return pares
