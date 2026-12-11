import json
import math
from pathlib import Path

import numpy as np
import pytest

from jetpose.eval import oks

RAIZ = Path(__file__).resolve().parents[1]


def _gt(v=2):
    """17 pontos numa grade 40 × 40 px dentro de uma caixa 100 × 160 (área 16000)."""
    xy = np.array([[100 + 25 * (k % 5), 100 + 40 * (k // 5)] for k in range(17)], dtype=float)
    xy[16] = [200, 260]
    return np.column_stack([xy, np.full(17, v, float)])


def test_area_e_oks_perfeito():
    gt = _gt()
    assert oks.area_gt(gt) == 100 * 160
    assert oks.oks(gt, gt, oks.area_gt(gt)) == pytest.approx(1.0)
    assert math.isnan(oks.area_gt(_gt(v=0)))
    assert math.isnan(oks.oks(_gt(v=0), gt, 1.0))


def test_oks_valor_conhecido_e_mascaras():
    gt = _gt()
    area = oks.area_gt(gt)
    pred = gt.copy()
    pred[0, 0] += 10  # nariz 10 px para a direita
    e = 100 / (2 * 0.026) ** 2 / area / 2
    assert oks.oks(gt, pred, area) == pytest.approx((16 + math.exp(-e)) / 17)
    gt[0, 2] = 1  # nariz oculto: entra em v>0, sai de v=2
    assert oks.oks(gt, pred, area, gt[:, 2] == 2) == pytest.approx(1.0)
    gt[0, 2] = 0  # fora da imagem: sai de tudo
    assert oks.oks(gt, pred, area) == pytest.approx(1.0)
    assert oks.erros_px(gt, pred)[0] == pytest.approx(10.0)


def test_melhor_deteccao_e_avalia_imagem():
    gt = _gt()
    gt[3, 2] = 1
    gt[4, 2] = 0
    longe = gt.copy()
    longe[:, :2] += 50
    perto = gt.copy()
    perto[:, 0] += 2
    preds = np.stack([longe, perto])
    preds[:, :, 2] = 0.9
    assert oks.melhor_deteccao(gt, preds, oks.area_gt(gt))[0] == 1
    assert oks.melhor_deteccao(gt, preds[:0], 1.0) == (None, 0.0)

    base = {"video": "V01", "sujeito": "S01", "frame": 1, "condicao": "pt_cpu"}
    img, kps = oks.avalia_imagem(gt, preds, [0.3, 0.8], base)
    assert img["n_det"] == 2 and img["conf_det"] == 0.8 and img["video"] == "V01"
    assert 0.9 < img["oks_todos"] < 1 and 0.9 < img["oks_v2"] < 1
    assert len(kps) == 16 and {k["v"] for k in kps} == {1, 2}  # o ponto v=0 não entra
    assert all(k["erro_px"] == pytest.approx(2.0) for k in kps)
    assert kps[0]["erro_norm"] == pytest.approx(2.0 / math.sqrt(16000))

    img, kps = oks.avalia_imagem(gt, np.zeros((0, 17, 3)), [], base)
    assert img["oks_todos"] == 0.0 and img["oks_v2"] == 0.0 and math.isnan(img["conf_det"])
    assert all(math.isnan(k["erro_px"]) for k in kps)


def test_resume_e_pares():
    gt = _gt()
    imgs, kps = [], []
    for cond, dx in (("pt_cpu", 0.0), ("engine_cpu", 3.0)):
        for frame in (1, 2):
            pred = gt.copy()
            pred[:, 0] += dx
            pred[:, 2] = 0.9
            preds = pred[None] if not (cond == "engine_cpu" and frame == 2) else np.zeros((0, 17, 3))
            li, lk = oks.avalia_imagem(gt, preds, [0.9][:len(preds)],
                                       {"video": "V01", "sujeito": "S01", "frame": frame, "condicao": cond})
            imgs.append(li)
            kps.extend(lk)
    res = oks.resume(imgs, kps, oks.pares_padrao(["pt", "engine"], ["cpu"]))
    pt, eng = res["por_condicao"]["pt_cpu"], res["por_condicao"]["engine_cpu"]
    assert pt["oks_todos"]["media"] == pytest.approx(1.0) and pt["frac_oks_0.75"] == 1.0
    assert eng["sem_deteccao"] == 1 and eng["frac_oks_0.5"] == 0.5
    par = res["pares"][0]
    assert (par["a"], par["b"]) == ("pt_cpu", "engine_cpu")
    assert par["dist_px"]["n"] == 17 and par["dist_px"]["p50"] == pytest.approx(3.0)
    assert {(e["condicao"], e["v"]) for e in res["erro_por_v"]} == {("pt_cpu", 2), ("engine_cpu", 2)}
    assert len(res["erro_por_keypoint"]) == 34 and len(res["por_sujeito"]) == 2
    json.dumps(oks.resume(imgs, kps)["por_condicao"])  # serializável


def test_pares_padrao():
    assert oks.pares_padrao(["pt", "engine"], ["cpu", "hw"]) == [
        ("pt_cpu", "engine_cpu"), ("pt_hw", "engine_hw"), ("pt_cpu", "pt_hw"), ("engine_cpu", "engine_hw")]


def test_ap_coco_valores_conhecidos():
    assert oks.LIMIARES_AP[0] == 0.5 and oks.LIMIARES_AP[-1] == 0.95 and len(oks.LIMIARES_AP) == 10
    assert oks.ap_coco([(0, 0.9, 0.96), (1, 0.8, 0.97)], 2)["ap"] == pytest.approx(1.0)
    # A: OKS 0,8 (conf 0,9); B: OKS 0,6 (conf 0,8). Limiares ≤ 0,6: 1; 0,65–0,8: recall 0,5 com precisão 1 (51 de 101
    # pontos); ≥ 0,85: 0.
    r = oks.ap_coco([("A", 0.9, 0.8), ("B", 0.8, 0.6)], 2)
    assert r["ap"] == pytest.approx((3 + 4 * 51 / 101) / 10) and r["ap50"] == 1.0 and r["ap75"] == pytest.approx(51 / 101)
    # detecção falsa com confiança maior na mesma imagem: precisão 0,5 em todo limiar
    assert oks.ap_coco([("A", 0.9, 0.1), ("A", 0.5, 0.99)], 1)["ap"] == pytest.approx(0.5)
    assert oks.ap_coco([], 3)["ap"] == 0.0
    assert oks.ap_coco([("A", 0.9, math.nan)], 1)["ap"] == 0.0


def test_oks_deteccoes_e_area_da_anotacao():
    gt = _gt()
    pred = gt.copy()
    pred[0, 0] += 10
    r = oks.oks_deteccoes(gt, np.stack([gt, pred]), [0.9, 0.4], oks.area_gt(gt))
    assert r[0] == (0.9, pytest.approx(1.0)) and r[1][0] == pytest.approx(0.4) and r[1][1] < 1.0
