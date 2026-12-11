"""Keypoints com o detector a cada N+1 frames × detector em todo frame (referência), no mesmo vídeo.

Lê os keypoints.npz de `deepstream_fontes.py --keypoints` e compara frame a frame pelo PTS: OKS da pose de cada execução
contra a da referência (pontos da referência com confiança ≥ limiar entram como v=2; área = caixa desses pontos).
Sem gabarito: mede quanto o atalho muda a pose, não a precisão absoluta (protocolo: "modelo otimizado × original").
Saídas: intervalo.csv (uma linha por execução e frame) e intervalo.json (resumo por execução).

Uso: python scripts/compara_intervalo.py --ref <pasta N=0> --outros <pasta N=2> <pasta N=5> ... --saida <pasta>
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from jetpose.bench import timing
from jetpose.eval import oks


def carrega(pasta: Path) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    d = np.load(pasta / "keypoints.npz")
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    pts = d["pts_ns"].tolist()
    if len(set(pts)) != len(pts):
        raise ValueError(f"PTS repetido em {pasta}")
    return dict(zip(pts, d["kp"])), resumo


def pseudo_gabarito(kp: np.ndarray, limiar: float) -> np.ndarray:
    """(17, 3) com v = 2 nos pontos de confiança ≥ limiar e 0 nos outros (ou sem pose)."""
    gt = kp.astype(np.float64).copy()
    ok = np.isfinite(gt).all(axis=1) & (gt[:, 2] >= limiar)
    gt[:, 2] = np.where(ok, 2.0, 0.0)
    return gt


def movimento(ref: dict[int, np.ndarray], limiar: float) -> dict[str, Any]:
    """Quanto a pose da referência anda entre frames seguidos: mediana do deslocamento dos pontos com confiança ≥ limiar nos
    dois frames, em px e dividida pela escala do OKS (raiz da área da caixa dos pontos). Dá a escala do movimento do vídeo."""
    pts = sorted(ref)
    px, rel = [], []
    for a, b in itertools.pairwise(pts):
        ka, kb = ref[a].astype(np.float64), ref[b].astype(np.float64)
        ok = np.isfinite(ka).all(axis=1) & np.isfinite(kb).all(axis=1)
        ok &= (np.nan_to_num(ka[:, 2]) >= limiar) & (np.nan_to_num(kb[:, 2]) >= limiar)
        if not ok.any():
            continue
        m = float(np.median(np.hypot(*(kb[ok, :2] - ka[ok, :2]).T)))
        px.append(m)
        area = oks.area_gt(pseudo_gabarito(ka, limiar))
        if not math.isnan(area) and area > 0:
            rel.append(m / math.sqrt(area))
    return {"px_por_frame": timing.resumo_serie(px), "relativo_a_escala": timing.resumo_serie(rel)}


def compara(ref: dict[int, np.ndarray], outro: dict[int, np.ndarray], limiar: float,
            base: dict[str, Any]) -> list[dict[str, Any]]:
    linhas = []
    for pts in sorted(ref):
        gt = pseudo_gabarito(ref[pts], limiar)
        area = oks.area_gt(gt)
        kp = outro.get(pts)
        tem = kp is not None and bool(np.isfinite(kp).all())
        valor = oks.oks(gt, kp.astype(np.float64), area) if tem else (0.0 if not math.isnan(area) else math.nan)
        erro = oks.erros_px(gt, kp.astype(np.float64))[gt[:, 2] > 0] if tem else np.array([])
        linhas.append({**base, "pts_ms": pts / 1e6, "ref_pontos": int((gt[:, 2] > 0).sum()), "tem_pose": tem,
                       "oks": valor, "erro_px_mediana": float(np.median(erro)) if len(erro) else math.nan})
    return linhas


def resume(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    validas = [x for x in linhas if not math.isnan(x["oks"])]
    if not validas:
        return {"frames": len(linhas), "frames_validos": 0}
    v = [x["oks"] for x in validas]
    return {"frames": len(linhas), "frames_validos": len(validas),
            "sem_pose": sum(not x["tem_pose"] for x in validas),
            "oks": {**timing.resumo_serie(v), "p5": timing.percentil(v, 5), "min": min(v)},
            "frac_oks_0.5": sum(o >= 0.5 for o in v) / len(v), "frac_oks_0.75": sum(o >= 0.75 for o in v) / len(v),
            "frac_oks_0.9": sum(o >= 0.9 for o in v) / len(v),
            "erro_px_mediana": timing.resumo_serie(x["erro_px_mediana"] for x in validas)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True, help="execução com o detector em todo frame")
    ap.add_argument("--outros", type=Path, nargs="+", required=True)
    ap.add_argument("--limiar", type=float, default=0.5, help="confiança mínima do ponto da referência")
    ap.add_argument("--saida", type=Path, required=True)
    a = ap.parse_args()
    ref, ref_res = carrega(a.ref.expanduser())
    if (ref_res.get("config") or {}).get("intervalo_detector"):
        sys.exit("a referência precisa ter intervalo_detector = 0")
    a.saida.expanduser().mkdir(parents=True, exist_ok=True)
    todas: list[dict[str, Any]] = []
    resumo: dict[str, Any] = {"ref": str(a.ref), "limiar": a.limiar, "movimento_ref": movimento(ref, a.limiar),
                              "execucoes": {}}
    mv = resumo["movimento_ref"]
    if mv["px_por_frame"].get("n"):
        print(f"movimento da referência: {mv['px_por_frame']['p50']:.1f} px/frame (p95 {mv['px_por_frame']['p95']:.1f}); "
              f"{100 * mv['relativo_a_escala']['p50']:.2f}% da escala (p95 {100 * mv['relativo_a_escala']['p95']:.2f}%)")
    for pasta in [a.ref, *a.outros]:
        kp, res = carrega(pasta.expanduser())
        cfg = res.get("config") or {}
        nome = f"n{cfg.get('intervalo_detector') or 0}_{Path(cfg.get('rastreador') or 'sem').stem}"
        linhas = compara(ref, kp, a.limiar, {"execucao": nome})
        todas.extend(linhas)
        resumo["execucoes"][nome] = {"pasta": str(pasta), **resume(linhas),
                                     "fps_total": res.get("fps_total"), "pot_vdd_in_mw": res.get("pot_vdd_in_mw")}
        r = resumo["execucoes"][nome]
        if r.get("oks"):
            print(f"{nome:28s} OKS média {r['oks']['media']:.3f} p5 {r['oks']['p5']:.3f} mín {r['oks']['min']:.3f} | "
                  f"≥0,9 {100 * r['frac_oks_0.9']:.1f}% ≥0,5 {100 * r['frac_oks_0.5']:.1f}% | sem pose {r['sem_pose']} "
                  f"de {r['frames_validos']}")
    timing.salva_csv(todas, a.saida.expanduser() / "intervalo.csv")
    (a.saida.expanduser() / "intervalo.json").write_text(
        json.dumps(timing.sem_nan(resumo), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
