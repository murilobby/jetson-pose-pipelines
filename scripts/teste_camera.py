"""Estabilidade do FPS da câmera com exposure_auto_priority 0 × 1.

Só captura o MJPEG (não decodifica nem guarda imagem): lê o PTS e o nº de sequência de cada frame e calcula FPS médio,
FPS mínimo (janelas de 1 s), variação do intervalo entre frames e frames perdidos. As condições são intercaladas; o
controle é fixado antes de abrir a câmera e restaurado no fim de cada execução.
Salva frames.csv, resumo.csv, resumo.json e o ambiente.
Uso: python scripts/teste_camera.py --config configs/captura/exposicao_c270.yaml --cena claro
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import yaml

from jetpose.bench import env, timing
from jetpose.capture import v4l2_ctrl
from jetpose.capture.gst_cam import APPSINK, PipelineGst, fonte_mjpeg

OBRIGATORIAS = ("nome", "dispositivo", "largura", "altura", "fps", "aquecimento_s", "segundos", "prioridades",
                "repeticoes", "saida")
FATOR_INTERVALO_LONGO = 1.5


def carrega_config(caminho: str | Path) -> dict[str, Any]:
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    faltando = [c for c in OBRIGATORIAS if c not in cfg]
    if faltando:
        raise ValueError(f"config sem {faltando}: {caminho}")
    return cfg


def ordem(prioridades: list[int], repeticoes: int) -> list[tuple[int, int]]:
    """(repetição, prioridade), intercaladas."""
    return [(r, p) for r in range(1, repeticoes + 1) for p in prioridades]


def descricao(cfg: dict[str, Any]) -> str:
    fonte = fonte_mjpeg(cfg["dispositivo"], cfg["largura"], cfg["altura"], cfg["fps"])
    return f"{fonte} ! {APPSINK} max-buffers=8 drop=false"


def metricas(pts_ms: list[float], sequencia: list[int], fps: float) -> dict[str, float]:
    """FPS mínimo = menor nº de frames em janelas completas de 1 s. Intervalo longo = mais de 1,5 período."""
    if len(pts_ms) < 2:
        return {"n_frames": len(pts_ms)}
    pts = np.asarray(pts_ms, dtype=np.float64)
    dt = np.diff(pts)
    janelas = int((pts[-1] - pts[0]) // 1000)
    por_janela = [int(((pts >= pts[0] + 1000 * k) & (pts < pts[0] + 1000 * (k + 1))).sum()) for k in range(janelas)]
    return {"n_frames": len(pts), "duracao_s": float(pts[-1] - pts[0]) / 1000,
            "fps_medio": 1000 * len(dt) / float(pts[-1] - pts[0]),
            "fps_min_1s": float(min(por_janela)) if por_janela else math.nan,
            "dt_media_ms": float(dt.mean()), "dt_p50_ms": float(np.percentile(dt, 50)),
            "dt_p95_ms": float(np.percentile(dt, 95)), "dt_min_ms": float(dt.min()), "dt_max_ms": float(dt.max()),
            "dt_desvio_ms": float(dt.std()),
            "intervalos_longos": int((dt > FATOR_INTERVALO_LONGO * 1000 / fps).sum()),
            "frames_perdidos_driver": int((np.diff(np.asarray(sequencia, dtype=np.int64)) - 1).clip(min=0).sum())}


def captura(cfg: dict[str, Any]) -> list[tuple[float, int]]:  # VALIDAR-JETSON
    """(PTS em ms, nº de sequência do driver) dos frames depois do aquecimento."""
    pipeline = PipelineGst(descricao(cfg))
    pipeline.solta_primeira_amostra()  # buffer do pool da câmera
    saida: list[tuple[float, int]] = []
    try:
        inicio = time.monotonic() + float(cfg["aquecimento_s"])
        fim = inicio + float(cfg["segundos"])
        while (agora := time.monotonic()) < fim:
            amostra = pipeline.puxa(5.0)
            if agora >= inicio:
                saida.append((pipeline.pts_ms(amostra), int(amostra.get_buffer().offset)))
    finally:
        pipeline.close()
    return saida


def roda(cfg: dict[str, Any], cena: str, pasta: Path) -> list[dict[str, Any]]:
    linhas: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    dispositivo = cfg["dispositivo"]
    for rep, prioridade in ordem(cfg["prioridades"], cfg["repeticoes"]):
        antes = v4l2_ctrl.le_controles(dispositivo)
        with v4l2_ctrl.controle_temporario(dispositivo, "exposure_auto_priority", prioridade):
            dados = captura(cfg)
            no_fim = v4l2_ctrl.le_controles(dispositivo)  # exposição e ganho a que a câmera chegou
        m = metricas([p for p, _ in dados], [s for _, s in dados], cfg["fps"])
        linhas.append({"cena": cena, "rep": rep, "exposure_auto_priority": prioridade, **m,
                       **{f"fim_{k}": v for k, v in no_fim.items()},
                       "prioridade_antes": antes.get("exposure_auto_priority"),
                       "prioridade_depois": v4l2_ctrl.le_controles(dispositivo).get("exposure_auto_priority")})
        frames.extend({"cena": cena, "rep": rep, "exposure_auto_priority": prioridade, "i": i, "pts_ms": p,
                       "sequencia": s} for i, (p, s) in enumerate(dados))
        print(f"{cena} rep {rep} prioridade {prioridade}: "
              + ", ".join(f"{k}={m[k]:.2f}" for k in ("fps_medio", "fps_min_1s", "dt_desvio_ms", "dt_max_ms") if k in m)
              + f", exposição={no_fim.get('exposure_absolute')}, ganho={no_fim.get('gain')}", flush=True)
        # A cada execução: se algo falhar no meio, o que já foi medido fica salvo.
        timing.salva_csv(linhas, pasta / "resumo.csv")
        timing.salva_csv(frames, pasta / "frames.csv")
    return linhas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cena", required=True, help="rótulo da cena: claro, escuro, transicao...")
    ap.add_argument("--segundos", type=float, help="sobrescreve segundos")
    ap.add_argument("--repeticoes", type=int, help="sobrescreve repeticoes")
    ap.add_argument("--saida", help="sobrescreve saida")
    args = ap.parse_args()
    cfg = carrega_config(args.config)
    for chave in ("segundos", "repeticoes", "saida"):
        if getattr(args, chave) is not None:
            cfg[chave] = getattr(args, chave)
    pasta = Path(cfg["saida"]).expanduser() / f"{cfg['nome']}_{args.cena}_{datetime.now():%Y%m%d_%H%M%S}"
    pasta.mkdir(parents=True, exist_ok=False)
    (pasta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    env.salva_ambiente(pasta / "ambiente.json")
    linhas = roda(cfg, args.cena, pasta)
    (pasta / "resumo.json").write_text(json.dumps(timing.sem_nan(linhas), indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    print(f"saída: {pasta}")


if __name__ == "__main__":
    main()
