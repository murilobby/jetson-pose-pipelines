"""Resume execuções do roda_pipeline.py a partir dos CSVs: FPS, CPU, GPU, clock, potência e energia por frame.

Estrutura esperada: <base>/<condicao>/<pipeline>/<execucao>/{frames.csv,tegrastats.csv,resumo.json}. Escreve uma linha
por execução (execucoes.csv) e, por condição e pipeline, mediana e faixa (resumo.csv).
Energia = integral (trapézio) de pot_vdd_in_mw na janela dos frames; mJ/frame = energia ÷ frames da janela.
Uso: python scripts/resume_execucoes.py --base resultados/pipelines [--descarta 60]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from jetpose.bench import timing

METRICAS = ("fps", "cpu_nucleos", "gpu_pct", "gpu_mhz", "potencia_w", "energia_mj_frame", "lat_p50_ms", "lat_p95_ms",
            "ram_mb")


def _le_csv(caminho: Path) -> list[dict[str, str]]:
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _coluna(linhas: list[dict[str, str]], nome: str) -> np.ndarray:
    return np.array([float(x[nome]) for x in linhas if x.get(nome) not in (None, "", "nan")], dtype=np.float64)


def energia_mj(t: np.ndarray, mw: np.ndarray, t0: float, t1: float) -> float:
    """Trapézio da potência (mW) em [t0, t1] (s): mJ. Nas bordas, interpola (ou repete a amostra extrema)."""
    dentro = (t > t0) & (t < t1)
    x = np.concatenate([[t0], t[dentro], [t1]])
    y = np.concatenate([[np.interp(t0, t, mw)], mw[dentro], [np.interp(t1, t, mw)]])
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def resume_execucao(pasta: Path, descarta_s: float = 0.0) -> dict[str, Any]:
    frames, tegra = _le_csv(pasta / "frames.csv"), _le_csv(pasta / "tegrastats.csv")
    res = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    inicio = float(frames[0]["t_inicio_s"]) + descarta_s
    janela = [x for x in frames if float(x["t_inicio_s"]) >= inicio]
    if len(janela) < 2:
        raise ValueError(f"janela vazia em {pasta} (descarta_s={descarta_s})")
    t0, t1 = float(janela[0]["t_inicio_s"]), float(janela[-1]["t_fim_s"])
    teg = [x for x in tegra if t0 <= float(x["t_mono_s"]) <= t1] or tegra
    com_potencia = [x for x in tegra if x.get("pot_vdd_in_mw")]
    mj = energia_mj(_coluna(com_potencia, "t_mono_s"), _coluna(com_potencia, "pot_vdd_in_mw"), t0, t1)
    lat = _coluna(janela, "lat_desde_captura_ms") if "lat_desde_captura_ms" in janela[0] else np.array([])

    def media(nome: str) -> float:
        v = _coluna(teg, nome)
        return float(v.mean()) if len(v) else float("nan")

    def pct(p: float) -> float:
        return float(np.percentile(lat, p)) if len(lat) else float("nan")

    return {"execucao": pasta.name, "fonte": res.get("fonte"), "modelo": Path(str(res.get("modelo"))).name,
            "n_frames": len(janela), "duracao_s": t1 - t0,
            "fps": (len(janela) - 1) / (float(janela[-1]["t_inicio_s"]) - t0),
            "perdidos": res["frames_perdidos"]["perdidos"], "cpu_nucleos": res["processo"]["cpu_nucleos"],
            "gpu_pct": media("gpu_pct"), "gpu_mhz": media("gpu_mhz"), "potencia_w": mj / (t1 - t0) / 1000,
            "energia_mj_frame": mj / len(janela), "lat_p50_ms": pct(50), "lat_p95_ms": pct(95),
            "ram_mb": media("ram_usada_mb"), "temp_gpu_c": media("temp_gpu_c"),
            "frames_com_pessoa": sum(x.get("n_pessoas") not in (None, "", "0") for x in janela)}


def resume(base: Path, descarta_s: float = 0.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    execucoes = []
    for pasta in sorted(p.parent for p in base.glob("*/*/*/resumo.json")):
        execucoes.append({"condicao": pasta.parents[1].name, "pipeline": pasta.parent.name,
                          **resume_execucao(pasta, descarta_s)})
    grupos: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for x in execucoes:
        grupos[x["condicao"], x["pipeline"]].append(x)
    linhas = []
    for (cond, nome), g in sorted(grupos.items()):
        linha: dict[str, Any] = {"condicao": cond, "pipeline": nome, "n": len(g),
                                 "perdidos": sum(x["perdidos"] for x in g),
                                 "frames_com_pessoa": sum(x["frames_com_pessoa"] for x in g)}
        for m in METRICAS:
            v = np.array([x[m] for x in g], dtype=np.float64)
            v = v[~np.isnan(v)]
            for sufixo, f in (("mediana", np.median), ("min", np.min), ("max", np.max)):
                linha[f"{m}_{sufixo}"] = float(f(v)) if len(v) else float("nan")
        linhas.append(linha)
    return execucoes, linhas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--descarta", type=float, default=0.0, help="segundos de aquecimento a descartar em cada execução")
    args = ap.parse_args()
    base = Path(args.base)
    execucoes, linhas = resume(base, args.descarta)
    if not execucoes:
        sys.exit(f"nenhuma execução em {base}")
    timing.salva_csv(execucoes, base / "execucoes.csv")
    timing.salva_csv(linhas, base / "resumo.csv")
    for x in linhas:
        print(f"{x['condicao']:14s} {x['pipeline']:14s} n={x['n']} FPS={x['fps_mediana']:6.1f} "
              f"({x['fps_min']:.1f} a {x['fps_max']:.1f}) CPU={x['cpu_nucleos_mediana']:.2f} GPU={x['gpu_pct_mediana']:.0f}% "
              f"{x['gpu_mhz_mediana']:.0f} MHz {x['potencia_w_mediana']:.1f} W {x['energia_mj_frame_mediana']:.0f} mJ/frame "
              f"lat={x['lat_p50_ms_mediana']:.1f}/{x['lat_p95_ms_mediana']:.1f} ms perdidos={x['perdidos']} "
              f"com_pessoa={x['frames_com_pessoa']}")


if __name__ == "__main__":
    main()
