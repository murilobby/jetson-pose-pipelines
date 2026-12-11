"""Resume uma pasta do trtexec_t23.sh: tempo do modelo (log do trtexec) e clock da GPU durante a medição.

Uso: python scripts/resume_trtexec.py <pasta> <condicao>   (grava <pasta>/trtexec.csv e imprime uma linha por engine)
Clock da GPU: amostras de 100 ms do devfreq cur_freq. A janela de medição é a dos últimos `duracao` segundos antes do fim
do trtexec (o trtexec mede no fim, depois de carregar o engine e aquecer).
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path

_RE_GPU = re.compile(r"\] GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
                     r"median = ([\d.]+) ms, percentile\(90%\) = ([\d.]+) ms")
_RE_VAZAO = re.compile(r"\] Throughput: ([\d.]+) qps")
_RE_BIND = re.compile(r"\] (Input|Output) binding for (\S+) with dimensions (\S+) is created")


def le_log(texto: str) -> dict[str, object]:
    d: dict[str, object] = {}
    m = _RE_GPU.search(texto)
    if m:
        for k, v in zip(("gpu_min_ms", "gpu_max_ms", "gpu_media_ms", "gpu_mediana_ms", "gpu_p90_ms"), m.groups()):
            d[k] = float(v)
    m = _RE_VAZAO.search(texto)
    if m:
        d["vazao_por_s"] = float(m.group(1))
    binds = _RE_BIND.findall(texto)
    d["entrada"] = "; ".join(f"{n} {s}" for t, n, s in binds if t == "Input")
    d["saida"] = "; ".join(f"{n} {s}" for t, n, s in binds if t == "Output")
    return d


def num(s: str) -> float:
    return float(s.replace(",", "."))  # $EPOCHREALTIME sai com vírgula no locale pt_BR


def le_freq(caminho: Path) -> list[tuple[float, float]]:
    """CSV t_epoch_s,gpu_hz -> [(t, MHz)]; aceita também s,frac,hz (vírgula decimal). Linhas inválidas são ignoradas."""
    amostras = []
    with open(caminho, encoding="ascii") as f:
        for linha in f:
            try:
                *t, hz = linha.strip().split(",")
                if len(t) in (1, 2):
                    amostras.append((num(".".join(t)), int(hz) / 1e6))
            except ValueError:
                continue
    return amostras


def resumo_freq(amostras: list[tuple[float, float]], t0: float, t1: float, duracao: float) -> dict[str, object]:
    def r(xs: list[float], pref: str) -> dict[str, object]:
        if not xs:
            return {f"{pref}_n": 0}
        mx = max(xs)
        return {f"{pref}_n": len(xs), f"{pref}_min_mhz": min(xs), f"{pref}_p50_mhz": statistics.median(xs),
                f"{pref}_max_mhz": mx, f"{pref}_frac_no_max": sum(x == mx for x in xs) / len(xs)}
    tudo = [mhz for t, mhz in amostras if t0 <= t <= t1]
    janela = [mhz for t, mhz in amostras if t1 - duracao <= t <= t1]
    return {**r(tudo, "clk_tudo"), **r(janela, "clk_janela")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta", type=Path)
    ap.add_argument("condicao")
    ap.add_argument("--duracao", type=float, default=15.0)
    a = ap.parse_args()
    linhas = []
    for inicio in sorted(a.pasta.glob("*.inicio")):
        n = inicio.stem
        info = dict(x.split("=", 1) for x in inicio.read_text(encoding="utf-8").split())
        d: dict[str, object] = {"engine": n, "condicao": a.condicao, **info}
        d.update(le_log((a.pasta / f"{n}.log").read_text(encoding="utf-8", errors="replace")))
        d.update(resumo_freq(le_freq(a.pasta / f"{n}.freq.csv"), num(info["t0"]), num(info["t1"]), a.duracao))
        linhas.append(d)
        print(f"{n}: rc={d.get('rc')} mediana {d.get('gpu_mediana_ms')} ms ({d.get('vazao_por_s')}/s) | GPU na janela "
              f"{d.get('clk_janela_min_mhz')}–{d.get('clk_janela_max_mhz')} MHz (p50 {d.get('clk_janela_p50_mhz')}, "
              f"{d.get('clk_janela_n')} amostras, no máx {d.get('clk_janela_frac_no_max')}) | temp início "
              f"{d.get('temp_gpu_mc')} m°C | {d.get('entrada')} -> {d.get('saida')}")
    campos: list[str] = []
    for d in linhas:
        campos += [k for k in d if k not in campos]
    with open(a.pasta / "trtexec.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    main()
