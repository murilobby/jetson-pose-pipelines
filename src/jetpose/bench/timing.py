"""Latência por etapa de cada frame, agregação (média, p50, p95, FPS) e exportação em CSV."""
from __future__ import annotations

import csv
import itertools
import math
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any


def _validos(valores: Iterable[Any]) -> list[float]:
    saida = []
    for v in valores:
        if v is None:
            continue
        f = float(v)
        if not math.isnan(f):
            saida.append(f)
    return saida


def percentil(valores: Iterable[Any], p: float) -> float:
    """Interpolação linear (igual ao padrão do numpy). Ignora None e NaN."""
    xs = sorted(_validos(valores))
    if not xs:
        return math.nan
    k = (len(xs) - 1) * p / 100.0
    i = math.floor(k)
    j = min(i + 1, len(xs) - 1)
    return xs[i] + (xs[j] - xs[i]) * (k - i)


def resumo_serie(valores: Iterable[Any]) -> dict[str, float]:
    xs = _validos(valores)
    if not xs:
        return {"n": 0, "media": math.nan, "p50": math.nan, "p95": math.nan, "max": math.nan}
    return {"n": len(xs), "media": sum(xs) / len(xs), "p50": percentil(xs, 50),
            "p95": percentil(xs, 95), "max": max(xs)}


class Medidor:
    """Uso: inicio(); marca('captura'); marca('modelo', sincronizar=True); fim(**extras).

    Cada marca mede o tempo desde a marca anterior. Relógio: CLOCK_MONOTONIC (o mesmo dos
    timestamps do V4L2), em ns.
    """

    def __init__(self, sincronizar: Callable[[], None] | None = None,
                 relogio: Callable[[], int] = time.monotonic_ns) -> None:
        self._sincronizar = sincronizar
        self._relogio = relogio
        self._t0: int | None = None
        self._ult = 0
        self._atual: dict[str, float] = {}
        self.linhas: list[dict[str, Any]] = []

    def inicio(self) -> None:
        self._t0 = self._ult = self._relogio()
        self._atual = {}

    def marca(self, etapa: str, sincronizar: bool = False) -> float:
        if self._t0 is None:
            raise RuntimeError("marca() antes de inicio()")
        if sincronizar and self._sincronizar is not None:
            self._sincronizar()
        t = self._relogio()
        ms = (t - self._ult) / 1e6
        chave = f"{etapa}_ms"
        self._atual[chave] = self._atual.get(chave, 0.0) + ms
        self._ult = t
        return ms

    def fim(self, **extras: Any) -> dict[str, Any]:
        if self._t0 is None:
            raise RuntimeError("fim() antes de inicio()")
        linha: dict[str, Any] = {"t_inicio_s": self._t0 / 1e9, "t_fim_s": self._ult / 1e9}
        linha.update(self._atual)
        linha["total_ms"] = (self._ult - self._t0) / 1e6
        linha.update(extras)
        self.linhas.append(linha)
        self._t0 = None
        return linha


NAO_SAO_ETAPAS = ("pts_ms", "pts_mux_ms")  # timestamps: terminam em _ms mas não são durações
LATENCIA_MAX_PLAUSIVEL_MS = 10_000.0


def latencia_desde_captura(t_fim_s: float, pts_ms: float | None) -> float:
    """Tempo entre o timestamp de captura do frame (CLOCK_MONOTONIC) e o fim do processamento.
    NaN se implausível (ex.: timestamp em outro relógio)."""
    if pts_ms is None or math.isnan(pts_ms) or pts_ms <= 0:
        return math.nan
    lat = t_fim_s * 1000.0 - pts_ms
    return lat if 0.0 <= lat <= LATENCIA_MAX_PLAUSIVEL_MS else math.nan


def frames_perdidos(pts_ms: Iterable[Any], fps: float) -> dict[str, Any]:
    """Conta frames que a fonte gerou e não foram processados, pelas lacunas de PTS.

    Usa o FPS nominal: se a própria câmera baixar o FPS (ex.: pouca luz), isso também conta
    como perda. `saltos` = quantos intervalos valem 1, 2, 3... períodos (1 = nada perdido).
    """
    xs = _validos(pts_ms)
    periodo = 1000.0 / fps
    saltos: dict[int, int] = {}
    perdidos = 0
    for a, b in itertools.pairwise(xs):
        k = max(1, round((b - a) / periodo))
        saltos[k] = saltos.get(k, 0) + 1
        perdidos += k - 1
    n = len(xs)
    return {"processados": n, "perdidos": perdidos,
            "pct_processado": 100.0 * n / (n + perdidos) if n else math.nan,
            "saltos": dict(sorted(saltos.items()))}


def sem_nan(obj: Any) -> Any:
    """Troca NaN/inf por None (JSON estrito não aceita NaN)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sem_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sem_nan(v) for v in obj]
    return obj


def resumo(linhas: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Resumo de todas as colunas *_ms (exceto timestamps) e FPS medido pelos inícios dos frames."""
    colunas: list[str] = []
    for linha in linhas:
        for chave in linha:
            if chave.endswith("_ms") and chave not in colunas and chave not in NAO_SAO_ETAPAS:
                colunas.append(chave)
    n = len(linhas)
    duracao = linhas[-1]["t_inicio_s"] - linhas[0]["t_inicio_s"] if n >= 2 else math.nan
    fps = (n - 1) / duracao if n >= 2 and duracao > 0 else math.nan
    return {"n_frames": n, "duracao_s": duracao, "fps": fps,
            "etapas": {c: resumo_serie(linha.get(c) for linha in linhas) for c in colunas}}


def salva_csv(linhas: Sequence[dict[str, Any]], caminho: str | Path) -> None:
    """CSV com a união das colunas, na ordem em que aparecem; campo ausente fica vazio."""
    colunas: list[str] = []
    for linha in linhas:
        for chave in linha:
            if chave not in colunas:
                colunas.append(chave)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=colunas, restval="")
        w.writeheader()
        w.writerows(linhas)
