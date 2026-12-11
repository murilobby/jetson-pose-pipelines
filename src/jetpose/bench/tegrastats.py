"""Roda o tegrastats em segundo plano e converte cada linha em um dict plano (para CSV).

No JetPack 6 o tegrastats mostra só "GR3D_FREQ x%", sem a frequência: ela é lida do devfreq da GPU a
cada amostra (gpu_mhz), porque o clock é dinâmico e muda os tempos de inferência.
"""
from __future__ import annotations

import glob
import re
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Any

from jetpose.bench.timing import resumo_serie

_RE_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB")
_RE_SWAP = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_RE_CPU = re.compile(r"\bCPU \[([^\]]*)\]")
_RE_GR3D = re.compile(r"\bGR3D_FREQ (\d+)%(?:@\[?(\d+)[^\s]*)?")
_RE_EMC = re.compile(r"\bEMC_FREQ (\d+)%(?:@(\d+))?")
_RE_TEMP = re.compile(r"(?<![\w%])([A-Za-z][\w]*)@(-?\d+(?:\.\d+)?)C\b")
_RE_POT = re.compile(r"\b([A-Z][A-Z0-9_]*) (\d+)mW/(\d+)mW")
TEMP_INVALIDA = -200.0  # sensores desligados aparecem como -256C
PADRAO_FREQ_GPU = "/sys/class/devfreq/*gpu*/cur_freq"  # no Orin Nano: 17000000.gpu


def acha_freq_gpu(padrao: str = PADRAO_FREQ_GPU) -> str | None:
    achados = sorted(glob.glob(padrao))
    return achados[0] if achados else None


def le_mhz(caminho: str | None) -> float | None:
    """Arquivo de frequência em Hz (devfreq) -> MHz; None se não der para ler."""
    if not caminho:
        return None
    try:
        with open(caminho, encoding="ascii") as f:
            return int(f.read().strip()) / 1e6
    except (OSError, ValueError):
        return None


def parse_linha(linha: str) -> dict[str, float | None] | None:
    """Uma linha do tegrastats -> dict plano. Campo ausente na linha não aparece no dict.
    Retorna None se a linha não tiver nem RAM nem CPU."""
    d: dict[str, float | None] = {}
    m = _RE_RAM.search(linha)
    if m:
        d["ram_usada_mb"], d["ram_total_mb"] = float(m.group(1)), float(m.group(2))
    m = _RE_SWAP.search(linha)
    if m:
        d["swap_usada_mb"], d["swap_total_mb"] = float(m.group(1)), float(m.group(2))
    m = _RE_CPU.search(linha)
    if m is None and "ram_usada_mb" not in d:
        return None
    if m:
        ligados: list[float] = []
        for i, item in enumerate(m.group(1).split(",")):
            item = item.strip()
            pct, mhz = None, None
            mc = re.fullmatch(r"(\d+)%(?:@(\d+))?", item)
            if mc:
                pct = float(mc.group(1))
                mhz = float(mc.group(2)) if mc.group(2) else None
                ligados.append(pct)
            d[f"cpu{i}_pct"], d[f"cpu{i}_mhz"] = pct, mhz
        if ligados:
            d["cpu_media_pct"] = sum(ligados) / len(ligados)
            d["cpu_soma_pct"] = sum(ligados)
    m = _RE_GR3D.search(linha)
    if m:
        d["gpu_pct"] = float(m.group(1))
        if m.group(2):
            d["gpu_mhz"] = float(m.group(2))
    m = _RE_EMC.search(linha)
    if m:
        d["emc_pct"] = float(m.group(1))
        if m.group(2):
            d["emc_mhz"] = float(m.group(2))
    for nome, valor in _RE_TEMP.findall(linha):
        t = float(valor)
        d[f"temp_{nome.lower()}_c"] = t if t > TEMP_INVALIDA else None
    for nome, atual, _media in _RE_POT.findall(linha):
        d[f"pot_{nome.lower()}_mw"] = float(atual)
    return d


class MonitorTegrastats:
    """start() inicia `tegrastats --interval ms`; stop() encerra e devolve as amostras.
    Cada amostra recebe t_mono_s (CLOCK_MONOTONIC) no momento da leitura."""

    def __init__(self, intervalo_ms: int = 250, executavel: str = "tegrastats",
                 arquivo_freq_gpu: str | None = None) -> None:
        self.intervalo_ms = intervalo_ms
        self.executavel = executavel
        self.arquivo_freq_gpu = arquivo_freq_gpu or acha_freq_gpu()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._amostras: list[dict[str, Any]] = []
        self._trava = threading.Lock()
        self.linhas_ignoradas = 0

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("monitor já iniciado")
        self._proc = subprocess.Popen(
            [self.executavel, "--interval", str(self.intervalo_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._thread = threading.Thread(target=self._le, daemon=True)
        self._thread.start()

    def _le(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for linha in self._proc.stdout:
            t = time.monotonic()
            d = parse_linha(linha)
            with self._trava:
                if d is None:
                    self.linhas_ignoradas += 1
                    continue
                if d.get("gpu_mhz") is None and (mhz := le_mhz(self.arquivo_freq_gpu)) is not None:
                    d["gpu_mhz"] = mhz
                self._amostras.append({"t_mono_s": t, **d})

    def stop(self) -> list[dict[str, Any]]:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        return self.amostras

    @property
    def amostras(self) -> list[dict[str, Any]]:
        with self._trava:
            return list(self._amostras)

    def __enter__(self) -> MonitorTegrastats:  # noqa: PYI034 (typing.Self só no 3.11)
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def resumo(amostras: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Média, p50, p95 e máximo de cada campo numérico (exceto o tempo)."""
    campos: list[str] = []
    for a in amostras:
        for chave in a:
            if chave != "t_mono_s" and chave not in campos:
                campos.append(chave)
    return {c: resumo_serie(a.get(c) for a in amostras) for c in campos}
