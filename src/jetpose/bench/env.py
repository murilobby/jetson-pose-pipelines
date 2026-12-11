"""Registro do ambiente de uma medição. Qualquer campo que não puder ser lido vira None."""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import platform
import re
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any


def _le(caminho: str) -> str | None:
    try:
        return Path(caminho).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _cmd(args: list[str], timeout: float = 5.0) -> str | None:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    saida = (r.stdout or "").strip()
    return saida if r.returncode == 0 and saida else None


def _versao(*pacotes: str) -> str | None:
    for nome in pacotes:
        try:
            return metadata.version(nome)
        except metadata.PackageNotFoundError:
            continue
    return None


def parse_l4t(texto: str | None) -> str | None:
    """'# R36 (release), REVISION: 4.7, ...' -> '36.4.7'."""
    if not texto:
        return None
    m = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", texto)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def parse_nvpmodel_q(texto: str | None) -> tuple[str | None, int | None]:
    """Saída de `nvpmodel -q`: 'NV Power Mode: 25W' e, na linha seguinte, o id do modo."""
    nome, ident = None, None
    for linha in (texto or "").splitlines():
        linha = linha.strip()
        if linha.startswith("NV Power Mode:"):
            nome = linha.split(":", 1)[1].strip() or None
        elif linha.isdigit():
            ident = int(linha)
    return nome, ident


def parse_meminfo(texto: str | None) -> dict[str, int | None]:
    campos = {"MemTotal": "ram_total_mb", "MemAvailable": "ram_disponivel_mb",
              "SwapTotal": "swap_total_mb", "SwapFree": "swap_livre_mb"}
    saida: dict[str, int | None] = {v: None for v in campos.values()}
    for linha in (texto or "").splitlines():
        chave, _, resto = linha.partition(":")
        if chave in campos:
            partes = resto.split()
            if partes and partes[0].isdigit():
                saida[campos[chave]] = int(partes[0]) // 1024
    return saida


def modo_energia() -> dict[str, Any]:
    nome, ident = parse_nvpmodel_q(_cmd(["nvpmodel", "-q"]))  # VALIDAR-JETSON: roda sem sudo?
    status = _le("/var/lib/nvpmodel/status")  # VALIDAR-JETSON: formato 'pmode:0001 ...'
    if ident is None and status:
        m = re.search(r"pmode:(\d+)", status)
        ident = int(m.group(1)) if m else None
    return {"nome": nome, "id": ident, "status_bruto": status}


def clocks() -> dict[str, Any]:
    cpu: dict[str, int | None] = {}
    for caminho in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")):
        nucleo = caminho.split("/")[5]
        khz = _le(caminho)
        cpu[nucleo] = int(khz) // 1000 if khz and khz.isdigit() else None
    devfreq: dict[str, int | None] = {}  # GPU e outros (no Orin: *.gpu ou *.ga10b) # VALIDAR-JETSON
    for pasta in sorted(glob.glob("/sys/class/devfreq/*")):
        hz = _le(os.path.join(pasta, "cur_freq"))
        devfreq[os.path.basename(pasta)] = int(hz) // 1_000_000 if hz and hz.isdigit() else None
    return {"cpu_mhz": cpu or None, "devfreq_mhz": devfreq or None}


def opencv_info() -> dict[str, Any]:
    try:
        import cv2
    except Exception:  # noqa: BLE001 (T1: campo ilegível vira None, nunca exceção)
        return {"versao": None, "gstreamer": None}
    m = re.search(r"GStreamer:\s*(\w+)", cv2.getBuildInformation())
    return {"versao": cv2.__version__, "gstreamer": (m.group(1).upper() == "YES") if m else None}


def torch_info() -> dict[str, Any]:
    """Só consulta o torch se ele já foi importado (evita custo e efeitos colaterais)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"versao": _versao("torch"), "cuda": None, "cuda_disponivel": None, "gpu": None}
    try:
        disponivel = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if disponivel else None
    except Exception:  # noqa: BLE001 (T1: campo ilegível vira None, nunca exceção)
        disponivel, gpu = None, None
    return {"versao": torch.__version__, "cuda": getattr(torch.version, "cuda", None),
            "cuda_disponivel": disponivel, "gpu": gpu}


def tensorrt_versao() -> str | None:
    v = _versao("tensorrt")
    if v:
        return v
    try:
        import tensorrt
        return tensorrt.__version__
    except Exception:  # noqa: BLE001 (T1: campo ilegível vira None, nunca exceção)
        return None


def coleta_ambiente(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    gst = _cmd(["gst-launch-1.0", "--version"])
    m_gst = re.search(r"version\s+([\d.]+)", gst or "")
    nv_tegra = _le("/etc/nv_tegra_release")
    amb: dict[str, Any] = {
        "data_hora": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "l4t": parse_l4t(nv_tegra),
        "nv_tegra_release": nv_tegra.splitlines()[0] if nv_tegra else None,
        "modo_energia": modo_energia(),
        "clocks": clocks(),
        "memoria": parse_meminfo(_le("/proc/meminfo")),
        "python": platform.python_version(),
        "python_executavel": sys.executable,
        "versoes": {
            "numpy": _versao("numpy"),
            "pyyaml": _versao("PyYAML", "pyyaml"),
            "tensorrt": tensorrt_versao(),
            "ultralytics": _versao("ultralytics"),
            "onnxruntime": _versao("onnxruntime-gpu", "onnxruntime"),
            "gstreamer": m_gst.group(1) if m_gst else None,
        },
        "torch": torch_info(),
        "opencv": opencv_info(),
    }
    if extra:
        amb["extra"] = extra
    return amb


def salva_ambiente(caminho: str | Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    amb = coleta_ambiente(extra)
    Path(caminho).write_text(json.dumps(amb, indent=2, ensure_ascii=False), encoding="utf-8")
    return amb
