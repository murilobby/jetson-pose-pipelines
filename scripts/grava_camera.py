"""Grava o MJPEG da câmera direto em MKV, sem recodificar: os mesmos JPEGs que os pipelines decodificam
ao vivo. Serve para medir a vazão máxima de cada pipeline (roda_pipeline.py --arquivo).

Só cenas sem pessoas. Nunca sobrescreve. Salva <nome>_<data>.mkv e <nome>_<data>.json (ambiente,
controles da câmera, frames pedidos, tamanho, tempo de gravação).
Uso: python scripts/grava_camera.py --config configs/captura/c270_60s.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from jetpose.bench import env
from jetpose.capture.gst_cam import fonte_mjpeg

OBRIGATORIAS = ("nome", "dispositivo", "largura", "altura", "fps", "segundos", "saida")


def carrega_config(caminho: str | Path) -> dict[str, Any]:
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    faltando = [c for c in OBRIGATORIAS if c not in cfg]
    if faltando:
        raise ValueError(f"config sem {faltando}: {caminho}")
    return cfg


def descricao_gravacao(cfg: dict[str, Any], arquivo: Path) -> str:
    n = int(cfg["segundos"] * cfg["fps"])
    fonte = fonte_mjpeg(cfg["dispositivo"], cfg["largura"], cfg["altura"], cfg["fps"])
    fonte = fonte.replace(" io-mode=mmap ", f" io-mode=mmap num-buffers={n} ", 1)
    return f"{fonte} ! matroskamux ! filesink location={arquivo.as_posix()}"


def caminhos(cfg: dict[str, Any], agora: datetime) -> tuple[Path, Path]:
    base = Path(cfg["saida"]).expanduser() / f"{cfg['nome']}_{agora:%Y%m%d_%H%M%S}"
    mkv, meta = base.with_suffix(".mkv"), base.with_suffix(".json")
    if mkv.exists() or meta.exists():
        raise FileExistsError(f"já existe: {mkv}")
    return mkv, meta


def grava(descricao: str, espera_s: float) -> float:  # VALIDAR-JETSON
    """Roda até o EOS (num-buffers) e devolve a duração em s."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    p = Gst.parse_launch(descricao)
    t0 = time.monotonic()
    if p.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        p.set_state(Gst.State.NULL)
        raise RuntimeError("a gravação não iniciou")
    try:
        msg = p.get_bus().timed_pop_filtered(int(espera_s * Gst.SECOND), Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if msg is None:
            raise RuntimeError(f"{espera_s:.0f} s sem terminar a gravação")
        if msg.type == Gst.MessageType.ERROR:
            raise RuntimeError(f"erro do GStreamer: {msg.parse_error()[0].message}")
        return time.monotonic() - t0
    finally:
        p.set_state(Gst.State.NULL)


def main() -> None:
    from jetpose.capture import v4l2_ctrl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = carrega_config(ap.parse_args().config)
    mkv, meta = caminhos(cfg, datetime.now())
    mkv.parent.mkdir(parents=True, exist_ok=True)
    descricao = descricao_gravacao(cfg, mkv)
    antes = v4l2_ctrl.le_controles(cfg["dispositivo"])
    with v4l2_ctrl.controle_temporario(cfg["dispositivo"], "exposure_auto_priority",
                                       cfg.get("exposure_auto_priority")):
        duracao = grava(descricao, espera_s=cfg["segundos"] * 3 + 30)
        durante = v4l2_ctrl.le_controles(cfg["dispositivo"])
    info = {"config": cfg, "descricao": descricao, "arquivo": str(mkv), "bytes": mkv.stat().st_size,
            "frames_pedidos": int(cfg["segundos"] * cfg["fps"]), "duracao_s": duracao,
            "controles": {"antes": antes, "durante": durante,
                          "depois": v4l2_ctrl.le_controles(cfg["dispositivo"])},
            "ambiente": env.coleta_ambiente()}
    meta.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"{mkv}: {info['bytes'] / 2**20:.1f} MB, {info['frames_pedidos']} frames em {duracao:.1f} s "
          f"({info['frames_pedidos'] / duracao:.1f} FPS)")


if __name__ == "__main__":
    main()
