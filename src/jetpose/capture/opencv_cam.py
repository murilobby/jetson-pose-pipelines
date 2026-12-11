"""Captura com cv2.VideoCapture (backend V4L2), o caminho mais comum. Decodifica MJPEG na CPU."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jetpose.capture.gst_cam import FimDoStream


@dataclass
class ConfigCamera:
    dispositivo: str = "/dev/video0"
    largura: int = 1280
    altura: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    buffers: int | None = None  # None = padrão do OpenCV
    arquivo: str | None = None  # MKV com o MJPEG da câmera (vazão máxima); decodificado na CPU pelo FFmpeg


def fourcc_texto(valor: float) -> str:
    v = int(valor)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


class CameraOpenCV:
    def __init__(self, cfg: ConfigCamera) -> None:
        import cv2

        self._cv2 = cv2
        self._arquivo = cfg.arquivo
        if cfg.arquivo:  # VALIDAR-JETSON
            cap = cv2.VideoCapture(str(Path(cfg.arquivo).expanduser()))
        else:
            cap = cv2.VideoCapture(cfg.dispositivo, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"o OpenCV não abriu {cfg.arquivo or cfg.dispositivo}")
        if not cfg.arquivo:
            # FOURCC antes da resolução: senão o driver pode cair em YUYV a 7,5 FPS. # VALIDAR-JETSON
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.largura)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.altura)
            cap.set(cv2.CAP_PROP_FPS, cfg.fps)
            if cfg.buffers is not None:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, cfg.buffers)
        self._cap = cap
        self.propriedades: dict[str, Any] = {
            "backend": cap.getBackendName(),
            "fourcc": fourcc_texto(cap.get(cv2.CAP_PROP_FOURCC)),
            "largura": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "altura": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "buffers": cap.get(cv2.CAP_PROP_BUFFERSIZE),
            "arquivo": cfg.arquivo,
        }

    def grab(self) -> bool:
        """Espera e retira o próximo buffer do driver (sem decodificar)."""
        return bool(self._cap.grab())

    def pts_ms(self) -> float:
        """Timestamp do buffer V4L2 em ms. # VALIDAR-JETSON: deve ser CLOCK_MONOTONIC."""
        return float(self._cap.get(self._cv2.CAP_PROP_POS_MSEC))

    def retrieve(self) -> Any:
        """Decodifica o buffer retirado por grab(); None se falhar."""
        ok, frame = self._cap.retrieve()
        return frame if ok else None

    def le(self, marca: Callable[[str], float]) -> tuple[Any, float]:
        """(frame BGR ou None, pts em ms). Etapas: 'captura' = espera + retirar buffer;
        'decod' = decodificação MJPEG na CPU."""
        ok = self.grab()
        if not ok and self._arquivo:
            raise FimDoStream("fim do arquivo")
        pts = self.pts_ms() if ok else math.nan
        marca("captura")
        frame = self.retrieve() if ok else None
        marca("decod")
        return frame, pts

    def close(self) -> None:
        self._cap.release()
