"""Câmera MJPEG via GStreamer (v4l2src io-mode=mmap) + appsink, com decodificação em hardware ou CPU.

io-mode=mmap é fixo: em auto/dmabuf o nvjpegdec gasta ~130 ms de kernel por frame.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NS_POR_SEGUNDO = 1_000_000_000
NS_POR_MS = 1_000_000
SEM_TIMESTAMP = 2**64 - 1  # GST_CLOCK_TIME_NONE
ESPERA_PRIMEIRO_FRAME_S = 15.0
APPSINK = "appsink name=saida sync=false enable-last-sample=false"

NVMM = "video/x-raw(memory:NVMM)"
# Sem jpegparse: ele regrava o PTS com o FPS nominal e invalida a latência.
# O nvjpegdec só negocia com o conversor se a saída NVMM for explícita.
HARDWARE = {"nvv4l2decoder": "nvv4l2decoder mjpeg=1", "nvjpegdec": f"nvjpegdec ! {NVMM}"}
DECODIFICADORES = (*HARDWARE, "jpegdec")


@dataclass
class ConfigCameraGst:
    dispositivo: str = "/dev/video0"
    largura: int = 1280
    altura: int = 720
    fps: int = 30
    decodificador: str = "nvv4l2decoder"
    fila_max: int = 1        # buffers no appsink
    descartar: bool = True   # True = sempre o frame mais novo; False = a fila segura a câmera
    espera_max_s: float = 5.0
    saida_largura: int | None = None  # tamanho entregue ao Python; None = o da captura
    saida_altura: int | None = None
    arquivo: str | None = None  # MKV com o MJPEG da câmera (grava_camera.py): vazão máxima, sem descarte

    @property
    def escala_xy(self) -> tuple[float, float]:
        """Fator para levar coordenadas do frame entregue de volta ao frame capturado."""
        if not self.saida_largura or not self.saida_altura:
            return 1.0, 1.0
        return self.largura / self.saida_largura, self.altura / self.saida_altura


class FimDoStream(RuntimeError):
    """Fim do arquivo (EOS). Com a câmera, é erro; lendo arquivo, encerra a medição."""


def fonte_mjpeg(dispositivo: str, largura: int, altura: int, fps: int) -> str:
    return (f"v4l2src device={dispositivo} io-mode=mmap ! "
            f"image/jpeg,width={largura},height={altura},framerate={fps}/1")


def fonte(dispositivo: str, largura: int, altura: int, fps: int, arquivo: str | None = None) -> str:
    """Câmera (v4l2src) ou o MJPEG gravado dela (os mesmos JPEGs, sem recodificar)."""
    if not arquivo:
        return fonte_mjpeg(dispositivo, largura, altura, fps)
    return (f"filesrc location={Path(arquivo).expanduser().as_posix()} ! matroskademux ! "
            f"image/jpeg,width={largura},height={altura}")


def descricao_pipeline(cfg: ConfigCameraGst) -> str:
    """Termina em BGR na memória comum. A redução de tamanho e a conversão de cor ficam no
    pipeline (hardware no nvvidconv), porque no numpy descartar o 4º canal custa ~17 ms em 720p."""
    if cfg.decodificador not in DECODIFICADORES:
        raise ValueError(f"decodificador '{cfg.decodificador}' inválido (opções: {list(DECODIFICADORES)})")
    if bool(cfg.saida_largura) != bool(cfg.saida_altura):
        raise ValueError("defina saida_largura e saida_altura juntas (ou nenhuma)")
    tamanho = f",width={cfg.saida_largura},height={cfg.saida_altura}" if cfg.saida_largura else ""
    if cfg.decodificador in HARDWARE:
        # interpolation-method=1 (bilinear): o padrão (vizinho mais próximo) descarta 3 de cada 4 pixels.
        meio = (f"{HARDWARE[cfg.decodificador]} ! nvvidconv interpolation-method=1 ! "
                f"video/x-raw,format=BGRx{tamanho} ! videoconvert")
    elif tamanho:
        meio = f"jpegdec ! videoscale ! video/x-raw{tamanho} ! videoconvert"
    else:
        meio = "jpegdec ! videoconvert"
    descarta = cfg.descartar and not cfg.arquivo  # do arquivo, todos os frames: mede a vazão máxima
    return (f"{fonte(cfg.dispositivo, cfg.largura, cfg.altura, cfg.fps, cfg.arquivo)} ! {meio} ! "
            f"video/x-raw,format=BGR ! "
            f"{APPSINK} max-buffers={cfg.fila_max} drop={'true' if descarta else 'false'}")


def pts_absoluto_ms(pts_ns: int, base_time_ns: int) -> float:
    """PTS (tempo desde o início do pipeline) + base time = instante da captura no relógio do
    pipeline (CLOCK_MONOTONIC por padrão), em ms. NaN se o buffer não tiver timestamp."""
    if pts_ns == SEM_TIMESTAMP or base_time_ns == SEM_TIMESTAMP:
        return math.nan
    return (pts_ns + base_time_ns) / NS_POR_MS


def bytes_para_bgr(dados: bytes, largura: int, altura: int, formato: str = "BGR") -> Any:
    """Bytes BGR ou BGRx (com possível folga no fim de cada linha) -> numpy BGR contíguo.
    BGR sem folga não copia (o array fica só para leitura)."""
    import numpy as np

    canais = {"BGR": 3, "BGRx": 4}[formato]
    stride = len(dados) // altura
    if stride < largura * canais:
        raise RuntimeError(f"buffer menor que o esperado: {len(dados)} bytes para {largura}x{altura} {formato}")
    img = np.frombuffer(dados, dtype=np.uint8, count=altura * stride).reshape(altura, stride)
    return np.ascontiguousarray(img[:, :largura * canais].reshape(altura, largura, canais)[:, :, :3])


class PipelineGst:
    """Pipeline terminado em `appsink name=saida`. Inicia e espera o 1º frame."""

    def __init__(self, descricao: str, espera_primeiro_frame_s: float = ESPERA_PRIMEIRO_FRAME_S) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self._Gst = Gst
        self.descricao = descricao
        self._pipeline = Gst.parse_launch(descricao)
        self._saida = self._pipeline.get_by_name("saida")
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            erro = self.erro_do_bus()
            self._pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"o pipeline não iniciou: {erro or descricao}")
        try:
            self.primeira_amostra = self.puxa(espera_primeiro_frame_s)
        except RuntimeError:
            self._pipeline.set_state(Gst.State.NULL)
            raise
        relogio = self._pipeline.get_clock()
        self.propriedades: dict[str, Any] = {
            "backend": "GStreamer",
            "descricao": descricao,
            # VALIDAR-JETSON: precisa ser o relógio do sistema (monotônico) para a latência valer.
            "relogio": type(relogio).__name__ if relogio is not None else None,
            "primeiro_pts_valido": self.primeira_amostra.get_buffer().pts != SEM_TIMESTAMP,
        }

    def erro_do_bus(self) -> str | None:
        msg = self._pipeline.get_bus().pop_filtered(self._Gst.MessageType.ERROR)
        if msg is None:
            return None
        erro, detalhe = msg.parse_error()
        return f"{erro.message} ({detalhe})"

    def puxa(self, espera_s: float) -> Any:
        amostra = self._saida.emit("try-pull-sample", int(espera_s * NS_POR_SEGUNDO))
        if amostra is None:
            erro = self.erro_do_bus()
            if erro:
                raise RuntimeError(f"erro do GStreamer: {erro}")
            if self._saida.get_property("eos"):
                raise FimDoStream("fim do stream (EOS)")
            raise RuntimeError(f"{espera_s} s sem receber frames; o pipeline travou")
        return amostra

    def solta_primeira_amostra(self) -> None:
        """Devolve o buffer ao pool: guardado, prende um buffer (do decodificador, do mux ou da câmera) a medição toda."""
        self.primeira_amostra = None

    def pts_ms(self, amostra: Any) -> float:
        return pts_absoluto_ms(amostra.get_buffer().pts, self._pipeline.get_base_time())

    def close(self) -> None:
        self._pipeline.set_state(self._Gst.State.NULL)


class CameraGst(PipelineGst):
    def __init__(self, cfg: ConfigCameraGst) -> None:
        super().__init__(descricao_pipeline(cfg))
        self._espera_max_s = cfg.espera_max_s
        self.escala_xy = cfg.escala_xy
        s = self.primeira_amostra.get_caps().get_structure(0)
        self.propriedades.update({
            "captura": [cfg.largura, cfg.altura], "escala_xy": list(cfg.escala_xy),
            "decodificador": cfg.decodificador, "largura": s.get_value("width"),
            "altura": s.get_value("height"), "formato": s.get_value("format"),
            "fila_max": cfg.fila_max, "descartar": cfg.descartar and not cfg.arquivo,
            "arquivo": cfg.arquivo})
        self.solta_primeira_amostra()

    def le(self, marca: Callable[[str], float]) -> tuple[Any, float]:
        """(frame BGR, pts em ms no relógio monotônico). Etapas: 'captura' = espera pelo frame já
        decodificado; 'copia' = buffer -> numpy. A decodificação roda nas threads do GStreamer e
        aparece na CPU do processo, não numa etapa."""
        amostra = self.puxa(self._espera_max_s)
        pts = self.pts_ms(amostra)
        marca("captura")
        buf = amostra.get_buffer()
        s = amostra.get_caps().get_structure(0)
        frame = bytes_para_bgr(buf.extract_dup(0, buf.get_size()), s.get_value("width"),
                               s.get_value("height"), s.get_value("format"))
        marca("copia")
        return frame, pts
