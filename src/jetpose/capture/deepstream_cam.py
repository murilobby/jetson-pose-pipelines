"""Pipeline DeepStream (C270 MJPEG -> decodificador NVIDIA -> nvstreammux -> nvinfer -> appsink).

A inferência acontece dentro do pipeline; o Python só lê os timestamps de cada buffer que sai do
nvinfer (sem mapear a imagem). O nvstreammux troca o PTS do buffer pela hora de chegada ao mux
(live-source=1); o PTS da captura fica no NvDsFrameMeta.buf_pts, lido por ctypes.
Os keypoints saem dos metadados também por ctypes (nvds_meta.le_poses), já em pixels do frame.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jetpose.capture import nvds_meta
from jetpose.capture.gst_cam import (
    APPSINK,
    HARDWARE,
    NVMM,
    SEM_TIMESTAMP,
    PipelineGst,
    fonte,
    pts_absoluto_ms,
)
from jetpose.capture.jpeg_hw import PipelineJpegAppsrc, fonte_appsrc, indice_do_pts


@dataclass
class ConfigDeepStream:
    config_infer: str
    dispositivo: str = "/dev/video0"
    largura: int = 1280
    altura: int = 720
    fps: int = 30
    decodificador: str = "nvv4l2decoder"
    # copy-hw=2: correção da NVIDIA para "Failed in mem copy" do DeepStream 7.1 no JetPack 6.2.
    conversor: str = "nvvideoconvert copy-hw=2"
    espera_primeiro_frame_s: float = 1500.0  # 1ª execução: o nvinfer gera o .engine (10+ min)
    espera_max_s: float = 5.0
    arquivo: str | None = None  # MKV com o MJPEG da câmera: vazão máxima (live-source=0, sem descarte)


def descricao_deepstream(cfg: ConfigDeepStream) -> str:
    if cfg.decodificador not in HARDWARE:
        raise ValueError(f"decodificador '{cfg.decodificador}' inválido (opções: {list(HARDWARE)})")
    config = Path(cfg.config_infer).expanduser()
    periodo_us = 1_000_000 // cfg.fps
    conversor = f"{cfg.conversor} ! {NVMM},format=NV12 ! " if cfg.conversor else ""
    ao_vivo = not cfg.arquivo
    return (f"{fonte(cfg.dispositivo, cfg.largura, cfg.altura, cfg.fps, cfg.arquivo)} ! "
            f"{HARDWARE[cfg.decodificador]} ! {conversor}mux.sink_0 "
            f"nvstreammux name=mux batch-size=1 width={cfg.largura} height={cfg.altura} "
            f"live-source={int(ao_vivo)} batched-push-timeout={periodo_us} ! "
            f"nvinfer config-file-path={config.as_posix()} ! {APPSINK} max-buffers=1 "
            f"drop={'true' if ao_vivo else 'false'}")


class CameraDeepStream(PipelineGst):
    def __init__(self, cfg: ConfigDeepStream) -> None:
        config = Path(cfg.config_infer).expanduser()
        if not config.is_file():
            raise FileNotFoundError(f"config do nvinfer não encontrada: {config}")
        self._lib = nvds_meta.carrega_biblioteca()
        super().__init__(descricao_deepstream(cfg), cfg.espera_primeiro_frame_s)
        self._espera_max_s = cfg.espera_max_s
        self.pts_mux_ms = math.nan  # chegada do último frame lido ao nvstreammux
        self._mux_wh = (cfg.largura, cfg.altura)  # o nvstreammux usa o tamanho da captura
        self.poses: tuple[Any, Any] = (None, None)  # keypoints n×17×3 e confiança do último frame
        info = self._info(self.primeira_amostra.get_buffer())
        if info is None or (info.largura, info.altura) != (cfg.largura, cfg.altura):
            self.close()  # sem o frame meta não há PTS da captura: a latência sairia errada
            raise RuntimeError(f"NvDsFrameMeta ausente ou com layout inesperado: {info}")
        self.propriedades.update({"backend": "DeepStream", "decodificador": cfg.decodificador,
                                  "config_infer": str(config), "largura": cfg.largura, "altura": cfg.altura,
                                  "origem_pts": "NvDsFrameMeta.buf_pts", "arquivo": cfg.arquivo})
        self.solta_primeira_amostra()

    def _info(self, buf: Any) -> nvds_meta.InfoFrame | None:
        return nvds_meta.le_frame_unico(nvds_meta.endereco_lote(self._lib, buf))

    def le(self, marca: Callable[[str], float]) -> tuple[Any, float]:
        """(True, pts da captura em ms); keypoints do frame em self.poses. Etapas: 'captura' = espera
        pelo próximo buffer já inferido (parser e NMS feitos); 'keypoints' = leitura dos metadados
        para numpy, o equivalente à cópia dos keypoints nos outros pipelines."""
        amostra = self.puxa(self._espera_max_s)  # mantém o buffer vivo enquanto o meta é lido
        buf = amostra.get_buffer()
        base = self._pipeline.get_base_time()
        lote = nvds_meta.endereco_lote(self._lib, buf)
        info = nvds_meta.le_frame_unico(lote)
        pts = pts_absoluto_ms(info.buf_pts_ns if info else SEM_TIMESTAMP, base)
        self.pts_mux_ms = pts_absoluto_ms(buf.pts, base)
        marca("captura")
        self.poses = nvds_meta.le_poses(lote, self._mux_wh) or (None, None)
        marca("keypoints")
        return True, pts



def descricao_imagens(config_infer: str | Path, largura: int, altura: int,
                      decodificador: str = "nvv4l2decoder", config_secundaria: str | Path | None = None) -> str:
    """JPEGs soltos (appsrc) -> mesmo caminho do pipeline da câmera -> appsink sem descarte. O
    nvstreammux usa o tamanho da imagem (sem redimensionar); live-source=0 porque a fonte não é ao vivo.
    config_secundaria: nvinfer secundário (ex.: ViTPose) depois do primário."""
    if decodificador not in HARDWARE:
        raise ValueError(f"decodificador '{decodificador}' inválido (opções: {list(HARDWARE)})")
    sgie = (f"nvinfer config-file-path={Path(config_secundaria).expanduser().as_posix()} ! "
            if config_secundaria else "")
    return (f"{fonte_appsrc(largura, altura)} ! "
            f"{HARDWARE[decodificador]} ! nvvideoconvert copy-hw=2 ! {NVMM},format=NV12 ! mux.sink_0 "
            f"nvstreammux name=mux batch-size=1 width={largura} height={altura} live-source=0 "
            f"batched-push-timeout=33333 ! nvinfer config-file-path={Path(config_infer).expanduser().as_posix()} ! "
            f"{sgie}{APPSINK}")


class DeepStreamImagens(PipelineJpegAppsrc):  # VALIDAR-JETSON
    """DeepStream sobre imagens JPEG (ex.: frames anotados), para medir a precisão dos keypoints.
    O nvstreammux regrava o PTS: o índice da imagem volta pelo NvDsFrameMeta.buf_pts."""

    def __init__(self, config_infer: str, largura: int, altura: int, decodificador: str = "nvv4l2decoder",
                 espera_s: float = 1500.0, config_secundaria: str | None = None,
                 udp: bool = False, caixas: bool = False) -> None:  # 1500 s: o nvinfer pode precisar gerar o .engine
        for c in (config_infer, config_secundaria):
            if c and not Path(c).expanduser().is_file():
                raise FileNotFoundError(f"config do nvinfer não encontrada: {c}")
        self._lib = nvds_meta.carrega_biblioteca()
        self.decodificador = decodificador
        self._vitpose, self._udp, self._caixas = bool(config_secundaria), udp, caixas
        if caixas and config_secundaria:
            raise ValueError("caixas=True é só para o detector (sem config_secundaria)")
        super().__init__(descricao_imagens(config_infer, largura, altura, decodificador, config_secundaria),
                         (largura, altura), espera_s)

    def _converte(self, amostra: Any) -> tuple[int, Any, Any]:
        lote = nvds_meta.endereco_lote(self._lib, amostra.get_buffer())
        info = nvds_meta.le_frame_unico(lote)
        if self._caixas:
            poses = nvds_meta.le_caixas(lote)
        elif self._vitpose:
            poses = nvds_meta.le_poses_vitpose(lote, udp=self._udp)
        else:
            poses = nvds_meta.le_poses(lote, self.tamanho)
        if info is None or poses is None:
            raise RuntimeError("buffer sem NvDsFrameMeta de 1 frame")
        return indice_do_pts(info.buf_pts_ns), *poses
