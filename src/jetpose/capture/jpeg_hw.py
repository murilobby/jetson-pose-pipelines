"""JPEGs soltos (bytes) entregues a um pipeline GStreamer por appsrc, com saída pareada pelo PTS.

Cada imagem entra com PTS = índice × período; a saída volta pelo PTS (ou pelo buf_pts do DeepStream),
então não importa se o pipeline segura frames. Sem jpegparse: as dimensões vêm do
cabeçalho do JPEG. A fila de entrada é controlada aqui (appsrc sem bloqueio) e o canal de erros é
lido durante toda espera: um erro do GStreamer interrompe na hora.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from jetpose.capture.gst_cam import HARDWARE, NS_POR_SEGUNDO, bytes_para_bgr

PERIODO_NS = NS_POR_SEGUNDO // 30
FILA_MAX = 4          # imagens esperando no appsrc
FATIA_NS = NS_POR_SEGUNDO // 10  # espera em fatias de 0,1 s, olhando o canal de erros entre elas
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def dimensoes_jpeg(dados: bytes) -> tuple[int, int]:
    """(largura, altura) lidas do marcador SOF."""
    if dados[:2] != b"\xff\xd8":
        raise ValueError("não é JPEG (sem SOI)")
    i = 2
    while i + 4 <= len(dados):
        if dados[i] != 0xFF:
            raise ValueError(f"JPEG malformado no byte {i}")
        marcador = dados[i + 1]
        if marcador == 0xFF:  # preenchimento
            i += 1
            continue
        tamanho = int.from_bytes(dados[i + 2:i + 4], "big")
        if marcador in _SOF:
            if i + 9 > len(dados):
                break
            return int.from_bytes(dados[i + 7:i + 9], "big"), int.from_bytes(dados[i + 5:i + 7], "big")
        i += 2 + tamanho
    raise ValueError("JPEG sem marcador SOF")


def indice_do_pts(pts_ns: int) -> int:
    return round(pts_ns / PERIODO_NS)


def fonte_appsrc(largura: int, altura: int) -> str:
    return f"appsrc name=src format=time caps=image/jpeg,width={largura},height={altura},framerate=30/1"


def descricao(decodificador: str, largura: int, altura: int) -> str:
    if decodificador not in HARDWARE:
        raise ValueError(f"decodificador '{decodificador}' inválido (opções: {list(HARDWARE)})")
    return (f"{fonte_appsrc(largura, altura)} ! {HARDWARE[decodificador]} ! nvvidconv ! "
            f"video/x-raw,format=BGRx ! appsink name=saida sync=false enable-last-sample=false")


class PipelineJpegAppsrc:
    """Base: alimenta `appsrc name=src` e recolhe `appsink name=saida`. As subclasses definem
    _converte(amostra) -> tupla que começa pelo índice da imagem."""

    def __init__(self, descricao_pipeline: str, tamanho: tuple[int, int], espera_s: float,
                 relogio: Callable[[], float] = time.monotonic) -> None:
        self.tamanho, self._espera_s, self._relogio = tamanho, espera_s, relogio
        self._pipeline, self._src, self._saida, self._Gst = self._monta(descricao_pipeline)

    def _monta(self, descricao_pipeline: str) -> tuple[Any, Any, Any, Any]:  # VALIDAR-JETSON
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        pipeline = Gst.parse_launch(descricao_pipeline)
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            msg = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"o pipeline não iniciou: {msg.parse_error()[0].message if msg else descricao_pipeline}")
        return pipeline, pipeline.get_by_name("src"), pipeline.get_by_name("saida"), Gst

    def _converte(self, amostra: Any) -> tuple:
        raise NotImplementedError

    def _checa_erro(self) -> None:
        msg = self._pipeline.get_bus().pop_filtered(self._Gst.MessageType.ERROR)
        if msg is not None:
            erro, detalhe = msg.parse_error()
            raise RuntimeError(f"erro do GStreamer: {erro.message} ({detalhe})")

    def _puxa(self, espera_ns: int) -> Any:
        return self._saida.emit("try-pull-sample", espera_ns)

    def _espera(self, ate_quando: Callable[[], bool]) -> Iterator[tuple]:
        """Recolhe saídas em fatias de 0,1 s até a condição valer; erro do GStreamer ou tempo sem
        progresso maior que espera_s interrompem."""
        ultimo = self._relogio()
        while not ate_quando():
            amostra = self._puxa(FATIA_NS)
            if amostra is not None:
                ultimo = self._relogio()
                yield self._converte(amostra)
                continue
            self._checa_erro()
            if self._relogio() - ultimo > self._espera_s:
                raise RuntimeError(f"{self._espera_s:.0f} s sem saída do pipeline: travou")

    def processa(self, itens: Iterable[tuple[int, bytes]]) -> Iterator[tuple]:
        """(índice, bytes do JPEG) -> tuplas de _converte, na ordem em que saem."""
        Gst = self._Gst
        for i, dados in itens:
            if dimensoes_jpeg(dados) != self.tamanho:
                raise ValueError(f"imagem {i} com tamanho {dimensoes_jpeg(dados)}, esperado {self.tamanho}")
            yield from self._espera(lambda: self._src.get_property("current-level-buffers") < FILA_MAX)
            buf = Gst.Buffer.new_wrapped(dados)
            buf.pts, buf.duration = i * PERIODO_NS, PERIODO_NS
            if self._src.emit("push-buffer", buf) != Gst.FlowReturn.OK:
                self._checa_erro()
                raise RuntimeError(f"o pipeline recusou a imagem {i}")
            while (amostra := self._puxa(0)) is not None:
                yield self._converte(amostra)
        self._src.emit("end-of-stream")
        yield from self._espera(lambda: self._saida.get_property("eos"))
        while (amostra := self._puxa(0)) is not None:
            yield self._converte(amostra)
        self._checa_erro()

    def close(self) -> None:
        self._pipeline.set_state(self._Gst.State.NULL)


class DecodificadorJpegHw(PipelineJpegAppsrc):  # VALIDAR-JETSON
    def __init__(self, decodificador: str, largura: int, altura: int, espera_s: float = 10.0) -> None:
        self.decodificador = decodificador
        super().__init__(descricao(decodificador, largura, altura), (largura, altura), espera_s)

    def _converte(self, amostra: Any) -> tuple[int, Any]:
        s = amostra.get_caps().get_structure(0)
        buf = amostra.get_buffer()
        img = bytes_para_bgr(buf.extract_dup(0, buf.get_size()), s.get_value("width"),
                             s.get_value("height"), s.get_value("format"))
        return indice_do_pts(buf.pts), img

    def decodifica(self, itens: Iterable[tuple[int, bytes]]) -> Iterator[tuple[int, Any]]:
        """(índice, bytes do JPEG) -> (índice, imagem BGR)."""
        return self.processa(itens)
