"""Lê e altera controles V4L2 da câmera por ioctl (a Jetson não tem v4l2-ctl).

Os controles UVC ficam gravados na câmera entre aberturas: quem alterar deve restaurar.
"""
from __future__ import annotations

import contextlib
import os
import struct
from collections.abc import Iterator

_MODO = os.O_RDWR | getattr(os, "O_NONBLOCK", 0)  # O_NONBLOCK só existe no Linux
VIDIOC_G_CTRL = 0xC008561B  # _IOWR('V', 27, struct v4l2_control)
VIDIOC_S_CTRL = 0xC008561C  # _IOWR('V', 28, struct v4l2_control)

CONTROLES = {
    "exposure_auto": 0x009A0901,           # 1 = manual, 3 = prioridade de abertura (auto)
    "exposure_absolute": 0x009A0902,       # unidades de 100 us
    "exposure_auto_priority": 0x009A0903,  # 1 = a câmera pode baixar o FPS no escuro
    "gain": 0x00980913,
    "brightness": 0x00980900,
}


def empacota(cid: int, valor: int = 0) -> bytearray:
    return bytearray(struct.pack("Ii", cid, valor))  # struct v4l2_control {u32 id; s32 value}


def desempacota(buf: bytes | bytearray) -> int:
    return int(struct.unpack("Ii", buf)[1])


def le_controles(dispositivo: str) -> dict[str, int | None]:
    """Valor atual de cada controle conhecido; None se a câmera não tiver ou não abrir."""
    saida: dict[str, int | None] = {nome: None for nome in CONTROLES}
    try:
        fd = os.open(dispositivo, _MODO)
    except OSError:
        return saida
    try:
        import fcntl  # só existe no Linux; importado aqui para os testes de lógica rodarem no Windows

        for nome, cid in CONTROLES.items():
            buf = empacota(cid)
            try:
                fcntl.ioctl(fd, VIDIOC_G_CTRL, buf)
                saida[nome] = desempacota(buf)
            except OSError:
                pass
    finally:
        os.close(fd)
    return saida


@contextlib.contextmanager
def controle_temporario(dispositivo: str, nome: str, valor: int | None) -> Iterator[None]:
    """Define o controle na entrada e restaura o valor anterior na saída. valor=None não mexe."""
    if valor is None:
        yield
        return
    anterior = le_controles(dispositivo)[nome]
    define_controle(dispositivo, nome, int(valor))
    try:
        yield
    finally:
        if anterior is not None:
            try:
                define_controle(dispositivo, nome, anterior)
            except OSError as e:
                print(f"AVISO: não restaurou {nome}={anterior}: {e}")


def define_controle(dispositivo: str, nome: str, valor: int) -> int:
    """Define o controle e devolve o valor lido de volta. Levanta OSError se falhar."""
    cid = CONTROLES[nome]
    fd = os.open(dispositivo, _MODO)
    try:
        import fcntl  # só existe no Linux (ver le_controles)

        fcntl.ioctl(fd, VIDIOC_S_CTRL, empacota(cid, valor))
        buf = empacota(cid)
        fcntl.ioctl(fd, VIDIOC_G_CTRL, buf)
        return desempacota(buf)
    finally:
        os.close(fd)
