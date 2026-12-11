"""Repete o MJPEG gravado (MKV) K vezes num MKV novo, sem recodificar, com o PTS contínuo.

Para a carga fixa: o arquivo da câmera tem 60 s e a energia é medida em 180 s. Nunca sobrescreve.
Uso: python scripts/repete_mkv.py <entrada.mkv> <saida.mkv> --vezes 4 [--fps 30]
"""
from __future__ import annotations

import argparse
import itertools
import statistics
from pathlib import Path

NS = 1_000_000_000


def pts_repetidos(pts: list[int], vezes: int, fps: float | None = None) -> tuple[list[int], int]:
    """PTS originais (ns) -> PTS das K repetições, começando em 0; e o período usado entre a última imagem de
    uma repetição e a primeira da seguinte (mediana dos intervalos). Com fps, PTS uniforme (i / fps): um arquivo
    gravado da C270 teve média de 28,7 FPS (1800 imagens em 62,7 s), não 30."""
    if fps:
        periodo = round(NS / fps)
        return [i * periodo for i in range(len(pts) * vezes)], periodo
    periodo = int(statistics.median(b - a for a, b in itertools.pairwise(pts)))
    passo = pts[-1] - pts[0] + periodo
    return [p - pts[0] + k * passo for k in range(vezes) for p in pts], periodo


def le_jpegs(entrada: Path) -> tuple[list[bytes], list[int], str]:  # VALIDAR-JETSON
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    p = Gst.parse_launch(f"filesrc location={entrada.as_posix()} ! matroskademux ! image/jpeg ! "
                         "appsink name=s sync=false emit-signals=false")
    s = p.get_by_name("s")
    p.set_state(Gst.State.PLAYING)
    dados, pts, caps = [], [], ""
    try:
        while (amostra := s.emit("try-pull-sample", 10 * NS)) is not None:
            buf = amostra.get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError(f"não consegui ler a imagem {len(dados)}")
            dados.append(bytes(m.data))
            buf.unmap(m)
            pts.append(buf.pts)
            caps = caps or amostra.get_caps().to_string()
        if not s.get_property("eos"):
            raise RuntimeError("leitura parou antes do fim do arquivo")
    finally:
        p.set_state(Gst.State.NULL)
    return dados, pts, caps


def grava(saida: Path, dados: list[bytes], pts: list[int], periodo: int, caps: str) -> None:  # VALIDAR-JETSON
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    p = Gst.parse_launch(f'appsrc name=src format=time block=true caps="{caps}" ! matroskamux ! '
                         f"filesink location={saida.as_posix()}")
    src = p.get_by_name("src")
    p.set_state(Gst.State.PLAYING)
    try:
        for i, t in enumerate(pts):
            buf = Gst.Buffer.new_wrapped(dados[i % len(dados)])
            buf.pts, buf.duration = t, periodo
            if src.emit("push-buffer", buf) != Gst.FlowReturn.OK:
                raise RuntimeError(f"push-buffer falhou na imagem {i}")
        src.emit("end-of-stream")
        msg = p.get_bus().timed_pop_filtered(60 * NS, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if msg is None or msg.type == Gst.MessageType.ERROR:
            raise RuntimeError(f"gravação não terminou: {msg.parse_error()[0].message if msg else 'sem EOS'}")
    finally:
        p.set_state(Gst.State.NULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", type=Path)
    ap.add_argument("saida", type=Path)
    ap.add_argument("--vezes", type=int, default=4)
    ap.add_argument("--fps", type=float, help="PTS uniforme nesse ritmo, em vez do original")
    a = ap.parse_args()
    entrada, saida = a.entrada.expanduser(), a.saida.expanduser()
    if saida.exists():
        raise SystemExit(f"já existe: {saida}")
    dados, pts, caps = le_jpegs(entrada)
    novos, periodo = pts_repetidos(pts, a.vezes, a.fps)
    print(f"{len(dados)} imagens, {(pts[-1] - pts[0]) / NS:.2f} s, período {periodo / 1e6:.3f} ms, caps {caps}")
    grava(saida, dados, novos, periodo, caps)
    print(f"{saida}: {len(novos)} imagens, {(novos[-1] + periodo) / NS:.1f} s, {saida.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
