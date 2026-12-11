from types import SimpleNamespace

import pytest

from jetpose.capture.jpeg_hw import PERIODO_NS, descricao, dimensoes_jpeg, indice_do_pts


def _jpeg(largura, altura):
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0\x00\x11\x08" + altura.to_bytes(2, "big") + largura.to_bytes(2, "big") + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def test_dimensoes_jpeg_e_pts():
    assert dimensoes_jpeg(_jpeg(640, 480)) == (640, 480)
    assert dimensoes_jpeg(b"\xff\xd8\xff" + _jpeg(32, 16)[2:]) == (32, 16)  # byte de preenchimento
    with pytest.raises(ValueError):
        dimensoes_jpeg(b"\x89PNG")
    with pytest.raises(ValueError):
        dimensoes_jpeg(b"\xff\xd8\xff\xe0\x00\x04ab\xff\xd9")
    assert [indice_do_pts(i * PERIODO_NS) for i in (0, 1, 3078)] == [0, 1, 3078]
    d = descricao("nvv4l2decoder", 640, 640)
    assert "nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx" in d and "jpegparse" not in d
    assert "caps=image/jpeg,width=640,height=640" in d
    with pytest.raises(ValueError):
        descricao("jpegdec", 640, 640)


class _Gst:
    class Buffer:
        @staticmethod
        def new_wrapped(dados):
            return SimpleNamespace(dados=dados, pts=None, duration=None)

    FlowReturn = SimpleNamespace(OK=0)
    MessageType = SimpleNamespace(ERROR="erro")
    State = SimpleNamespace(NULL="null")


class PipelineFalso:
    """appsrc -> 'processamento' -> appsink. Segura até `atraso` buffers e solta o mais novo primeiro
    (fora de ordem). modo: 'ok', 'erro' (falha no 3º buffer) ou 'mudo' (nunca solta nada)."""

    def __init__(self, modo="ok", atraso=2):
        self.modo, self.atraso = modo, atraso
        self.fila, self.saida, self.eos_pedido, self.erro = [], [], False, None
        self.src = SimpleNamespace(get_property=lambda _n: len(self.fila), emit=self._emit_src)
        self.sink = SimpleNamespace(emit=self._puxa, get_property=lambda _n: self.eos_pedido and not self.fila
                                    and not self.saida)

    def _emit_src(self, sinal, buf=None):
        if sinal == "push-buffer":
            self.fila.append(buf)
            return 0
        self.eos_pedido = True
        return 0

    def _processa(self):
        if self.modo == "mudo":
            return
        if self.modo == "erro" and len(self.fila) + len(self.saida) >= 3:
            self.erro = "nvinfer: falha ao carregar o modelo"
            self.fila.clear()
            return
        while len(self.fila) > self.atraso or (self.eos_pedido and self.fila):
            self.saida.append(self.fila.pop(min(self.atraso, len(self.fila) - 1)))

    def _puxa(self, _sinal, _espera):
        self._processa()
        return self.saida.pop(0) if self.saida else None

    def get_bus(self):
        def pop(_tipo):
            if self.erro is None:
                return None
            erro, self.erro = self.erro, None
            return SimpleNamespace(parse_error=lambda: (SimpleNamespace(message=erro), "detalhe"))
        return SimpleNamespace(pop_filtered=pop)

    def set_state(self, _estado):
        pass


def _fonte_falsa(pipeline, espera_s=1.0):
    from jetpose.capture.jpeg_hw import PipelineJpegAppsrc, indice_do_pts

    class Fonte(PipelineJpegAppsrc):
        def _monta(self, _descricao):
            return pipeline, pipeline.src, pipeline.sink, _Gst

        def _converte(self, amostra):
            return indice_do_pts(amostra.pts), amostra.dados

    relogio = iter(range(10_000))  # cada consulta ao relógio avança 1 s
    return Fonte("falso", (640, 480), espera_s, relogio=lambda: next(relogio))


def test_appsrc_pareia_fora_de_ordem():
    itens = [(i, _jpeg(640, 480) + bytes([i])) for i in range(9)]
    saida = list(_fonte_falsa(PipelineFalso(), espera_s=100).processa(itens))
    assert sorted(i for i, _ in saida) == list(range(9)) and [i for i, _ in saida] != list(range(9))
    assert all(dados[-1] == i for i, dados in saida)  # cada índice volta com a sua imagem


def test_appsrc_erro_do_gstreamer_interrompe():
    with pytest.raises(RuntimeError, match="nvinfer: falha ao carregar o modelo"):
        list(_fonte_falsa(PipelineFalso("erro"), espera_s=100).processa(
            (i, _jpeg(640, 480)) for i in range(20)))


def test_appsrc_pipeline_mudo_acusa_travamento():
    with pytest.raises(RuntimeError, match="travou"):
        list(_fonte_falsa(PipelineFalso("mudo"), espera_s=5).processa((i, _jpeg(640, 480)) for i in range(20)))
    with pytest.raises(ValueError, match="tamanho"):
        list(_fonte_falsa(PipelineFalso()).processa([(0, _jpeg(320, 240))]))
