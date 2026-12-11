import ctypes
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jetpose.bench import tegrastats
from jetpose.capture import v4l2_ctrl
from jetpose.capture.gst_cam import (
    SEM_TIMESTAMP,
    ConfigCameraGst,
    bytes_para_bgr,
    descricao_pipeline,
    pts_absoluto_ms,
)
from jetpose.models import yolo_pose

RAIZ = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("roda_pipeline", RAIZ / "scripts" / "roda_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_descricao_pipeline():
    hw = descricao_pipeline(ConfigCameraGst())
    assert hw.startswith("v4l2src device=/dev/video0 io-mode=mmap ! image/jpeg,width=1280,height=720,framerate=30/1 ! ")
    assert " ! nvv4l2decoder mjpeg=1 ! nvvidconv interpolation-method=1 ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink" in hw
    assert "max-buffers=1 drop=true" in hw and "sync=false" in hw
    nvj = descricao_pipeline(ConfigCameraGst(decodificador="nvjpegdec", saida_largura=640, saida_altura=360))
    assert " ! nvjpegdec ! video/x-raw(memory:NVMM) ! nvvidconv interpolation-method=1 ! video/x-raw,format=BGRx,width=640,height=360 ! " in nvj
    cpu = descricao_pipeline(ConfigCameraGst(decodificador="jpegdec", fila_max=4, descartar=False))
    assert " ! jpegdec ! videoconvert ! video/x-raw,format=BGR ! " in cpu and "max-buffers=4 drop=false" in cpu
    cpu_red = descricao_pipeline(ConfigCameraGst(decodificador="jpegdec", saida_largura=640, saida_altura=360))
    assert " ! jpegdec ! videoscale ! video/x-raw,width=640,height=360 ! videoconvert ! " in cpu_red
    for d in (hw, nvj, cpu, cpu_red):
        assert d.count("io-mode=mmap") == 1  # obrigatório: nunca io-mode automático/dmabuf
        assert "jpegparse" not in d          # o jpegparse regrava o PTS e invalida a latência
    with pytest.raises(ValueError):
        descricao_pipeline(ConfigCameraGst(decodificador="decodebin"))
    with pytest.raises(ValueError):
        descricao_pipeline(ConfigCameraGst(saida_largura=640))


def test_escala_xy():
    assert ConfigCameraGst().escala_xy == (1.0, 1.0)
    assert ConfigCameraGst(saida_largura=640, saida_altura=360).escala_xy == (2.0, 2.0)


def test_pts_absoluto():
    assert pts_absoluto_ms(2_000_000_000, 100_000_000_000) == 102_000.0
    assert math.isnan(pts_absoluto_ms(SEM_TIMESTAMP, 100))
    assert math.isnan(pts_absoluto_ms(100, SEM_TIMESTAMP))


def test_bytes_para_bgr():
    larg, alt, folga = 3, 2, 4
    linhas = []
    for y in range(alt):
        px = b"".join(bytes([10 * y + x, 100 + x, 200 + y, 255]) for x in range(larg))
        linhas.append(px + b"\xee" * folga)
    frame = bytes_para_bgr(b"".join(linhas), larg, alt, "BGRx")
    assert frame.shape == (alt, larg, 3) and frame.flags["C_CONTIGUOUS"]
    assert frame[1, 2].tolist() == [12, 102, 201]
    bgr = bytes(range(4 * 2 * 3))  # 4x2 BGR, sem folga (stride 12)
    frame = bytes_para_bgr(bgr, 4, 2)
    assert frame.shape == (2, 4, 3) and frame[1, 0].tolist() == [12, 13, 14]
    com_folga = b"".join(bytes([9, 8, 7] * 3) + b"\x00\x00\x00" for _ in range(2))  # 3x2, stride 12
    assert bytes_para_bgr(com_folga, 3, 2)[1, 2].tolist() == [9, 8, 7]
    with pytest.raises(RuntimeError):
        bytes_para_bgr(b"\x00" * 10, larg, alt)


def test_v4l2_ctrl():
    buf = v4l2_ctrl.empacota(v4l2_ctrl.CONTROLES["exposure_auto_priority"], -3)
    assert len(buf) == 8 and v4l2_ctrl.desempacota(buf) == -3
    assert v4l2_ctrl.le_controles("/dev/nao_existe") == dict.fromkeys(v4l2_ctrl.CONTROLES)
    with pytest.raises(OSError):
        v4l2_ctrl.define_controle("/dev/nao_existe", "exposure_auto_priority", 0)


def test_configs_gst():
    m = _script()
    for nome, dec in (("gst_hw", "nvv4l2decoder"), ("gst_cpu", "jpegdec")):
        cfg = m.carrega_config(RAIZ / "configs" / "pipelines" / f"{nome}.yaml")
        assert cfg["pipeline"] == nome and cfg["pipeline"] in m.PIPELINES
        assert cfg["camera"]["decodificador"] == dec and dec in m.DECODIFICADORES[nome]
        assert cfg["modelo"]["caminho"].endswith(".engine") and cfg["modelo"]["reserva"].endswith(".pt")
        cam = {k: v for k, v in cfg["camera"].items() if k != "exposure_auto_priority"}
        assert ",width=640,height=360 ! " in descricao_pipeline(ConfigCameraGst(**cam))
    with pytest.raises(ValueError):
        m.abre_camera("gst_cpu", {"decodificador": "nvjpegdec"})


class ModeloFalso:
    def __init__(self, caminho, **_):
        if caminho.endswith(".engine"):
            raise RuntimeError("engine incompatível")
        self.caminho = caminho
        self.aquecido = None

    def aquece(self, altura, largura):
        self.aquecido = (altura, largura)

    def prever(self, _frame):
        return SimpleNamespace(speed={"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0},
                               keypoints=None, boxes=None)


def test_carrega_modelo_usa_reserva(monkeypatch):
    monkeypatch.setattr(yolo_pose, "YoloPose", ModeloFalso)
    modelo, erro = yolo_pose.carrega_modelo({"caminho": "a.engine", "reserva": "b.pt"}, 720, 1280)
    assert modelo.caminho == "b.pt" and modelo.aquecido == (720, 1280)
    assert erro == "RuntimeError: engine incompatível"
    modelo, erro = yolo_pose.carrega_modelo({"caminho": "b.pt"}, 720, 1280)
    assert modelo.caminho == "b.pt" and erro is None
    with pytest.raises(RuntimeError):
        yolo_pose.carrega_modelo({"caminho": "a.engine"}, 720, 1280)


class CameraFalsa:
    """30 FPS nominais; entrega 1 frame, pula 1, alternando (como uma fila que descarta)."""

    def __init__(self):
        self.propriedades = {"backend": "falso"}
        self.n = 0
        self.fechada = False

    def le(self, marca):
        self.n += 1
        pts = 1000.0 + (self.n + self.n // 2) * (1000.0 / 30)
        marca("captura")
        return np.zeros((4, 4, 3), np.uint8), pts

    def close(self):
        self.fechada = True


class MonitorFalso:
    linhas_ignoradas = 0

    def __init__(self, *_):
        pass

    def start(self):
        pass

    def stop(self):
        return [{"t_mono_s": 0.0, "gpu_pct": 50.0}]


def _prepara(monkeypatch, m, cam):
    monkeypatch.setattr(yolo_pose, "YoloPose", ModeloFalso)
    monkeypatch.setattr(tegrastats, "MonitorTegrastats", MonitorFalso)
    monkeypatch.setattr(m, "abre_camera", lambda _pipeline, _cfg: cam)
    monkeypatch.setattr(m, "_sincronizador", lambda: None)
    monkeypatch.setattr(m, "_memoria_gpu_mb", lambda: None)


def test_roda_com_camera_e_modelo_falsos(monkeypatch, tmp_path):
    m = _script()
    cam = CameraFalsa()
    _prepara(monkeypatch, m, cam)
    chamadas = []
    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: {"exposure_auto_priority": 1})
    monkeypatch.setattr(v4l2_ctrl, "define_controle", lambda _d, nome, v: chamadas.append((nome, v)) or v)
    cfg = {"nome": "t", "pipeline": "gst_hw", "duracao_s": 0.2, "aquecimento_frames": 2,
           "camera": {"dispositivo": "/dev/nao_existe", "fps": 30, "exposure_auto_priority": 0},
           "modelo": {"caminho": "a.engine", "reserva": "b.pt"}}
    res = m.roda(cfg, tmp_path)

    assert chamadas == [("exposure_auto_priority", 0), ("exposure_auto_priority", 1)]  # define e restaura
    assert cam.fechada and res["modelo"] == "b.pt" and "engine incompatível" in res["erro_modelo_principal"]
    n = res["latencia"]["n_frames"]
    assert n > 5 and "pts_ms" not in res["latencia"]["etapas"]
    assert {"captura_ms", "predict_ms", "total_ms", "lat_desde_captura_ms"} <= set(res["latencia"]["etapas"])
    fp = res["frames_perdidos"]
    assert fp["processados"] == n and set(fp["saltos"]) == {1, 2} and 0 < fp["perdidos"] < n
    assert (tmp_path / "frames.csv").exists() and (tmp_path / "tegrastats.csv").exists()
    json.dumps(m.timing.sem_nan(res), allow_nan=False)  # resumo é JSON estrito
    m.imprime_resumo(res)


def test_roda_restaura_controle_se_a_camera_falhar(monkeypatch, tmp_path):
    m = _script()
    _prepara(monkeypatch, m, None)

    def falha(_pipeline, _cfg):
        raise RuntimeError("o pipeline não iniciou")

    monkeypatch.setattr(m, "abre_camera", falha)
    chamadas = []
    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: {"exposure_auto_priority": 1})
    monkeypatch.setattr(v4l2_ctrl, "define_controle", lambda _d, nome, v: chamadas.append(v) or v)
    cfg = {"nome": "t", "pipeline": "gst_hw", "duracao_s": 0.1,
           "camera": {"exposure_auto_priority": 0}, "modelo": {"caminho": "b.pt"}}
    with pytest.raises(RuntimeError):
        m.roda(cfg, tmp_path)
    assert chamadas == [0, 1]


def test_descricao_deepstream():
    from jetpose.capture.deepstream_cam import ConfigDeepStream, descricao_deepstream

    d = descricao_deepstream(ConfigDeepStream(config_infer="/x/config.txt"))
    assert d.count("io-mode=mmap") == 1
    assert " ! nvv4l2decoder mjpeg=1 ! nvvideoconvert copy-hw=2 ! video/x-raw(memory:NVMM),format=NV12 ! mux.sink_0 " in d
    assert "jpegparse" not in d
    assert "nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=1 batched-push-timeout=33333" in d
    assert "nvinfer config-file-path=/x/config.txt ! appsink name=saida" in d
    sem = descricao_deepstream(ConfigDeepStream(config_infer="/x/c.txt", decodificador="nvjpegdec", conversor=""))
    assert " ! nvjpegdec ! video/x-raw(memory:NVMM) ! mux.sink_0 " in sem and "nvvideoconvert" not in sem
    with pytest.raises(ValueError):
        descricao_deepstream(ConfigDeepStream(config_infer="/x/c.txt", decodificador="jpegdec"))


def test_config_deepstream_e_infer():
    from jetpose.capture.deepstream_cam import ConfigDeepStream, descricao_deepstream

    m = _script()
    cfg = m.carrega_config(RAIZ / "configs" / "deepstream" / "yolo11n_pose_c270.yaml")
    assert cfg["pipeline"] == "deepstream" and "modelo" not in cfg
    cam = {k: v for k, v in cfg["camera"].items() if k != "exposure_auto_priority"}
    assert "copy-hw=2" in descricao_deepstream(ConfigDeepStream(**cam, **cfg["deepstream"]))
    infer = (RAIZ / "configs" / "deepstream" / "config_infer_yolo11n_pose.txt").read_text(encoding="utf-8")
    assert Path(cfg["deepstream"]["config_infer"]).name == "config_infer_yolo11n_pose.txt"
    for linha in ("network-mode=2", "batch-size=1", "onnx-file=yolo11n-pose.onnx",
                  "parse-bbox-instance-mask-func-name=NvDsInferParseYoloPose",
                  "crop-objects-to-roi-boundary=1"):  # sem ela, pessoa cortada pela borda de baixo some
        assert linha in infer.splitlines()


def _lote_falso(buf_pts_ns, largura=1280, altura=720, n_frames=1, poses=()):
    """NvDsBatchMeta -> GList -> NvDsFrameMeta [-> GList -> NvDsObjectMeta -> 51 floats] montados na
    memória, como o DeepStream monta. poses = [(confiança, 17×3 na escala da rede 640×640)].
    Todos os objetos da tupla devolvida precisam ficar vivos enquanto o endereço for usado."""
    from jetpose.capture import nvds_meta as nm

    vivos = []
    proximo = 0
    for conf, kp in reversed(poses):
        dados = (ctypes.c_float * 51)(*np.asarray(kp, np.float32).ravel())
        obj = nm.ObjectMeta(confidence=conf)
        obj.mask_params = nm.MaskParams(data=ctypes.addressof(dados), size=51 * 4, width=640, height=640)
        no_obj = nm.GList(data=ctypes.addressof(obj), next=proximo)
        proximo = ctypes.addressof(no_obj)
        vivos += [dados, obj, no_obj]
    fm = nm.FrameMeta(frame_num=7, buf_pts=buf_pts_ns, ntp_timestamp=123,
                      source_frame_width=largura, source_frame_height=altura,
                      num_obj_meta=len(poses), obj_meta_list=proximo)
    no = nm.GList(data=ctypes.addressof(fm))
    lote = nm.BatchMeta(max_frames_in_batch=1, num_frames_in_batch=n_frames,
                        frame_meta_list=ctypes.addressof(no))
    return (lote, no, fm, *vivos)


def test_nvds_meta_layout_e_leitura():
    from jetpose.capture import nvds_meta as nm

    # deslocamentos do nvdsmeta.h do DeepStream 7.1 em 64 bits
    assert nm.BatchMeta.num_frames_in_batch.offset == 44 and nm.BatchMeta.frame_meta_list.offset == 96
    assert (nm.FrameMeta.frame_num.offset, nm.FrameMeta.buf_pts.offset, nm.FrameMeta.ntp_timestamp.offset,
            nm.FrameMeta.source_frame_width.offset, nm.FrameMeta.source_frame_height.offset) == (48, 56, 64, 80, 84)
    vivos = _lote_falso(2_137_537_876)
    info = nm.le_frame_unico(ctypes.addressof(vivos[0]))
    assert info == nm.InfoFrame(7, 2_137_537_876, 123, 1280, 720)
    assert nm.le_frame_unico(None) is None and nm.le_frame_unico(0) is None
    dois = _lote_falso(1, n_frames=2)
    assert nm.le_frame_unico(ctypes.addressof(dois[0])) is None
    assert nm.le_frame_unico(ctypes.addressof(nm.BatchMeta(num_frames_in_batch=1))) is None  # lista vazia


def test_le_frames_lote():
    from jetpose.capture import nvds_meta as nm

    assert nm.FrameMeta.pad_index.offset == 40  # logo depois do NvDsBaseMeta (40 bytes)
    fms = [nm.FrameMeta(pad_index=p, buf_pts=1000 * p, num_obj_meta=p % 2) for p in (2, 0, 1)]
    nos, prox = [], 0
    for fm in reversed(fms):
        no = nm.GList(data=ctypes.addressof(fm), next=prox)
        nos.append(no)
        prox = ctypes.addressof(no)
    lote = nm.BatchMeta(num_frames_in_batch=3, frame_meta_list=prox)
    assert nm.le_frames_lote(ctypes.addressof(lote)) == [
        nm.FrameDoLote(2, 2000, 0), nm.FrameDoLote(0, 0, 0), nm.FrameDoLote(1, 1000, 1)]
    assert nm.le_frames_lote(None) == [] and nm.le_frames_lote(ctypes.addressof(nm.BatchMeta())) == []


def test_nvds_meta_offsets_medidos_na_jetson():
    """Valores impressos por tools/diag_offsets_nvds.c na Jetson (DeepStream 7.1)."""
    from jetpose.capture import nvds_meta as nm

    assert (nm.FrameMeta.num_obj_meta.offset, nm.FrameMeta.obj_meta_list.offset) == (96, 104)
    assert (nm.ObjectMeta.class_id.offset, nm.ObjectMeta.confidence.offset, nm.ObjectMeta.rect_params.offset,
            nm.ObjectMeta.mask_params.offset) == (52, 96, 104, 208)
    assert (nm.MaskParams.data.offset, nm.MaskParams.size.offset, nm.MaskParams.threshold.offset,
            nm.MaskParams.width.offset, nm.MaskParams.height.offset) == (0, 8, 12, 16, 20)
    assert (nm.RectParams.left.offset, nm.RectParams.top.offset, nm.RectParams.width.offset,
            nm.RectParams.height.offset) == (0, 4, 8, 12)
    assert (ctypes.sizeof(nm.RectParams), ctypes.sizeof(nm.MaskParams)) == (104, 24)


def test_keypoints_rede_para_imagem():
    from jetpose.capture.nvds_meta import keypoints_rede_para_imagem

    # 1280×720 -> 640×640: ganho 0,5, faixa vertical (640 − 360) / 2 = 140
    kp = np.array([[[0.0, 140.0, 0.9], [640.0, 500.0, 0.5], [320.0, 320.0, 0.1]]])
    saida = keypoints_rede_para_imagem(kp, (640, 640), (1280, 720))
    assert saida[0, :, :2].tolist() == [[0.0, 0.0], [1280.0, 720.0], [640.0, 360.0]]
    assert saida[0, :, 2].tolist() == pytest.approx([0.9, 0.5, 0.1])
    assert kp[0, 0, 1] == 140.0  # não altera a entrada
    # imagem quadrada do mesmo tamanho da rede: identidade
    assert np.allclose(keypoints_rede_para_imagem(kp, (640, 640), (640, 640)), kp)


def _kp_rede(dx=0.0):
    kp = np.zeros((17, 3), np.float32)
    kp[:, 0] = 100 + 10 * np.arange(17) + dx
    kp[:, 1] = 200 + 5 * np.arange(17)
    kp[:, 2] = 0.8
    return kp


def test_le_poses():
    from jetpose.capture import nvds_meta as nm

    vivos = _lote_falso(1, poses=[(0.9, _kp_rede()), (0.4, _kp_rede(dx=20))])
    kp, confs = nm.le_poses(ctypes.addressof(vivos[0]), (1280, 720))
    assert kp.shape == (2, 17, 3) and confs.tolist() == pytest.approx([0.9, 0.4])
    assert kp[0, 0].tolist() == pytest.approx([200.0, 120.0, 0.8])  # (100 / 0,5, (200 − 140) / 0,5)
    assert kp[1, 0, 0] == pytest.approx(240.0)
    vazio = _lote_falso(1)  # guardar a tupla: os objetos apontados precisam continuar na memória
    kp, confs = nm.le_poses(ctypes.addressof(vazio[0]), (1280, 720))
    assert kp.shape == (0, 17, 3) and confs.shape == (0,)
    assert nm.le_poses(None, (1280, 720)) is None
    sem_mascara = _lote_falso(1, poses=[(0.9, _kp_rede())])
    sem_mascara[3 + 1].mask_params.data = None  # objeto sem keypoints (output-instance-mask=0)
    with pytest.raises(RuntimeError, match="output-instance-mask"):
        nm.le_poses(ctypes.addressof(sem_mascara[0]), (1280, 720))


def test_deepstream_le_usa_o_pts_do_frame_meta():
    """O PTS do buffer (regravado pelo mux) vira pts_mux_ms; o da captura vem do buf_pts."""
    from jetpose.capture.deepstream_cam import CameraDeepStream

    base = 100_000_000_000
    vivos = _lote_falso(2_000_000_000, poses=[(0.9, _kp_rede())])
    buf = type("BufferFalso", (), {"pts": 2_037_700_000})()  # chegou ao mux 37,7 ms depois da captura
    cam = CameraDeepStream.__new__(CameraDeepStream)
    cam._espera_max_s = 1.0
    cam._mux_wh = (1280, 720)
    cam._pipeline = SimpleNamespace(get_base_time=lambda: base)
    cam._lib = SimpleNamespace(gst_buffer_get_nvds_batch_meta=lambda _ptr: ctypes.addressof(vivos[0]))
    cam.puxa = lambda _espera: SimpleNamespace(get_buffer=lambda: buf)
    marcas = []
    ok, pts = cam.le(marcas.append)
    assert ok is True and marcas == ["captura", "keypoints"]
    assert pts == 102_000.0 and cam.pts_mux_ms == pytest.approx(102_037.7)
    kp, confs = cam.poses
    assert confs.tolist() == pytest.approx([0.9])
    assert kp.shape == (1, 17, 3) and kp[0, 0, :2].tolist() == pytest.approx([200.0, 120.0])
    cam._lib = SimpleNamespace(gst_buffer_get_nvds_batch_meta=lambda _ptr: None)  # buffer sem meta
    assert math.isnan(cam.le(marcas.append)[1]) and cam.pts_mux_ms == pytest.approx(102_037.7)
    assert cam.poses == (None, None)


class CameraDeepStreamFalsa(CameraFalsa):
    """Uma pessoa por frame, já em pixels da captura."""

    pts_mux_ms = math.nan
    poses = (None, None)

    def le(self, marca):
        _frame, pts = super().le(marca)
        self.pts_mux_ms = pts + 37.7
        marca("keypoints")
        self.poses = (_kp_rede()[None], np.array([0.9], np.float32))
        return True, pts


def test_roda_deepstream_com_keypoints(monkeypatch, tmp_path):
    m = _script()
    cam = CameraDeepStreamFalsa()
    cam.propriedades["config_infer"] = "/x/config.txt"
    _prepara(monkeypatch, m, cam)
    cfg = {"nome": "t", "pipeline": "deepstream", "duracao_s": 0.2, "aquecimento_frames": 2,
           "camera": {"dispositivo": "/dev/nao_existe", "fps": 30},
           "deepstream": {"config_infer": "/x/config.txt"}}
    res = m.roda(cfg, tmp_path)
    assert res["modelo"] == "/x/config.txt" and res["erro_modelo_principal"] is None
    assert set(res["latencia"]["etapas"]) == {"captura_ms", "keypoints_ms", "total_ms", "lat_desde_captura_ms",
                                              "lat_desde_mux_ms"}  # pts_mux_ms é timestamp, não etapa
    cabecalho = (tmp_path / "frames.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"pts_ms", "pts_mux_ms", "lat_desde_captura_ms", "lat_desde_mux_ms"} <= set(cabecalho)
    assert res["frames_perdidos"]["perdidos"] > 0 and cam.fechada
    linhas = (tmp_path / "keypoints.csv").read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 1 + 17 * res["latencia"]["n_frames"]  # 1 pessoa × 17 pontos por frame
    assert "n_pessoas" in cabecalho


def test_descricoes_lendo_arquivo():
    from jetpose.capture.deepstream_cam import ConfigDeepStream, descricao_deepstream
    from jetpose.capture.gst_cam import fonte

    assert fonte("/dev/video0", 1280, 720, 30).startswith("v4l2src device=/dev/video0 io-mode=mmap ! ")
    arq = fonte("/dev/video0", 1280, 720, 30, "/d/c270.mkv")
    assert arq == "filesrc location=/d/c270.mkv ! matroskademux ! image/jpeg,width=1280,height=720"
    hw = descricao_pipeline(ConfigCameraGst(arquivo="/d/c270.mkv", saida_largura=640, saida_altura=360))
    assert hw.startswith("filesrc location=/d/c270.mkv ! matroskademux ! ") and "v4l2src" not in hw
    assert "max-buffers=1 drop=false" in hw  # do arquivo, nenhum frame é descartado
    assert "drop=true" in descricao_pipeline(ConfigCameraGst())  # da câmera, continua descartando
    ds = descricao_deepstream(ConfigDeepStream(config_infer="/x/c.txt", arquivo="/d/c270.mkv"))
    assert ds.startswith("filesrc location=/d/c270.mkv") and "live-source=0" in ds and "drop=false" in ds
    ao_vivo = descricao_deepstream(ConfigDeepStream(config_infer="/x/c.txt"))
    assert "live-source=1" in ao_vivo and "drop=true" in ao_vivo


class CameraArquivoFalsa(CameraFalsa):
    """Arquivo com 40 frames: depois do aquecimento (2), acaba no 41º."""

    def le(self, marca):
        if self.n >= 40:
            from jetpose.capture.gst_cam import FimDoStream

            raise FimDoStream("fim do arquivo")
        return super().le(marca)


def test_roda_lendo_arquivo_ate_o_fim(monkeypatch, tmp_path):
    m = _script()
    cam = CameraArquivoFalsa()
    _prepara(monkeypatch, m, cam)
    chamadas = []
    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: chamadas.append("le") or {})
    monkeypatch.setattr(v4l2_ctrl, "define_controle", lambda *_a: chamadas.append("define"))
    cfg = {"nome": "t", "pipeline": "gst_hw", "duracao_s": 60, "aquecimento_frames": 2,
           "camera": {"dispositivo": "/dev/nao_existe", "fps": 30, "exposure_auto_priority": 0,
                      "arquivo": "/d/c270.mkv"},
           "modelo": {"caminho": "b.pt"}}
    t0 = __import__("time").monotonic()
    res = m.roda(cfg, tmp_path)
    assert __import__("time").monotonic() - t0 < 10  # parou no fim do arquivo, não nos 60 s
    assert res["fonte"] == "arquivo" and res["latencia"]["n_frames"] == 38 and cam.fechada
    assert chamadas == []  # a câmera não foi tocada
    assert res["latencia"]["etapas"]["lat_desde_captura_ms"]["n"] == 0  # latência não se aplica
    assert res["controles_camera"]["antes"] == {}


def test_roda_camera_eos_continua_sendo_erro(monkeypatch, tmp_path):
    m = _script()
    _prepara(monkeypatch, m, CameraArquivoFalsa())
    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: {})
    cfg = {"nome": "t", "pipeline": "gst_hw", "duracao_s": 60, "aquecimento_frames": 2,
           "camera": {"dispositivo": "/dev/nao_existe", "fps": 30}, "modelo": {"caminho": "b.pt"}}
    from jetpose.capture.gst_cam import FimDoStream

    with pytest.raises(FimDoStream):
        m.roda(cfg, tmp_path)


def _grava():
    spec = importlib.util.spec_from_file_location("grava_camera", RAIZ / "scripts" / "grava_camera.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grava_camera(tmp_path):
    from datetime import datetime

    g = _grava()
    cfg = g.carrega_config(RAIZ / "configs" / "captura" / "c270_60s.yaml")
    assert cfg["segundos"] == 60 and cfg["exposure_auto_priority"] == 0
    d = g.descricao_gravacao(cfg, Path("/d/x.mkv"))
    assert d == ("v4l2src device=/dev/video0 io-mode=mmap num-buffers=1800 ! "
                 "image/jpeg,width=1280,height=720,framerate=30/1 ! matroskamux ! filesink location=/d/x.mkv")
    assert "jpegparse" not in d and "enc" not in d  # sem recodificar
    cfg["saida"] = str(tmp_path)
    agora = datetime(2026, 11, 19, 15, 0, 0)
    mkv, meta = g.caminhos(cfg, agora)
    assert mkv.name == "c270_mjpeg_20261119_150000.mkv" and meta.suffix == ".json"
    mkv.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        g.caminhos(cfg, agora)  # nunca sobrescreve
    (tmp_path / "ruim.yaml").write_text("nome: x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        g.carrega_config(tmp_path / "ruim.yaml")


def test_configs_opencv_engine():
    m = _script()
    base = m.carrega_config(RAIZ / "configs" / "pipelines" / "baseline.yaml")
    eng = m.carrega_config(RAIZ / "configs" / "pipelines" / "opencv_engine.yaml")
    buf1 = m.carrega_config(RAIZ / "configs" / "pipelines" / "opencv_engine_buf1.yaml")
    assert eng["pipeline"] == buf1["pipeline"] == "baseline" and eng["nome"] != buf1["nome"] != base["nome"]
    assert eng["modelo"]["caminho"].endswith(".engine") and base["modelo"]["caminho"].endswith(".pt")
    assert eng["camera"] == base["camera"] and buf1["camera"] == {**eng["camera"], "buffers": 1}  # só o buffer muda
    assert eng["modelo"] == buf1["modelo"] == {**base["modelo"], "caminho": eng["modelo"]["caminho"]}


def test_primeira_amostra_e_solta():
    """Guardar a 1ª amostra prende um buffer do pool durante toda a medição ."""
    from jetpose.capture.gst_cam import PipelineGst

    p = PipelineGst.__new__(PipelineGst)
    p.primeira_amostra = object()
    p.solta_primeira_amostra()
    assert p.primeira_amostra is None
    for modulo in ("gst_cam.py", "deepstream_cam.py"):
        assert "self.solta_primeira_amostra()" in (RAIZ / "src/jetpose/capture" / modulo).read_text(encoding="utf-8")


def _objeto_vitpose(conf, caixa, hm, gie=2, meio=False):
    """NvDsObjectMeta (buffer de 512 bytes) -> GList -> NvDsUserMeta -> NvDsInferTensorMeta -> heatmaps, como o nvinfer
    secundário monta com output-tensor-meta=1. Devolve (endereço do objeto, objetos a manter vivos)."""
    from jetpose.capture import nvds_meta as nm

    dados_np = np.ascontiguousarray(hm.astype(np.float16 if meio else np.float32))
    dados = (ctypes.c_byte * dados_np.nbytes).from_buffer_copy(dados_np.tobytes())
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(dados))
    camada = nm.LayerInfo(dataType=nm.TIPO_HALF if meio else nm.TIPO_FLOAT)
    camada.inferDims.numDims = 3
    camada.inferDims.d[:3] = hm.shape
    tm = nm.TensorMeta(unique_id=gie, num_output_layers=1, output_layers_info=ctypes.addressof(camada),
                       out_buf_ptrs_host=ctypes.addressof(ptrs))
    um = nm.UserMeta(user_meta_data=ctypes.addressof(tm))
    um.base_meta.meta_type = nm.TENSOR_OUTPUT_META
    no_um = nm.GList(data=ctypes.addressof(um))
    buf = (ctypes.c_byte * 512)()
    obj = nm.ObjectMeta.from_buffer(buf)
    obj.confidence = conf
    obj.rect_params.left, obj.rect_params.top, obj.rect_params.width, obj.rect_params.height = caixa
    ctypes.c_void_p.from_buffer(buf, nm.OBJ_USER_META_LIST).value = ctypes.addressof(no_um)
    return ctypes.addressof(buf), [dados, ptrs, camada, tm, um, no_um, buf]


@pytest.mark.parametrize("meio", [False, True])
def test_le_poses_vitpose(meio):
    from jetpose.capture import nvds_meta as nm

    hm = np.zeros((17, 64, 48), np.float32)
    hm[:, 10, 20] = 0.5
    hm[3, 40, 5] = 0.75
    a1, v1 = _objeto_vitpose(0.9, (100.0, 50.0, 96.0, 128.0), hm, meio=meio)
    a2, v2 = _objeto_vitpose(0.4, (0.0, 0.0, 48.0, 64.0), hm, gie=3, meio=meio)  # tensor de outro gie: fica de fora
    no2 = nm.GList(data=a2)
    no1 = nm.GList(data=a1, next=ctypes.addressof(no2))
    fm = nm.FrameMeta(num_obj_meta=2, obj_meta_list=ctypes.addressof(no1))
    no_fm = nm.GList(data=ctypes.addressof(fm))
    lote = nm.BatchMeta(num_frames_in_batch=1, frame_meta_list=ctypes.addressof(no_fm))
    kp, confs = nm.le_poses_vitpose(ctypes.addressof(lote))
    assert kp.shape == (1, 17, 3) and confs.tolist() == pytest.approx([0.9])
    assert kp[0, 0].tolist() == pytest.approx([100 + 20 * 2, 50 + 10 * 2, 0.5])
    assert kp[0, 3].tolist() == pytest.approx([100 + 5 * 2, 50 + 40 * 2, 0.75])
    assert nm.le_tensor_objeto(a2, gie=2) is None and nm.le_tensor_objeto(a2, gie=3).shape == (17, 64, 48)
    del v1, v2


def test_offsets_tensor_medidos_na_jetson():
    """Valores impressos por tools/diag_offsets_tensor.c na Jetson (DeepStream 7.1)."""
    from jetpose.capture import nvds_meta as nm

    assert (nm.OBJ_USER_META_LIST, nm.TENSOR_OUTPUT_META, nm.TIPO_FLOAT, nm.TIPO_HALF) == (472, 12, 0, 1)
    assert nm.UserMeta.user_meta_data.offset == 40 and nm.BaseMeta.meta_type.offset == 8
    assert (nm.TensorMeta.unique_id.offset, nm.TensorMeta.num_output_layers.offset, nm.TensorMeta.output_layers_info.offset,
            nm.TensorMeta.out_buf_ptrs_host.offset, nm.TensorMeta.out_buf_ptrs_dev.offset) == (0, 4, 8, 16, 24)
    assert (nm.LayerInfo.dataType.offset, nm.LayerInfo.inferDims.offset, nm.LayerInfo.bindingIndex.offset,
            nm.LayerInfo.layerName.offset, nm.LayerInfo.buffer.offset, nm.LayerInfo.isInput.offset) == (0, 4, 44, 48, 56, 64)
    assert (nm.InferDims.d.offset, nm.InferDims.numElements.offset) == (4, 36)
    assert (ctypes.sizeof(nm.LayerInfo), ctypes.sizeof(nm.InferDims), ctypes.sizeof(nm.UserMeta)) == (72, 40, 48)
