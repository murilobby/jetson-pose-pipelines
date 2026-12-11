import importlib.util
import itertools
from pathlib import Path

import pytest
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def _carrega(nome):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f2 = _carrega("deepstream_fontes")
rm = _carrega("repete_mkv")
CFG = yaml.safe_load((RAIZ / "configs" / "deepstream" / "fontes_yolo11n_pose.yaml").read_text(encoding="utf-8"))


def test_descricao():
    cap = f2.descricao(CFG, 3, "capacidade", "/x/cfg.txt")
    assert "batch-size=3 " in cap and "live-source=0" in cap and "identity" not in cap
    assert cap.count("filesrc location=") == 3 and "mux.sink_2" in cap and "mux.sink_3" not in cap
    assert "c270_mjpeg.mkv " in cap and "nvinfer config-file-path=/x/cfg.txt" in cap
    assert "appsink name=saida sync=false" in cap and "drop=false" in cap
    car = f2.descricao(CFG, 2, "carga", "/x/cfg.txt")
    assert "live-source=1" in car and car.count("identity sync=true ! nvv4l2decoder mjpeg=1") == 2
    assert "_x4.mkv" in car and "batched-push-timeout=33333" in car
    with pytest.raises(ValueError):
        f2.descricao({**CFG, "decodificador": "jpegdec"}, 1, "carga", "x")
    sem = f2.descricao({**CFG, "conversor": "", "decodificador_extra": "num-extra-surfaces=0"}, 2, "capacidade", "x")
    assert "nvvideoconvert" not in sem and sem.count("nvv4l2decoder mjpeg=1 num-extra-surfaces=0 ! mux.sink_") == 2
    menos = f2.descricao({**CFG, "conversor": "nvvideoconvert copy-hw=2 output-buffers=2"}, 1, "capacidade", "x")
    assert "nvv4l2decoder mjpeg=1 ! nvvideoconvert copy-hw=2 output-buffers=2 ! video/x-raw(memory:NVMM),format=NV12 ! mux.sink_0" in menos


def test_engine_da_config(tmp_path):
    c = tmp_path / "cfg.txt"
    c.write_text("[property]\n#model-engine-file=velho.engine\nmodel-engine-file=m_b1.engine\nbatch-size=1\n")
    assert f2.engine_da_config(str(c)) == ((tmp_path / "m_b1.engine").resolve(), 1)
    cfg_repo = RAIZ / "configs" / "deepstream" / "config_infer_yolo11n_pose.txt"
    eng, lote = f2.engine_da_config(str(cfg_repo))
    assert eng.name == "yolo11n-pose.onnx_b1_gpu0_fp16.engine" and lote == 1


def _linhas(n, k, dt=0.01, por_lote=True):
    """k lotes de n imagens; com por_lote, as n imagens de um lote chegam no mesmo instante."""
    out = []
    for j in range(k):
        for f in range(n):
            t = 100.0 + j * dt + (0 if por_lote else f * dt / n)
            out.append({"t_mono_s": t, "fonte": f, "lat_ms": 50.0 + f, "n_obj": 0})
    return out


def test_resumo_capacidade():
    r = f2.resumo_capacidade(_linhas(2, 131), 2, aquec=30)  # 131 lotes de 2 a 100 lotes/s
    assert r["imagens_total"] == 262 and r["duracao_s"] == pytest.approx(1.0)
    assert r["fps_total"] == pytest.approx(200.0) and r["por_fonte"][0]["fps"] == pytest.approx(100.0)
    assert r["por_fonte"][1]["imagens_total"] == 131
    with pytest.raises(RuntimeError):
        f2.resumo_capacidade(_linhas(1, 30), 1, aquec=30)


def test_resumo_carga():
    linhas = _linhas(2, 301, dt=1 / 30)  # 10 s a 30 FPS por fonte
    r = f2.resumo_carga(linhas, 2, descarta_s=5.0)
    assert r["duracao_s"] == pytest.approx(5.0, abs=0.04)
    assert r["por_fonte"][0]["fps"] == pytest.approx(30.0, rel=0.02) and r["fps_total"] == pytest.approx(60.0, rel=0.02)
    assert r["por_fonte"][1]["lat_p50_ms"] == 51.0 and r["latencia_ms"]["p50"] == pytest.approx(50.5)
    assert r["lat_primeira_ms"] == 50.0


def test_janela():
    am = [{"t_mono_s": t, "pot_vdd_in_mw": 1000.0 * t, "temp_gpu_c": 50.0 + t} for t in range(10)]
    j = f2.janela(am, 2, 4)
    assert j["tegrastats_n"] == 3 and j["pot_vdd_in_mw"] == 3000.0 and j["temp_gpu_max_c"] == 54.0
    assert j["gpu_mhz"] is None


def test_pts_repetidos():
    pts = [500, 33_833, 67_166, 100_500]  # ns; período 33,333 µs (escala reduzida)
    novos, periodo = rm.pts_repetidos(pts, 3)
    assert periodo == 33_333 and len(novos) == 12
    assert novos[:4] == [0, 33_333, 66_666, 100_000]
    assert novos[4] == 100_000 + 33_333  # emenda: um período depois da última
    assert all(b > a for a, b in itertools.pairwise(novos))


def test_pts_repetidos_fps():
    novos, periodo = rm.pts_repetidos([0, 32, 70, 101], 2, fps=30)
    assert periodo == 33_333_333 and len(novos) == 8 and novos[-1] == 7 * 33_333_333


def test_junta(tmp_path, capsys):
    import csv
    import json

    (tmp_path / "idle").mkdir()
    (tmp_path / "idle" / "resumo.json").write_text(json.dumps({"modo": "idle", "fontes": 0, "pot_vdd_in_mw": 4600.0}))
    (tmp_path / "c4").mkdir()
    (tmp_path / "c4" / "resumo.json").write_text(json.dumps({
        "modo": "carga", "fontes": 4, "lote_nvinfer": 1, "pot_vdd_in_mw": 10600.0, "fps_total": 120.0,
        "por_fonte": {"0": {"fps": 30.0}, "1": {"fps": 29.0}}, "latencia_ms": {"p50": 38.0, "p95": 40.0},
        "config": {"conversor": "nvvideoconvert copy-hw=2"}}))
    f2.junta(tmp_path)
    with open(tmp_path / "fontes.csv", encoding="utf-8") as f:
        linhas = {r["modo"]: r for r in csv.DictReader(f)}
    c = linhas["carga"]
    assert float(c["acima_idle_mw"]) == 6000.0 and float(c["acima_idle_por_fonte_mw"]) == 1500.0
    assert float(c["fps_fonte_min"]) == 29.0 and float(c["lat_p50_ms"]) == 38.0 and c["conversor"] == "nvvideoconvert copy-hw=2"
    assert linhas["idle"]["acima_idle_mw"] == ""


def test_descricao_detector_vitpose():
    cfg4 = yaml.safe_load((RAIZ / "configs" / "deepstream" / "fontes_detector_vitpose.yaml").read_text(encoding="utf-8"))
    d = f2.descricao(cfg4, 1, "capacidade", cfg4["config_infer"])
    assert "qtdemux ! h264parse ! nvv4l2decoder ! nvvideoconvert" in d and "mjpeg=1" not in d
    assert d.index("config_infer_rfdetr_nano_misto.txt") < d.index("config_infer_vitpose.txt") < d.index("appsink")
    assert "width=1280 height=720" in d
    c = f2.descricao(cfg4, 1, "carga", cfg4["config_infer"])
    assert "h264parse ! identity sync=true ! nvv4l2decoder" in c
    k = f2.descricao({**cfg4, "decodificador_extra": "drop-frame-interval=4"}, 1, "capacidade", cfg4["config_infer"])
    assert "h264parse ! nvv4l2decoder drop-frame-interval=4 ! nvvideoconvert" in k


def test_descricao_intervalo_e_rastreador():
    cfg4 = yaml.safe_load((RAIZ / "configs" / "deepstream" / "fontes_detector_vitpose.yaml").read_text(encoding="utf-8"))
    sem = f2.descricao(cfg4, 1, "capacidade", cfg4["config_infer"])
    assert "interval=" not in sem and "nvtracker" not in sem
    cfg = {**cfg4, "intervalo_detector": 5, "rastreador": "/x/trk.yml", "rastreador_wh": [384, 704]}
    d = f2.descricao(cfg, 1, "capacidade", cfg4["config_infer"])
    assert "config_infer_rfdetr_nano_misto.txt interval=5 ! nvtracker ll-lib-file=" in d
    assert "ll-config-file=/x/trk.yml tracker-width=384 tracker-height=704 ! nvinfer" in d
    assert d.index("interval=5") < d.index("nvtracker") < d.index("config_infer_vitpose.txt")
    with pytest.raises(ValueError):
        f2.descricao({**cfg4, "intervalo_detector": -1}, 1, "capacidade", "x")


def test_caixa_principal():
    import math

    import numpy as np

    assert math.isnan(f2.caixa_principal(None)["conf_max"])
    assert math.isnan(f2.caixa_principal((np.zeros((0, 4)), np.zeros(0)))["caixa_w"])
    c = f2.caixa_principal((np.array([[1, 2, 3, 4], [10, 20, 30, 40]], np.float32), np.array([0.2, 0.7], np.float32)))
    assert c == {"conf_max": pytest.approx(0.7), "caixa_x": 10.0, "caixa_y": 20.0, "caixa_w": 30.0, "caixa_h": 40.0}


def test_pose_principal():
    import numpy as np

    kp, n = f2.pose_principal(None)
    assert n == 0 and np.isnan(kp).all() and kp.shape == (17, 3)
    pequena = np.zeros((17, 3), np.float32)
    pequena[:, 0] = np.linspace(0, 10, 17)
    pequena[:, 1] = np.linspace(0, 10, 17)
    grande = pequena * 5
    kp, n = f2.pose_principal((np.stack([pequena, grande]), np.array([0.9, 0.3])))
    assert n == 2 and kp[16, 0] == 50


def test_fecha_com_prazo():
    import threading

    class Pipe:
        def __init__(self, trava):
            self.trava, self.fechou = trava, False

        def close(self):
            if self.trava:
                threading.Event().wait(5)
            self.fechou = True

    ok = Pipe(False)
    assert f2.fecha_com_prazo(ok, 1.0) and ok.fechou
    assert not f2.fecha_com_prazo(Pipe(True), 0.1)


def test_main_sai_por_os_exit():
    texto = (RAIZ / "scripts" / "deepstream_fontes.py").read_text(encoding="utf-8")
    assert "_PIPELINES.append(pipe)" in texto and texto.rstrip().endswith("os._exit(codigo)  # sem destruir os pipelines guardados em _PIPELINES")
