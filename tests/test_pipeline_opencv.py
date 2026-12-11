import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

from jetpose.capture.opencv_cam import fourcc_texto
from jetpose.models.yolo_pose import keypoints_para_linhas, tempos_ultralytics

RAIZ = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("roda_pipeline", RAIZ / "scripts" / "roda_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fourcc():
    v = ord("M") | ord("J") << 8 | ord("P") << 16 | ord("G") << 24
    assert fourcc_texto(float(v)) == "MJPG"


def test_keypoints_formato_longo():
    kp = [[[10, 20, 0.9], [11, 21, 0.1]], [[30, 40, 0.5], [31, 41, 0.6]]]
    linhas = keypoints_para_linhas(7, 123.5, kp, [0.8, 0.4])
    assert len(linhas) == 4
    assert linhas[3] == {"frame": 7, "pts_ms": 123.5, "pessoa": 1, "conf_pessoa": 0.4, "kp": 1,
                         "x": 31.0, "y": 41.0, "conf": 0.6}
    assert keypoints_para_linhas(0, 0.0, [], []) == []


def test_tempos_ultralytics():
    r = SimpleNamespace(speed={"preprocess": 1.0, "inference": 20.0, "postprocess": 2.0})
    assert tempos_ultralytics(r) == {"ul_pre_ms": 1.0, "ul_modelo_ms": 20.0, "ul_pos_ms": 2.0}
    assert tempos_ultralytics(object())["ul_modelo_ms"] is None


def test_latencia_desde_captura():
    m = _script()
    assert math.isclose(m.latencia_desde_captura(10.050, 10_000.0), 50.0)
    assert math.isnan(m.latencia_desde_captura(10.0, 0.0))          # sem timestamp
    assert math.isnan(m.latencia_desde_captura(10.0, 20_000.0))     # no futuro
    assert math.isnan(m.latencia_desde_captura(1e6, 1.0))           # relógio diferente


def test_config_opencv_pt():
    m = _script()
    cfg = m.carrega_config(RAIZ / "configs" / "pipelines" / "opencv_pt.yaml")
    assert cfg["pipeline"] in m.PIPELINES
    assert cfg["camera"]["fourcc"] == "MJPG" and cfg["modelo"]["imgsz"] == 640
