import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from jetpose.bench import timing

RAIZ = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("resume_execucoes", RAIZ / "scripts" / "resume_execucoes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_energia():
    m = _script()
    t = np.arange(0, 11, 1.0)
    assert m.energia_mj(t, np.full(11, 5000.0), 2.0, 8.0) == pytest.approx(30_000)  # 5 W por 6 s = 30 J
    assert m.energia_mj(t, t * 1000, 2.5, 7.5) == pytest.approx(25_000)  # rampa: média 5 W por 5 s
    assert m.energia_mj(np.array([1.0, 2.0]), np.array([4000.0, 4000.0]), 0.0, 4.0) == pytest.approx(16_000)  # bordas


def _execucao(pasta, fps, mw, n=100, pessoas="0"):
    pasta.mkdir(parents=True)
    timing.salva_csv([{"t_inicio_s": 10 + i / fps, "t_fim_s": 10 + (i + 1) / fps, "lat_desde_captura_ms": 50 + i % 2,
                       "n_pessoas": pessoas} for i in range(n)], pasta / "frames.csv")
    timing.salva_csv([{"t_mono_s": 9 + 0.25 * k, "pot_vdd_in_mw": mw, "gpu_pct": 60, "gpu_mhz": 918,
                       "ram_usada_mb": 2500} for k in range(200)], pasta / "tegrastats.csv")
    (pasta / "resumo.json").write_text(json.dumps({"fonte": "arquivo", "modelo": "/x/m.engine",
                                                   "frames_perdidos": {"perdidos": 0},
                                                   "processo": {"cpu_nucleos": 0.5}}), encoding="utf-8")


def test_resume(tmp_path):
    m = _script()
    for i, fps in enumerate((40, 50, 45)):
        _execucao(tmp_path / "vazao_fixo" / "gst_hw" / f"r{i}", fps, 6000)
    _execucao(tmp_path / "vazao_fixo" / "deepstream" / "r0", 200, 15000, pessoas="1")
    execucoes, linhas = m.resume(tmp_path)
    assert len(execucoes) == 4 and [x["pipeline"] for x in linhas] == ["deepstream", "gst_hw"]
    hw = linhas[1]
    assert hw["n"] == 3 and hw["fps_mediana"] == pytest.approx(45) and hw["fps_min"] == pytest.approx(40)
    assert hw["energia_mj_frame_mediana"] == pytest.approx(6000 / 45) and hw["potencia_w_mediana"] == pytest.approx(6.0)
    assert hw["frames_com_pessoa"] == 0 and linhas[0]["frames_com_pessoa"] == 100
    assert hw["lat_p50_ms_mediana"] == pytest.approx(50.5) and hw["gpu_mhz_mediana"] == 918
    # descarta o aquecimento: só os frames depois de 1 s
    x = m.resume_execucao(tmp_path / "vazao_fixo" / "gst_hw" / "r0", descarta_s=1.0)
    assert x["n_frames"] == 60 and x["fps"] == pytest.approx(40)
    with pytest.raises(ValueError):
        m.resume_execucao(tmp_path / "vazao_fixo" / "gst_hw" / "r0", descarta_s=100)
