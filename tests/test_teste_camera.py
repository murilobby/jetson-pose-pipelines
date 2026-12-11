import csv
import importlib.util
from pathlib import Path

import pytest

from jetpose.capture import v4l2_ctrl

RAIZ = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("teste_camera", RAIZ / "scripts" / "teste_camera.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_ordem_e_descricao(tmp_path):
    m = _script()
    cfg = m.carrega_config(RAIZ / "configs" / "captura" / "exposicao_c270.yaml")
    assert m.ordem(cfg["prioridades"], cfg["repeticoes"]) == [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
    d = m.descricao(cfg)
    assert d.startswith("v4l2src device=/dev/video0 io-mode=mmap ! image/jpeg,width=1280,height=720,framerate=30/1 ! ")
    assert "drop=false" in d and "jpegdec" not in d and "filesink" not in d  # não decodifica nem grava imagem
    ruim = tmp_path / "c.yaml"
    ruim.write_text("nome: x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        m.carrega_config(ruim)


def test_metricas():
    m = _script()
    regular = [1000 + i * 100 / 3 for i in range(301)]  # 10 s a 30 FPS
    r = m.metricas(regular, list(range(301)), 30)
    assert r["fps_medio"] == pytest.approx(30.0) and r["fps_min_1s"] in (30, 31, 29)
    assert r["dt_desvio_ms"] == pytest.approx(0, abs=1e-6) and r["intervalos_longos"] == 0
    assert r["frames_perdidos_driver"] == 0
    escuro = [i * 1000 / 15 for i in range(151)]  # 10 s a 15 FPS: todo intervalo é longo
    r = m.metricas(escuro, list(range(151)), 30)
    assert r["fps_medio"] == pytest.approx(15.0) and 14 <= r["fps_min_1s"] <= 16 and r["intervalos_longos"] == 150
    # metade a 30 FPS e metade a 15 (câmera coberta no meio): a média esconde, o mínimo mostra
    misto = [i * 100 / 3 for i in range(150)]
    misto += [misto[-1] + (k + 1) * 1000 / 15 for k in range(75)]
    r = m.metricas(misto, list(range(225)), 30)
    assert 20 < r["fps_medio"] < 25 and r["fps_min_1s"] <= 16 and r["dt_max_ms"] == pytest.approx(1000 / 15)
    com_perda = m.metricas([0, 33, 133, 166], [5, 6, 9, 10], 30)
    assert com_perda["frames_perdidos_driver"] == 2 and com_perda["intervalos_longos"] == 1
    assert m.metricas([1.0], [0], 30) == {"n_frames": 1}


def test_roda_fixa_e_restaura_o_controle(monkeypatch, tmp_path):
    m = _script()
    estado = {"exposure_auto_priority": 1, "exposure_absolute": 88, "gain": 64}
    usados = []

    def define(_d, nome, valor):
        estado[nome] = valor
        return valor

    def captura(_cfg):
        usados.append(estado["exposure_auto_priority"])  # já fixado quando a câmera abre
        fps = 30 if estado["exposure_auto_priority"] == 0 else 15
        return [(1000 * i / fps, i) for i in range(3 * fps)]

    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: dict(estado))
    monkeypatch.setattr(v4l2_ctrl, "define_controle", define)
    monkeypatch.setattr(m, "captura", captura)
    cfg = m.carrega_config(RAIZ / "configs" / "captura" / "exposicao_c270.yaml")
    linhas = m.roda(cfg, "escuro", tmp_path)
    assert usados == [0, 1, 0, 1, 0, 1] and estado["exposure_auto_priority"] == 1  # restaurado
    assert all(x["prioridade_antes"] == 1 and x["prioridade_depois"] == 1 for x in linhas)
    assert {x["exposure_auto_priority"]: round(x["fps_medio"]) for x in linhas} == {0: 30, 1: 15}
    with open(tmp_path / "resumo.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 6
    with open(tmp_path / "frames.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3 * (90 + 45)


def test_roda_restaura_se_a_captura_falhar(monkeypatch, tmp_path):
    m = _script()
    estado = {"exposure_auto_priority": 1}
    monkeypatch.setattr(v4l2_ctrl, "le_controles", lambda _d: dict(estado))
    monkeypatch.setattr(v4l2_ctrl, "define_controle", lambda _d, n, v: estado.__setitem__(n, v) or v)

    def falha(_cfg):
        raise RuntimeError("o pipeline travou")

    monkeypatch.setattr(m, "captura", falha)
    cfg = m.carrega_config(RAIZ / "configs" / "captura" / "exposicao_c270.yaml")
    with pytest.raises(RuntimeError):
        m.roda(cfg, "claro", tmp_path)
    assert estado["exposure_auto_priority"] == 1
