import csv
import math

import numpy as np

from jetpose.bench.timing import (
    Medidor,
    frames_perdidos,
    percentil,
    resumo,
    resumo_serie,
    salva_csv,
    sem_nan,
)


def test_percentil_igual_numpy():
    xs = [3.0, 1.0, 7.5, 2.0, 10.0, 4.0]
    for p in (0, 25, 50, 95, 100):
        assert math.isclose(percentil(xs, p), float(np.percentile(xs, p)))
    assert math.isnan(percentil([], 50))
    assert percentil([None, float("nan"), 2.0], 50) == 2.0


def test_resumo_serie():
    r = resumo_serie([1, 2, 3, 4, None])
    assert r["n"] == 4 and r["media"] == 2.5 and r["max"] == 4


def test_medidor_com_relogio_falso():
    tempos = iter([0, 5_000_000, 7_000_000, 20_000_000,  # frame 0: captura 5 ms, decod 2, modelo 13
                   100_000_000, 104_000_000])             # frame 1: captura 4 ms
    sincs = []
    m = Medidor(sincronizar=lambda: sincs.append(1), relogio=lambda: next(tempos))
    m.inicio()
    m.marca("captura")
    m.marca("decod")
    m.marca("modelo", sincronizar=True)
    l0 = m.fim(frame=0)
    assert (l0["captura_ms"], l0["decod_ms"], l0["modelo_ms"], l0["total_ms"]) == (5, 2, 13, 20)
    assert sincs == [1] and l0["frame"] == 0
    m.inicio()
    m.marca("captura")
    m.fim(frame=1)
    r = resumo(m.linhas)
    assert r["n_frames"] == 2 and math.isclose(r["fps"], 10.0)
    assert r["etapas"]["captura_ms"]["media"] == 4.5
    assert r["etapas"]["modelo_ms"]["n"] == 1


def test_marca_sem_inicio():
    m = Medidor()
    try:
        m.marca("x")
    except RuntimeError:
        return
    raise AssertionError("deveria falhar")


def test_salva_csv_uniao_de_colunas(tmp_path):
    caminho = tmp_path / "x.csv"
    salva_csv([{"a": 1, "b": 2}, {"a": 3, "c": 4}], caminho)
    with open(caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert list(linhas[0]) == ["a", "b", "c"]
    assert linhas[1] == {"a": "3", "b": "", "c": "4"}


def test_frames_perdidos():
    p = 1000 / 30
    r = frames_perdidos([0, p, 3 * p, 4 * p, None, float("nan"), 7 * p], 30)
    assert r["processados"] == 5 and r["perdidos"] == 3 and r["saltos"] == {1: 2, 2: 1, 3: 1}
    assert math.isclose(r["pct_processado"], 62.5)
    assert frames_perdidos([0, p * 1.4, p * 2.4], 30)["perdidos"] == 0  # jitter não conta
    vazio = frames_perdidos([], 30)
    assert vazio["perdidos"] == 0 and math.isnan(vazio["pct_processado"])


def test_resumo_ignora_timestamps_e_sem_nan():
    linhas = [{"t_inicio_s": 0.0, "total_ms": 10.0, "pts_ms": 5e9, "lat_desde_captura_ms": float("nan")},
              {"t_inicio_s": 0.1, "total_ms": 12.0, "pts_ms": 5e9 + 33, "lat_desde_captura_ms": float("nan")}]
    r = resumo(linhas)
    assert "pts_ms" not in r["etapas"] and r["etapas"]["total_ms"]["media"] == 11.0
    limpo = sem_nan(r)
    assert limpo["etapas"]["lat_desde_captura_ms"]["media"] is None
    assert sem_nan({"a": [1.0, float("inf")], "b": "x"}) == {"a": [1.0, None], "b": "x"}
