import importlib.util
import json
import math
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compara_intervalo", RAIZ / "scripts" / "compara_intervalo.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def _pose(dx=0.0, conf=0.9):
    xy = np.array([[100 + 25 * (k % 5) + dx, 100 + 40 * (k // 5)] for k in range(17)], np.float32)
    return np.column_stack([xy, np.full(17, conf, np.float32)])


def test_pseudo_gabarito_e_compara():
    ref = _pose()
    ref[0, 2] = 0.2
    gt = ci.pseudo_gabarito(ref, 0.5)
    assert gt[0, 2] == 0 and (gt[1:, 2] == 2).all()
    sem_pose = np.full((17, 3), np.nan, np.float32)
    refs = {1: _pose(), 2: _pose(), 3: sem_pose}
    outro = {1: _pose(), 2: sem_pose}
    linhas = ci.compara(refs, outro, 0.5, {"execucao": "x"})
    assert linhas[0]["oks"] == 1.0 and linhas[0]["tem_pose"] and linhas[0]["erro_px_mediana"] == 0
    assert linhas[1]["oks"] == 0.0 and not linhas[1]["tem_pose"]
    assert math.isnan(linhas[2]["oks"])  # referência sem pose: fora da conta
    r = ci.resume(linhas)
    assert r["frames_validos"] == 2 and r["sem_pose"] == 1 and r["oks"]["min"] == 0.0 and r["frac_oks_0.9"] == 0.5


def test_main_ponta_a_ponta(tmp_path, monkeypatch, capsys):
    def grava(nome, intervalo, dx):
        p = tmp_path / nome
        p.mkdir()
        np.savez_compressed(p / "keypoints.npz", pts_ns=np.array([0, 33_333_333]),
                            kp=np.stack([_pose(dx), _pose(dx)]))
        (p / "resumo.json").write_text(json.dumps({"config": {"intervalo_detector": intervalo,
                                                              "rastreador": "/x/config_tracker_NvDCF_perf.yml"},
                                                   "fps_total": 30.0}))
        return p

    ref, n5 = grava("ref", 0, 0.0), grava("n5", 5, 3.0)
    monkeypatch.setattr("sys.argv", ["x", "--ref", str(ref), "--outros", str(n5), "--saida", str(tmp_path / "s")])
    ci.main()
    res = json.loads((tmp_path / "s" / "intervalo.json").read_text())
    assert set(res["execucoes"]) == {"n0_config_tracker_NvDCF_perf", "n5_config_tracker_NvDCF_perf"}
    assert res["execucoes"]["n0_config_tracker_NvDCF_perf"]["oks"]["media"] == 1.0
    assert 0.9 < res["execucoes"]["n5_config_tracker_NvDCF_perf"]["oks"]["media"] < 1.0
    assert "n5_config_tracker_NvDCF_perf" in capsys.readouterr().out


def test_movimento():
    sem_pose = np.full((17, 3), np.nan, np.float32)
    baixa = _pose(30.0, conf=0.1)
    m = ci.movimento({1: _pose(), 2: _pose(3.0), 3: sem_pose, 4: _pose(10.0), 5: baixa}, 0.5)
    assert m["px_por_frame"]["n"] == 1 and m["px_por_frame"]["p50"] == 3.0  # 2→3 sem pose, 4→5 com confiança baixa
    area = ci.oks.area_gt(ci.pseudo_gabarito(_pose(), 0.5))
    assert math.isclose(m["relativo_a_escala"]["p50"], 3.0 / math.sqrt(area))
    assert ci.movimento({1: _pose()}, 0.5)["px_por_frame"]["n"] == 0
