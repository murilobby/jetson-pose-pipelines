import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("resume_trtexec", RAIZ / "scripts" / "resume_trtexec.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

LOG = """[11/26/2026-14:18:01] [I] Input binding for images with dimensions 1x3x640x640 is created.
[11/26/2026-14:18:01] [I] Output binding for output0 with dimensions 1x56x8400 is created.
[11/26/2026-14:18:18] [I] Throughput: 209.136 qps
[11/26/2026-14:18:18] [I] GPU Compute Time: min = 4.7168 ms, max = 4.79297 ms, mean = 4.77705 ms, median = 4.77734 ms, percentile(90%) = 4.7832 ms, percentile(95%) = 4.78516 ms
[11/26/2026-14:18:18] [I] Total GPU Compute Time: 14.9932 s
"""


def test_le_log():
    d = rt.le_log(LOG)
    assert d["gpu_mediana_ms"] == 4.77734 and d["gpu_p90_ms"] == 4.7832 and d["gpu_min_ms"] == 4.7168
    assert d["vazao_por_s"] == 209.136
    assert d["entrada"] == "images 1x3x640x640" and d["saida"] == "output0 1x56x8400"


def test_freq_e_janela(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("100.0,306000000\n101.0,612000000\nlixo\n110.0,918000000\n115.0,918000000\n120.0,306000000\n")
    a = rt.le_freq(p)
    assert len(a) == 5 and a[0] == (100.0, 306.0)
    r = rt.resumo_freq(a, t0=100.5, t1=116.0, duracao=10.0)
    assert r["clk_tudo_n"] == 3 and r["clk_tudo_min_mhz"] == 612.0
    assert r["clk_janela_n"] == 2 and r["clk_janela_min_mhz"] == 918.0 and r["clk_janela_frac_no_max"] == 1.0
    assert rt.resumo_freq([], 0, 1, 1) == {"clk_tudo_n": 0, "clk_janela_n": 0}


def test_virgula_decimal(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("1795804552,394129,306000000\n1795804552.5,918000000\n1,2,3,4\n")
    assert rt.le_freq(p) == [(1795804552.394129, 306.0), (1795804552.5, 918.0)]
    assert rt.num("1795804552,394129") == 1795804552.394129
