import json

from jetpose.bench.env import coleta_ambiente, parse_l4t, parse_meminfo, parse_nvpmodel_q, salva_ambiente


def test_parsers():
    assert parse_l4t("# R36 (release), REVISION: 4.7, GCID: 41206586, BOARD: generic, EABI: aarch64") \
        == "36.4.7"
    assert parse_l4t(None) is None and parse_l4t("lixo") is None
    assert parse_nvpmodel_q("NV Power Mode: 25W\n1\n") == ("25W", 1)
    assert parse_nvpmodel_q(None) == (None, None)
    m = parse_meminfo("MemTotal:        7802576 kB\nMemAvailable:    4668000 kB\nSwapTotal: 3900000 kB\n")
    assert m["ram_total_mb"] == 7619 and m["swap_total_mb"] == 3808 and m["swap_livre_mb"] is None


def test_funciona_fora_da_jetson(tmp_path):
    amb = salva_ambiente(tmp_path / "amb.json", extra={"teste": True})
    assert json.loads((tmp_path / "amb.json").read_text(encoding="utf-8")) == amb
    assert set(coleta_ambiente()) >= {"data_hora", "hostname", "l4t", "modo_energia", "versoes", "opencv"}
    assert "nome" in amb["modo_energia"]
