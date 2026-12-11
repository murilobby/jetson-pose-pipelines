import math
import os

import pytest

from jetpose.bench import tegrastats
from jetpose.bench.tegrastats import parse_linha, resumo

# Linha real da Orin Nano (JetPack 6.2.1, 25W, parada), coletada em 12/11/2026.
PARADA = ("11-12-2026 14:20:08 RAM 2891/7620MB (lfb 47x4MB) SWAP 724/3810MB (cached 0MB) "
          "CPU [0%@1036,0%@1036,0%@1036,0%@1036,0%@729,0%@729] GR3D_FREQ 0% cpu@49.625C "
          "soc2@49.5C soc0@49.562C gpu@49.531C tj@50.906C soc1@50.906C VDD_IN 4614mW/4614mW "
          "VDD_CPU_GPU_CV 480mW/480mW VDD_SOC 1482mW/1482mW")
# Mesmo formato, com carga, núcleos desligados, EMC e frequência da GPU.
CARGA = ("11-12-2026 14:30:00 RAM 4100/7620MB (lfb 10x4MB) SWAP 724/3810MB (cached 0MB) "
         "CPU [35%@1510,20%@1510,off,off,12%@1510,8%@1510] EMC_FREQ 18%@3199 GR3D_FREQ 87%@[918] "
         "cpu@58.1C soc2@55C soc0@56.2C gpu@60.5C tj@61C soc1@61C iwlwifi@-256C "
         "VDD_IN 9800mW/7000mW VDD_CPU_GPU_CV 3900mW/2500mW VDD_SOC 2100mW/1800mW")


def test_linha_parada():
    d = parse_linha(PARADA)
    assert d["ram_usada_mb"] == 2891 and d["ram_total_mb"] == 7620
    assert d["swap_usada_mb"] == 724
    assert [d[f"cpu{i}_mhz"] for i in range(6)] == [1036] * 4 + [729] * 2
    assert d["cpu_media_pct"] == 0 and d["gpu_pct"] == 0
    assert "gpu_mhz" not in d and "emc_pct" not in d
    assert d["temp_cpu_c"] == 49.625 and d["temp_tj_c"] == 50.906
    assert d["pot_vdd_in_mw"] == 4614 and d["pot_vdd_soc_mw"] == 1482


def test_linha_com_carga():
    d = parse_linha(CARGA)
    assert d["cpu2_pct"] is None and d["cpu2_mhz"] is None
    assert math.isclose(d["cpu_media_pct"], (35 + 20 + 12 + 8) / 4)
    assert d["cpu_soma_pct"] == 75
    assert d["gpu_pct"] == 87 and d["gpu_mhz"] == 918
    assert d["emc_pct"] == 18 and d["emc_mhz"] == 3199
    assert d["temp_soc2_c"] == 55 and d["temp_iwlwifi_c"] is None
    assert d["pot_vdd_in_mw"] == 9800  # valor atual, não a média
    assert not any(k.startswith("temp_") and "%" in k for k in d)


def test_campos_faltando_e_lixo():
    d = parse_linha("RAM 2891/7620MB CPU [5%@729]")
    assert d["ram_usada_mb"] == 2891 and d["cpu0_pct"] == 5
    assert "gpu_pct" not in d and "swap_usada_mb" not in d
    assert parse_linha("") is None
    assert parse_linha("tegrastats: erro qualquer") is None


def test_resumo():
    a = [{"t_mono_s": 0.0, **parse_linha(PARADA)}, {"t_mono_s": 0.25, **parse_linha(CARGA)}]
    r = resumo(a)
    assert "t_mono_s" not in r
    assert r["gpu_pct"]["media"] == 43.5 and r["gpu_pct"]["max"] == 87
    assert r["gpu_mhz"]["n"] == 1
    assert r["temp_iwlwifi_c"]["n"] == 0


@pytest.mark.skipif(os.name == "nt", reason="o executável falso usa shebang, que o Windows não roda")
def test_monitor_le_freq_da_gpu_do_devfreq(tmp_path):
    """JetPack 6: a linha traz só 'GR3D_FREQ x%'; a frequência vem do arquivo do devfreq."""
    import sys

    linha = ("11-19-2026 14:50:38 RAM 2208/7620MB (lfb 48x4MB) SWAP 0/3810MB (cached 0MB) "
             "CPU [1%@729,0%@729,0%@729,0%@729,0%@729,0%@729] GR3D_FREQ 37% gpu@49.2C "
             "VDD_IN 4625mW/4625mW VDD_CPU_GPU_CV 477mW/477mW VDD_SOC 1515mW/1515mW")
    falso = tmp_path / "tegrastats_falso"
    falso.write_text(f"#!{sys.executable}\nprint({linha!r}, flush=True)\nprint({linha!r}, flush=True)\n",
                     encoding="utf-8")
    falso.chmod(0o755)
    freq = tmp_path / "cur_freq"
    freq.write_text("612000000\n", encoding="ascii")
    mon = tegrastats.MonitorTegrastats(100, executavel=str(falso), arquivo_freq_gpu=str(freq))
    mon.start()
    mon._thread.join(timeout=10)
    amostras = mon.stop()
    assert len(amostras) == 2 and amostras[0]["gpu_pct"] == 37.0 and amostras[0]["gpu_mhz"] == 612.0
    assert tegrastats.le_mhz(str(tmp_path / "nao_existe")) is None and tegrastats.le_mhz(None) is None
    lixo = tmp_path / "lixo"
    lixo.write_text("abc", encoding="ascii")
    assert tegrastats.le_mhz(str(lixo)) is None
    assert tegrastats.acha_freq_gpu(str(tmp_path / "nada*")) is None
