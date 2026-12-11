import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("g++") is None, reason="sem g++")
def test_parser_rtdetr(tmp_path):
    """Lógica do parser do RT-DETR (FP32 e FP16, filtro da classe, caixa ampliada do ViTPose), compilada com um cabeçalho
    mínimo (tests/cpp/); a compilação de verdade, com os cabeçalhos do DeepStream, é na Jetson."""
    exe = tmp_path / "teste"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{RAIZ / 'tests' / 'cpp'}", "-o", str(exe),
                    str(RAIZ / "tests" / "cpp" / "teste_rtdetr.cpp"),
                    str(RAIZ / "src" / "deepstream" / "rtdetr" / "nvdsparsebbox_rtdetr.cpp")], check=True)
    assert subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.strip() == "parser ok"
