import numpy as np
import pytest

from jetpose.pose.heatmaps import keypoints_de_heatmaps


def test_keypoints_de_heatmaps():
    hm = np.zeros((3, 64, 48), np.float32)
    hm[0, 10, 20] = 0.9                      # máximo isolado: sem deslocamento
    hm[1, 32, 24] = 0.8
    hm[1, 32, 25] = 0.5                      # vizinho à direita maior: +0,25 em x
    hm[1, 31, 24] = 0.3                      # vizinho de cima maior que o de baixo: −0,25 em y
    hm[2, 0, 47] = 0.7                       # na borda: sem deslocamento
    kp = keypoints_de_heatmaps(hm, (100.0, 50.0, 96.0, 128.0))  # caixa 96×128 = 2 px por célula
    assert kp[0].tolist() == pytest.approx([100 + 20 * 2, 50 + 10 * 2, 0.9])
    assert kp[1].tolist() == pytest.approx([100 + 24.25 * 2, 50 + 31.75 * 2, 0.8])
    assert kp[2].tolist() == pytest.approx([100 + 47 * 2, 50, 0.7])
    udp = keypoints_de_heatmaps(hm, (100.0, 50.0, 94.0, 126.0), udp=True)  # 94 / 47 = 2, 126 / 63 = 2
    assert udp[2].tolist() == pytest.approx([100 + 47 * 2, 50, 0.7])
    assert kp.dtype == np.float32 and kp.shape == (3, 3)
