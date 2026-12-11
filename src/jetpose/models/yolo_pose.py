"""YOLO-pose via Ultralytics (.pt ou .engine). Só para testes (AGPL-3.0)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


class YoloPose:
    def __init__(self, caminho: str, imgsz: int = 640, conf: float = 0.25,
                 device: int | str = 0, half: bool = False) -> None:
        p = Path(caminho).expanduser()
        if not p.is_file():
            # Caminho explícito: evita o download automático do Ultralytics.
            raise FileNotFoundError(f"modelo não encontrado: {p}")
        from ultralytics import YOLO

        self.caminho = str(p)
        self.modelo = YOLO(self.caminho, task="pose")
        self.imgsz, self.conf, self.device, self.half = imgsz, conf, device, half

    def prever(self, frame: Any) -> Any:
        return self.modelo.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                   half=self.half, verbose=False)[0]

    def aquece(self, altura: int, largura: int) -> None:
        """1ª inferência num frame preto: é aqui que um .engine incompatível falha."""
        import numpy as np

        self.prever(np.zeros((altura, largura, 3), dtype=np.uint8))


def carrega_modelo(cfg: dict[str, Any], altura: int, largura: int) -> tuple[YoloPose, str | None]:
    """Carrega cfg['caminho'] e faz uma inferência de teste. Se falhar e houver cfg['reserva'],
    usa a reserva. Devolve (modelo, erro do principal ou None)."""
    opcoes = {"imgsz": cfg.get("imgsz", 640), "conf": cfg.get("conf", 0.25),
              "device": cfg.get("device", 0), "half": cfg.get("half", False)}
    try:
        modelo = YoloPose(cfg["caminho"], **opcoes)
        modelo.aquece(altura, largura)
        return modelo, None
    except Exception as e:  # TensorRT/Ultralytics levantam tipos variados
        if not cfg.get("reserva"):
            raise
        erro = f"{type(e).__name__}: {e}"
    modelo = YoloPose(cfg["reserva"], **opcoes)
    modelo.aquece(altura, largura)
    return modelo, erro


def tempos_ultralytics(resultado: Any) -> dict[str, float | None]:
    """Tempos internos do Ultralytics (ms por imagem)."""
    s = getattr(resultado, "speed", None) or {}
    return {"ul_pre_ms": s.get("preprocess"), "ul_modelo_ms": s.get("inference"),
            "ul_pos_ms": s.get("postprocess")}


def extrai_pose(resultado: Any) -> tuple[Any, Any]:
    """(keypoints n×K×3 [x, y, conf], conf das caixas n) como numpy; vazios se nada detectado."""
    import numpy as np

    kp = getattr(resultado, "keypoints", None)
    caixas = getattr(resultado, "boxes", None)
    if kp is None or caixas is None or len(caixas) == 0:
        return np.zeros((0, 0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    dados = kp.data.cpu().numpy()
    if dados.shape[-1] == 2:  # modelo sem visibilidade: conf = NaN
        dados = np.concatenate([dados, np.full(dados.shape[:-1] + (1,), np.nan, np.float32)], -1)
    return dados, caixas.conf.cpu().numpy()


def keypoints_para_linhas(frame: int, pts_ms: float, kp: Sequence[Sequence[Sequence[float]]],
                          conf_caixas: Sequence[float]) -> list[dict[str, Any]]:
    """Formato longo: uma linha por (pessoa, keypoint)."""
    linhas = []
    for i, pessoa in enumerate(kp):
        for k, ponto in enumerate(pessoa):
            linhas.append({"frame": frame, "pts_ms": pts_ms, "pessoa": i,
                           "conf_pessoa": float(conf_caixas[i]), "kp": k, "x": float(ponto[0]),
                           "y": float(ponto[1]), "conf": float(ponto[2])})
    return linhas
