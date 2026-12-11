"""Roda um pipeline câmera -> pose por N segundos e salva latências, keypoints, tegrastats e ambiente.

Uso: python scripts/roda_pipeline.py --config configs/pipelines/gst_hw.yaml [--duracao 30]
       [--saida DIR] [--modelo CAMINHO] [--arquivo MKV]
Com --arquivo (MJPEG gravado da câmera por grava_camera.py), mede a vazão máxima: lê todos os frames o
mais rápido possível, sem o limite de 30 FPS da câmera, até o fim do arquivo (ou duracao_s); sem
latência desde a captura e sem mexer nos controles da câmera.
Pipelines: baseline (OpenCV, MJPEG na CPU), gst_hw (GStreamer + decodificador NVIDIA),
gst_cpu (GStreamer + jpegdec), deepstream (inferência dentro do pipeline; keypoints lidos dos metadados).
Nunca salva imagens.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from jetpose.bench import env, tegrastats, timing
from jetpose.bench.timing import latencia_desde_captura
from jetpose.capture.gst_cam import FimDoStream

MAX_FALHAS_SEGUIDAS = 30
DECODIFICADORES = {"gst_hw": ("nvv4l2decoder", "nvjpegdec"), "gst_cpu": ("jpegdec",)}
PIPELINES = ("baseline", *DECODIFICADORES, "deepstream")


def carrega_config(caminho: str | Path) -> dict[str, Any]:
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    obrigatorias = ["nome", "pipeline", "duracao_s", "camera"]
    obrigatorias.append("deepstream" if cfg.get("pipeline") == "deepstream" else "modelo")
    for chave in obrigatorias:
        if chave not in cfg:
            raise ValueError(f"config sem a chave '{chave}': {caminho}")
    return cfg


def abre_camera(pipeline: str, cam_cfg: dict[str, Any]) -> Any:
    if pipeline == "baseline":
        from jetpose.capture.opencv_cam import CameraOpenCV, ConfigCamera

        return CameraOpenCV(ConfigCamera(**cam_cfg))
    if pipeline == "deepstream":
        from jetpose.capture.deepstream_cam import CameraDeepStream, ConfigDeepStream

        return CameraDeepStream(ConfigDeepStream(**cam_cfg))
    from jetpose.capture.gst_cam import CameraGst, ConfigCameraGst

    permitidos = DECODIFICADORES[pipeline]
    cfg = ConfigCameraGst(**{"decodificador": permitidos[0], **cam_cfg})
    if cfg.decodificador not in permitidos:
        raise ValueError(f"pipeline {pipeline} aceita decodificador em {permitidos}, não '{cfg.decodificador}'")
    return CameraGst(cfg)


def _sem_marca(_etapa: str) -> float:
    return 0.0


def _sincronizador() -> Any:
    import torch

    return torch.cuda.synchronize if torch.cuda.is_available() else None


def _memoria_gpu_mb() -> float | None:
    import torch

    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


def _rss_max_mb() -> float | None:
    """Pico de memória do processo (Linux: ru_maxrss em KB). O módulo resource não existe no Windows."""
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def roda(cfg: dict[str, Any], pasta: Path) -> dict[str, Any]:
    from jetpose.capture import v4l2_ctrl
    from jetpose.models.yolo_pose import (
        carrega_modelo,
        extrai_pose,
        keypoints_para_linhas,
        tempos_ultralytics,
    )

    deepstream = cfg["pipeline"] == "deepstream"  # a inferência é do nvinfer: sem modelo no Python
    cam_cfg = dict(cfg["camera"])
    dispositivo = cam_cfg.get("dispositivo", "/dev/video0")
    prioridade = cam_cfg.pop("exposure_auto_priority", None)
    arquivo = cam_cfg.get("arquivo")
    if arquivo:
        prioridade = None  # a câmera não é usada
    fps_nominal = float(cam_cfg.get("fps", 30))
    modelo, erro_modelo = None, None
    if deepstream:
        cam_cfg.update(cfg["deepstream"])
    else:
        modelo, erro_modelo = carrega_modelo(cfg["modelo"], cam_cfg.get("altura", 720),
                                             cam_cfg.get("largura", 1280))
        if erro_modelo:
            print(f"AVISO: modelo principal falhou ({erro_modelo}); usando a reserva {modelo.caminho}")

    controles_antes = {} if arquivo else v4l2_ctrl.le_controles(dispositivo)
    controles_depois: dict[str, int | None] = {}
    medidor = timing.Medidor(sincronizar=None if deepstream else _sincronizador())
    monitor = tegrastats.MonitorTegrastats(cfg.get("tegrastats_intervalo_ms", 250))
    kp_linhas: list[dict[str, Any]] = []
    falhas_total = falhas_seguidas = 0
    cam = None
    # O controle fica gravado na câmera (compartilhada): é restaurado ao sair, depois de fechá-la.
    with v4l2_ctrl.controle_temporario(dispositivo, "exposure_auto_priority", prioridade):
        try:
            cam = abre_camera(cfg["pipeline"], cam_cfg)
            print(f"câmera: {cam.propriedades}")
            escala = tuple(getattr(cam, "escala_xy", (1.0, 1.0)))
            for _ in range(cfg.get("aquecimento_frames", 30)):
                frame, _pts = cam.le(_sem_marca)
                if frame is not None and modelo is not None:
                    modelo.prever(frame)
            monitor.start()
            c0, t0 = time.process_time(), time.monotonic()
            t_fim = t0 + float(cfg["duracao_s"])
            i = 0
            while time.monotonic() < t_fim:
                medidor.inicio()
                try:
                    frame, pts = cam.le(medidor.marca)
                except FimDoStream:
                    if arquivo:
                        break
                    raise
                if frame is None:
                    falhas_total += 1
                    falhas_seguidas += 1
                    if falhas_seguidas >= MAX_FALHAS_SEGUIDAS:
                        raise RuntimeError(f"{MAX_FALHAS_SEGUIDAS} falhas seguidas de captura")
                    continue
                falhas_seguidas = 0
                extras: dict[str, Any] = {}
                if modelo is not None:
                    r = modelo.prever(frame)
                    medidor.marca("predict", sincronizar=True)
                    kp, confs = extrai_pose(r)
                    if escala != (1.0, 1.0) and len(confs):  # volta às coordenadas da captura
                        kp[..., 0] *= escala[0]
                        kp[..., 1] *= escala[1]
                    medidor.marca("saida")
                    extras = {"n_pessoas": len(confs), **tempos_ultralytics(r)}
                    kp_linhas.extend(keypoints_para_linhas(i, pts, kp, confs))
                elif deepstream:
                    kp, confs = cam.poses  # já em pixels da captura
                    if confs is not None:
                        extras = {"n_pessoas": len(confs)}
                        kp_linhas.extend(keypoints_para_linhas(i, pts, kp, confs))
                pts_mux = getattr(cam, "pts_mux_ms", None)  # só o DeepStream: chegada ao nvstreammux
                if pts_mux is not None:
                    extras["pts_mux_ms"] = pts_mux
                linha = medidor.fim(frame=i, pts_ms=pts, **extras)
                # Do arquivo, o PTS é o da gravação, não o da captura: latência não se aplica.
                linha["lat_desde_captura_ms"] = math.nan if arquivo else latencia_desde_captura(linha["t_fim_s"], pts)
                if pts_mux is not None:
                    linha["lat_desde_mux_ms"] = (math.nan if arquivo
                                                 else latencia_desde_captura(linha["t_fim_s"], pts_mux))
                i += 1
            dur = time.monotonic() - t0
            cpu_s = time.process_time() - c0
            if not arquivo:
                controles_depois = v4l2_ctrl.le_controles(dispositivo)  # exposição a que a câmera chegou
        finally:
            amostras = monitor.stop()
            if cam is not None:
                cam.close()

    timing.salva_csv(medidor.linhas, pasta / "frames.csv")
    timing.salva_csv(amostras, pasta / "tegrastats.csv")
    if modelo is not None or deepstream:
        timing.salva_csv(kp_linhas, pasta / "keypoints.csv")
    return {
        "pipeline": cfg["pipeline"],
        "fonte": "arquivo" if arquivo else "camera",
        "camera": cam.propriedades,
        "controles_camera": {"antes": controles_antes, "depois": controles_depois,
                             "exposure_auto_priority_definido": prioridade},
        "modelo": modelo.caminho if modelo is not None else cam.propriedades.get("config_infer"),
        "erro_modelo_principal": erro_modelo,
        "latencia": timing.resumo(medidor.linhas),
        "frames_perdidos": timing.frames_perdidos([x["pts_ms"] for x in medidor.linhas], fps_nominal),
        "tegrastats": tegrastats.resumo(amostras),
        "tegrastats_linhas_ignoradas": monitor.linhas_ignoradas,
        "processo": {"duracao_s": dur, "cpu_s": cpu_s, "cpu_nucleos": cpu_s / dur if dur else None,
                     "rss_max_mb": _rss_max_mb(),
                     "torch_mem_max_mb": None if deepstream else _memoria_gpu_mb()},
        "falhas_captura": falhas_total,
    }


def imprime_resumo(res: dict[str, Any]) -> None:
    lat, tg, pr, fp = res["latencia"], res["tegrastats"], res["processo"], res["frames_perdidos"]
    print(f"modelo: {res['modelo']}")
    print(f"frames={lat['n_frames']} FPS={lat['fps']:.1f} falhas={res['falhas_captura']} "
          f"perdidos={fp['perdidos']} ({fp['pct_processado']:.0f}% processados) saltos={fp['saltos']}")
    for nome, s in lat["etapas"].items():
        if not nome.startswith("ul_"):
            print(f"  {nome:22s} média={s['media']:.1f} p50={s['p50']:.1f} p95={s['p95']:.1f} "
                  f"máx={s['max']:.1f}")
    rss = "n/d" if pr["rss_max_mb"] is None else f"{pr['rss_max_mb']:.0f} MB"
    print(f"processo: CPU={pr['cpu_nucleos']:.2f} núcleos, RSS máx={rss}")
    for campo in ("cpu_media_pct", "gpu_pct", "ram_usada_mb", "pot_vdd_in_mw"):
        if campo in tg:
            print(f"  {campo:15s} média={tg[campo]['media']:.1f} p95={tg[campo]['p95']:.1f} "
                  f"máx={tg[campo]['max']:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--duracao", type=float, help="sobrescreve duracao_s")
    ap.add_argument("--saida", help="sobrescreve saida")
    ap.add_argument("--modelo", help="sobrescreve modelo.caminho")
    ap.add_argument("--arquivo", help="lê o MJPEG gravado (MKV) em vez da câmera: vazão máxima")
    args = ap.parse_args()

    cfg = carrega_config(args.config)
    if args.duracao is not None:
        cfg["duracao_s"] = args.duracao
    if args.saida:
        cfg["saida"] = args.saida
    if args.modelo:
        cfg.setdefault("modelo", {})["caminho"] = args.modelo
    if args.arquivo:
        cfg["camera"]["arquivo"] = args.arquivo
    if cfg["pipeline"] not in PIPELINES:
        sys.exit(f"pipeline '{cfg['pipeline']}' desconhecido (disponíveis: {list(PIPELINES)})")

    pasta = Path(cfg.get("saida", "resultados")).expanduser()
    pasta = pasta / f"{cfg['nome']}_{datetime.now():%Y%m%d_%H%M%S}"
    pasta.mkdir(parents=True, exist_ok=False)
    (pasta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                       encoding="utf-8")
    env.salva_ambiente(pasta / "ambiente_inicio.json")

    res = roda(cfg, pasta)
    env.salva_ambiente(pasta / "ambiente_fim.json")  # torch já importado: registra CUDA/GPU
    (pasta / "resumo.json").write_text(
        json.dumps(timing.sem_nan(res), indent=2, ensure_ascii=False, default=str, allow_nan=False),
        encoding="utf-8")
    print(f"saída: {pasta}")
    imprime_resumo(res)


if __name__ == "__main__":
    main()
