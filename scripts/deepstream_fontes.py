"""DeepStream com N fontes de vídeo gravado (o mesmo arquivo em todas): quantas câmeras cabem numa Jetson.

Modos:
  capacidade  arquivos o mais rápido possível (live-source=0, sem sincronia): FPS total e por fonte, mJ por frame.
  carga       cada fonte a 30 FPS (identity sync=true antes do decodificador, no lugar da câmera): potência, FPS
              por fonte e latência desde a liberação do frame até o appsink (sem exposição nem USB da câmera).
  idle        só o tegrastats, sem pipeline: linha de base dos watts por câmera.
  junta       lê os resumo.json de uma pasta e grava fontes.csv (watts acima do idle por câmera).
Detector + ViTPose: `intervalo_detector: N` (ou --intervalo) roda o detector em 1 de cada N+1 lotes (`interval` do nvinfer);
`rastreador: <yml>` (ou --rastreador) põe o nvtracker entre o detector e o ViTPose, para haver caixa nos lotes pulados.
--keypoints (1 fonte, com ViTPose) grava keypoints.npz (por frame: PTS, objetos e a pose da maior caixa) para comparar
com N = 0 (scripts/compara_intervalo.py); fica fora das medições de vazão, porque decodificar os heatmaps custa CPU.
Uso: python scripts/deepstream_fontes.py --config configs/deepstream/fontes_yolo11n_pose.yaml --modo capacidade --fontes 4
     python scripts/deepstream_fontes.py --modo junta --pasta resultados/fontes
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from jetpose.bench import env, tegrastats, timing
from jetpose.capture.gst_cam import APPSINK, HARDWARE, NVMM

MODOS = ("capacidade", "carga", "idle", "junta")
RASTREADOR_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
CAMPOS_POT = ("pot_vdd_in_mw", "pot_vdd_cpu_gpu_cv_mw", "pot_vdd_soc_mw", "cpu_soma_pct", "gpu_pct", "gpu_mhz",
              "temp_gpu_c", "ram_usada_mb")


def descricao(cfg: dict[str, Any], n: int, modo: str, config_infer: str) -> str:
    if cfg["decodificador"] not in HARDWARE:
        raise ValueError(f"decodificador '{cfg['decodificador']}' inválido")
    carga = modo == "carga"
    arquivo = Path(cfg["arquivo_carga" if carga else "arquivo_capacidade"]).expanduser().as_posix()
    w, h = cfg["largura"], cfg["altura"]
    ritmo = "identity sync=true ! " if carga else ""
    conv = f"{cfg['conversor']} ! {NVMM},format=NV12 ! " if cfg["conversor"] else ""  # "" = decodificador direto no mux
    if cfg.get("fonte_tipo", "mjpeg") == "h264":  # vídeo H.264 (ex.: gravado de cima, com a pessoa na cena)
        # decodificador_extra também aqui (ex.: drop-frame-interval=4: 1 de cada 4 frames, movimento 4× maior entre frames)
        entrada = f"qtdemux ! h264parse ! {ritmo}nvv4l2decoder {cfg.get('decodificador_extra', '')}".strip()
    else:
        dec = f"{HARDWARE[cfg['decodificador']]} {cfg.get('decodificador_extra', '')}".strip()
        entrada = f"matroskademux ! image/jpeg,width={w},height={h} ! {ritmo}{dec}"
    fontes = " ".join(f"filesrc location={arquivo} ! {entrada} ! {conv}mux.sink_{i}" for i in range(n))
    sgie = (f"nvinfer config-file-path={Path(cfg['config_secundaria']).expanduser().as_posix()} ! "
            if cfg.get("config_secundaria") else "")
    intervalo = int(cfg.get("intervalo_detector") or 0)
    if intervalo < 0:
        raise ValueError("intervalo_detector deve ser ≥ 0")
    trk = ""
    if cfg.get("rastreador"):
        tw, th = cfg.get("rastreador_wh", (w, h))
        trk = (f"nvtracker ll-lib-file={RASTREADOR_LIB} "
               f"ll-config-file={Path(cfg['rastreador']).expanduser().as_posix()} "
               f"tracker-width={tw} tracker-height={th} ! ")
    return (f"nvstreammux name=mux batch-size={n} width={w} height={h} live-source={int(carga)} "
            f"batched-push-timeout={1_000_000 // cfg['fps']} ! "
            f"nvinfer config-file-path={Path(config_infer).expanduser().as_posix()}"
            f"{f' interval={intervalo}' if intervalo else ''} ! {trk}{sgie}"
            f"{APPSINK} max-buffers=4 drop=false {fontes}")


def engine_da_config(config_infer: str) -> tuple[Path | None, int | None]:
    """(model-engine-file, batch-size) da config do nvinfer; o caminho é relativo à pasta da config."""
    caminho = Path(config_infer).expanduser()
    engine, lote = None, None
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        chave, _, valor = linha.strip().partition("=")
        if chave == "model-engine-file":
            engine = (caminho.parent / valor.strip()).resolve()
        elif chave == "batch-size":
            lote = int(valor)
    return engine, lote


def janela(amostras: list[dict[str, Any]], t0: float, t1: float) -> dict[str, float | None]:
    dentro = [a for a in amostras if t0 <= a["t_mono_s"] <= t1]
    saida: dict[str, float | None] = {"tegrastats_n": len(dentro)}
    for c in CAMPOS_POT:
        xs = [a[c] for a in dentro if a.get(c) is not None]
        saida[c] = sum(xs) / len(xs) if xs else None
    saida["temp_gpu_max_c"] = max((a["temp_gpu_c"] for a in dentro if a.get("temp_gpu_c") is not None),
                                  default=None)
    return saida


def resumo_capacidade(linhas: list[dict[str, Any]], n: int, aquec: int) -> dict[str, Any]:
    """Descarta as primeiras aquec × n imagens (ordem de chegada). FPS = imagens que chegaram depois da primeira
    da janela / duração (com lote N, as N imagens de um lote chegam juntas)."""
    resto = linhas[aquec * n:]
    if len(resto) < 2:
        raise RuntimeError(f"poucas imagens depois do aquecimento: {len(resto)}")
    t0, t1 = resto[0]["t_mono_s"], resto[-1]["t_mono_s"]
    depois = [x for x in resto if x["t_mono_s"] > t0]
    por_fonte = {}
    for f in range(n):
        ts = [x["t_mono_s"] for x in depois if x["fonte"] == f]
        por_fonte[f] = {"imagens_total": sum(x["fonte"] == f for x in linhas),
                        "fps": len(ts) / (ts[-1] - t0) if ts else 0.0}
    return {"t0": t0, "t1": t1, "duracao_s": t1 - t0, "imagens_total": len(linhas),
            "fps_total": len(depois) / (t1 - t0), "por_fonte": por_fonte}


def resumo_carga(linhas: list[dict[str, Any]], n: int, descarta_s: float) -> dict[str, Any]:
    inicio = linhas[0]["t_mono_s"]
    t0 = inicio + descarta_s
    dentro = [x for x in linhas if x["t_mono_s"] >= t0]
    if len(dentro) < 2:
        raise RuntimeError("poucas imagens na janela da carga")
    t1 = dentro[-1]["t_mono_s"]
    lat = [x["lat_ms"] for x in dentro]
    por_fonte = {}
    for f in range(n):
        xs = [x for x in dentro if x["fonte"] == f]
        por_fonte[f] = {"fps": len(xs) / (t1 - t0) if xs else 0.0,
                        "lat_p50_ms": timing.percentil([x["lat_ms"] for x in xs], 50) if xs else None}
    return {"t0": t0, "t1": t1, "duracao_s": t1 - t0, "imagens_total": len(linhas), "imagens_janela": len(dentro),
            "fps_total": len(dentro) / (t1 - t0), "lat_primeira_ms": linhas[0]["lat_ms"],
            "latencia_ms": timing.resumo_serie(lat), "por_fonte": por_fonte}


def pose_principal(poses: tuple[Any, Any] | None, n_kp: int = 17) -> tuple[Any, int]:
    """(pose da maior caixa dos keypoints, nº de poses) de le_poses_vitpose; NaN se não houver pose.
    Uma pessoa por câmera: a maior caixa é a pessoa; caixas extras do detector (limiar 0,25) costumam ser menores."""
    import numpy as np

    if poses is None or len(poses[0]) == 0:
        return np.full((n_kp, 3), np.nan, np.float32), 0
    kps = poses[0]
    areas = [(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kps]
    return kps[int(np.argmax(areas))], len(kps)


def caixa_principal(caixas: tuple[Any, Any] | None) -> dict[str, float]:
    """Confiança e caixa (x, y, largura, altura, em pixels do mux) da caixa de maior confiança de le_caixas; NaN se não houver."""
    import numpy as np

    if caixas is None or len(caixas[1]) == 0:
        return dict.fromkeys(("conf_max", "caixa_x", "caixa_y", "caixa_w", "caixa_h"), float("nan"))
    i = int(np.argmax(caixas[1]))
    x, y, w, h = (float(v) for v in caixas[0][i])
    return {"conf_max": float(caixas[1][i]), "caixa_x": x, "caixa_y": y, "caixa_w": w, "caixa_h": h}


# Pipelines nunca destruídos: com o nvtracker, destruir o pipeline (soltar a última referência depois do NULL) não volta
# (pilha pelo faulthandler). Ficam aqui até o fim, e o processo sai por os._exit (ver o fim do arquivo).
_PIPELINES: list[Any] = []


def fecha_com_prazo(pipe: Any, prazo_s: float = 15.0) -> bool:
    """set_state(NULL) numa thread, com prazo (por segurança; o NULL em si voltou nos testes). Devolve se
    fechou."""
    import threading

    t = threading.Thread(target=pipe.close, daemon=True)
    t.start()
    t.join(prazo_s)
    return not t.is_alive()


def roda(cfg: dict[str, Any], n: int, modo: str, config_infer: str, keypoints: bool = False,
         caixas: bool = False) -> tuple[dict[str, Any], list, list, dict[str, Any] | None]:  # VALIDAR-JETSON
    from jetpose.capture import nvds_meta
    from jetpose.capture.gst_cam import FimDoStream, PipelineGst, pts_absoluto_ms

    mon = tegrastats.MonitorTegrastats(cfg["tegrastats_intervalo_ms"])
    if modo == "idle":
        mon.start()
        t_ini = time.monotonic()
        time.sleep(cfg["idle_duracao_s"])
        amostras = mon.stop()
        t0, t1 = t_ini + cfg["idle_descarta_s"], time.monotonic()
        return {"t0": t0, "t1": t1, "duracao_s": t1 - t0, **janela(amostras, t0, t1)}, [], amostras, None
    if keypoints and (n != 1 or not cfg.get("config_secundaria")):
        raise ValueError("--keypoints só com 1 fonte e o ViTPose (config_secundaria)")
    if caixas and n != 1:
        raise ValueError("--caixas só com 1 fonte")
    lib = nvds_meta.carrega_biblioteca()
    linhas: list[dict[str, Any]] = []
    kp_pts: list[int] = []
    kp_poses: list[Any] = []
    mon.start()
    c0 = time.process_time()
    pipe = None
    try:
        pipe = PipelineGst(descricao(cfg, n, modo, config_infer), espera_primeiro_frame_s=120.0)
        base = pipe._pipeline.get_base_time()

        def registra(amostra: Any) -> None:
            t = time.monotonic()
            buf = amostra.get_buffer()  # amostra viva enquanto o meta é lido
            end = nvds_meta.endereco_lote(lib, buf)
            for f in nvds_meta.le_frames_lote(end):
                pts = pts_absoluto_ms(f.buf_pts_ns, base)
                linha = {"t_mono_s": t, "fonte": f.fonte, "pts_rel_ms": f.buf_pts_ns / 1e6,
                         "lat_ms": t * 1000.0 - pts, "n_obj": f.n_objetos}
                if caixas:
                    linha.update(caixa_principal(nvds_meta.le_caixas(end)))
                if keypoints:
                    kp, linha["n_pose"] = pose_principal(nvds_meta.le_poses_vitpose(end, udp=bool(cfg.get("udp"))))
                    kp_pts.append(f.buf_pts_ns)
                    kp_poses.append(kp)
                linhas.append(linha)

        registra(pipe.primeira_amostra)
        pipe.solta_primeira_amostra()
        t_fim = time.monotonic() + cfg["carga_duracao_s"] if modo == "carga" else float("inf")
        while time.monotonic() < t_fim:
            try:
                registra(pipe.puxa(10.0))
            except FimDoStream:
                if modo == "carga":
                    raise
                break
    finally:
        cpu_s = time.process_time() - c0
        fechou = True
        if pipe is not None:
            _PIPELINES.append(pipe)
            fechou = fecha_com_prazo(pipe)
        amostras = mon.stop()
    if modo == "capacidade":
        res = resumo_capacidade(linhas, n, cfg["aquecimento_frames"])
    else:
        res = resumo_carga(linhas, n, cfg["carga_descarta_s"])
    res.update(janela(amostras, res["t0"], res["t1"]))
    if res.get("pot_vdd_in_mw") and res["fps_total"]:
        res["mj_por_imagem"] = res["pot_vdd_in_mw"] / res["fps_total"]
    res["processo_cpu_s"] = cpu_s
    res["imagens_com_pessoa"] = sum(x["n_obj"] > 0 for x in linhas)
    res["descricao"] = pipe.descricao if pipe else None
    res["pipeline_fechou"] = fechou
    if keypoints:
        res["imagens_com_pose"] = sum(x["n_pose"] > 0 for x in linhas)
    if caixas:
        res["conf_max"] = timing.resumo_serie(x["conf_max"] for x in linhas)
    kps = {"pts_ns": kp_pts, "kp": kp_poses} if keypoints else None
    return res, linhas, amostras, kps


def junta(pasta: Path) -> None:
    resumos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(pasta.rglob("resumo.json"))]
    idle = [r["pot_vdd_in_mw"] for r in resumos if r["modo"] == "idle" and r.get("pot_vdd_in_mw")]
    p_idle = statistics.median(idle) if idle else None
    linhas = []
    for r in resumos:
        d = {k: r.get(k) for k in ("modo", "fontes", "lote_nvinfer", "hora", "fps_total", "duracao_s",
                                   "pot_vdd_in_mw", "mj_por_imagem", "cpu_soma_pct", "gpu_pct", "gpu_mhz",
                                   "temp_gpu_max_c", "imagens_com_pessoa", "pasta")}
        c = r.get("config") or {}
        d["conversor"], d["decodificador_extra"] = c.get("conversor"), c.get("decodificador_extra", "")
        pf = r.get("por_fonte") or {}
        fps = [v["fps"] for v in pf.values()]
        d["fps_fonte_min"], d["fps_fonte_max"] = (min(fps), max(fps)) if fps else (None, None)
        lat = r.get("latencia_ms") or {}
        d["lat_p50_ms"], d["lat_p95_ms"] = lat.get("p50"), lat.get("p95")
        if p_idle and r["modo"] == "carga" and r.get("pot_vdd_in_mw"):
            d["idle_mw"] = p_idle
            d["acima_idle_mw"] = r["pot_vdd_in_mw"] - p_idle
            d["acima_idle_por_fonte_mw"] = d["acima_idle_mw"] / r["fontes"]
        linhas.append(d)
    campos: list[str] = []
    for d in linhas:
        campos += [k for k in d if k not in campos]
    with open(pasta / "fontes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    for d in linhas:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k != "pasta"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/deepstream/fontes_yolo11n_pose.yaml")
    ap.add_argument("--modo", required=True, choices=MODOS)
    ap.add_argument("--fontes", type=int, default=1)
    ap.add_argument("--config-infer", help="sobrescreve config_infer (ex.: a de lote N)")
    ap.add_argument("--saida", help="pasta da execução (padrão: <saida>/<modo>/n<N>_<data>)")
    ap.add_argument("--pasta", type=Path, help="junta: pasta com os resumo.json")
    ap.add_argument("--duracao", type=float, help="sobrescreve carga_duracao_s e idle_duracao_s (testes)")
    ap.add_argument("--descarta", type=float, help="sobrescreve carga_descarta_s (testes)")
    ap.add_argument("--conversor", help='sobrescreve conversor ("" = sem nvvideoconvert por fonte)')
    ap.add_argument("--decodificador-extra", help="propriedades extras do decodificador (ex.: num-extra-surfaces=0)")
    ap.add_argument("--intervalo", type=int, help="sobrescreve intervalo_detector (lotes pulados pelo detector)")
    ap.add_argument("--rastreador", help='sobrescreve rastreador (yml do nvtracker; "" = sem rastreador)')
    ap.add_argument("--keypoints", action="store_true", help="grava keypoints.npz (1 fonte, com ViTPose; não mede vazão)")
    ap.add_argument("--caixas", action="store_true", help="grava no frames.csv a confiança e a caixa da maior detecção (1 fonte)")
    ap.add_argument("--limiar", type=float, help="copia a config do detector com outro pre-cluster-threshold para a pasta")
    a = ap.parse_args()
    if a.modo == "junta":
        junta(a.pasta.expanduser())
        return
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if a.duracao is not None:
        cfg["carga_duracao_s"] = cfg["idle_duracao_s"] = a.duracao
    if a.descarta is not None:
        cfg["carga_descarta_s"] = a.descarta
    if a.conversor is not None:
        cfg["conversor"] = a.conversor
    if a.decodificador_extra is not None:
        cfg["decodificador_extra"] = a.decodificador_extra
    if a.intervalo is not None:
        cfg["intervalo_detector"] = a.intervalo
    if a.rastreador is not None:
        cfg["rastreador"] = a.rastreador or None
    if cfg.get("rastreador") and not Path(cfg["rastreador"]).expanduser().is_file():
        sys.exit(f"config do rastreador não existe: {cfg['rastreador']}")
    config_infer = a.config_infer or cfg["config_infer"]
    engine, lote = engine_da_config(config_infer)
    for c in [config_infer] + ([cfg["config_secundaria"]] if cfg.get("config_secundaria") else []):
        e, _ = engine_da_config(c)
        if a.modo != "idle" and (e is None or not e.is_file()):
            sys.exit(f"engine da config {c} não existe ({e}): o nvinfer geraria um novo (até ~17 min). Não rodei.")
    agora = datetime.now()
    pasta = Path(a.saida or Path(cfg["saida"]) / a.modo / f"n{a.fontes}_{agora:%Y%m%d_%H%M%S}").expanduser()
    pasta.mkdir(parents=True, exist_ok=False)
    if a.limiar is not None:
        from jetpose.capture.nvinfer_config import copia_com_limiar

        config_infer = str(copia_com_limiar(config_infer, pasta, a.limiar))
    env.salva_ambiente(pasta / "ambiente_inicio.json")
    res, linhas, amostras, kps = roda(cfg, a.fontes, a.modo, config_infer, keypoints=a.keypoints, caixas=a.caixas)
    env.salva_ambiente(pasta / "ambiente_fim.json")
    if kps is not None:
        import numpy as np

        np.savez_compressed(pasta / "keypoints.npz", pts_ns=np.asarray(kps["pts_ns"], np.int64),
                            kp=np.asarray(kps["kp"], np.float32))
    res.update({"modo": a.modo, "fontes": a.fontes if a.modo != "idle" else 0, "lote_nvinfer": lote,
                "config_infer": config_infer, "engine": str(engine), "hora": f"{agora:%Y-%m-%d %H:%M:%S}",
                "pasta": str(pasta), "config": cfg})
    timing.salva_csv(linhas, pasta / "frames.csv")
    timing.salva_csv(amostras, pasta / "tegrastats.csv")
    (pasta / "resumo.json").write_text(json.dumps(timing.sem_nan(res), indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    pf = res.get("por_fonte") or {}
    lat = res.get("latencia_ms") or {}
    com_pose = f" | com pose {res['imagens_com_pose']}" if "imagens_com_pose" in res else ""
    print(f"{a.modo} n={a.fontes}: FPS total {res.get('fps_total', 0):.1f} | por fonte "
          f"{[round(v['fps'], 1) for v in pf.values()]} | VDD_IN {res.get('pot_vdd_in_mw') or 0:.0f} mW | "
          f"mJ/imagem {res.get('mj_por_imagem') or 0:.0f} | lat p50 {lat.get('p50', float('nan')):.1f} "
          f"p95 {lat.get('p95', float('nan')):.1f} (1ª {res.get('lat_primeira_ms', float('nan')):.1f}) ms | "
          f"GPU {res.get('gpu_mhz') or 0:.0f} MHz {res.get('gpu_pct') or 0:.0f}% | com pessoa "
          f"{res.get('imagens_com_pessoa', 0)}{com_pose} | intervalo {cfg.get('intervalo_detector') or 0} | {pasta}",
          flush=True)
    if res.get("pipeline_fechou") is False:
        print("AVISO: o pipeline não chegou a NULL em 15 s", flush=True)


if __name__ == "__main__":
    import os
    import traceback

    codigo = 1
    try:
        main()
        codigo = 0
    finally:
        if codigo:
            traceback.print_exc()  # inclui o SystemExit com a mensagem (ex.: engine que não existe)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(codigo)  # sem destruir os pipelines guardados em _PIPELINES
