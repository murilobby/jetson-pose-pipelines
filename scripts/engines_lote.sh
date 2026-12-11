#!/bin/bash
# Na Jetson: ONNX de lote dinâmico e engines de lote N do YOLO11n-pose para o DeepStream-Yolo-Pose.
# Uso: DS=~/DeepStream-Yolo-Pose bash scripts/engines_lote.sh 2 4 8   (o yolo11n-pose.pt deve estar em $DS)
# 1) Exporta $DS/lote_dinamico/yolo11n-pose.onnx (--dynamic) com o utils/export_yolo11_pose.py do DeepStream-Yolo-Pose
#    (precisa de ultralytics e onnx no Python). 2) Para cada N: trtexec FP16, perfil mín 1, ótimo N, máx N.
# 3) Tempo só do modelo no lote N (--warmUp=2000 --duration=15 --avgRuns=100). 4) Copia a config de lote N para $DS.
# Nunca sobrescreve ONNX nem engine.
set -u; export LC_ALL=C
R=$(cd "$(dirname "$0")/.." && pwd); DS=${DS:?defina DS com a pasta do DeepStream-Yolo-Pose}; D=$DS/lote_dinamico
PY=${PY:-python3}
if pgrep -a -x python || pgrep -a -x pt_main_thread || pgrep -a -x trtexec; then echo "HÁ PROCESSO ATIVO"; exit 1; fi
mkdir -p "$D"
if [ ! -s "$D/yolo11n-pose.onnx" ]; then
  cp -n "$DS/yolo11n-pose.pt" "$D/"
  (cd "$DS" && "$PY" -B utils/export_yolo11_pose.py -w "$D/yolo11n-pose.pt" --dynamic) > "$D/export.log" 2>&1 \
    || { tail -5 "$D/export.log"; exit 1; }
  tail -2 "$D/export.log"
fi
md5sum "$DS/yolo11n-pose.pt" "$D/yolo11n-pose.pt" "$D/yolo11n-pose.onnx" "$DS/yolo11n-pose.onnx"
for N in "$@"; do
  E=$D/yolo11n-pose_dyn_b${N}_fp16.engine
  if [ -e "$E" ]; then echo "já existe: $E"; else
    t0=$(date +%s)
    /usr/src/tensorrt/bin/trtexec --onnx="$D/yolo11n-pose.onnx" --fp16 --minShapes=input:1x3x640x640 \
      --optShapes=input:${N}x3x640x640 --maxShapes=input:${N}x3x640x640 --saveEngine="$E" > "$D/build_b$N.log" 2>&1
    echo "b$N gerado: rc=$? em $(( $(date +%s) - t0 )) s, $(stat -c %s "$E" 2>/dev/null) bytes"
  fi
  /usr/src/tensorrt/bin/trtexec --loadEngine="$E" --shapes=input:${N}x3x640x640 --warmUp=2000 --duration=15 --avgRuns=100 \
    > "$D/tempo_b$N.log" 2>&1
  echo "b$N tempo: rc=$? | $(grep -E '\] Throughput:' "$D/tempo_b$N.log" | sed 's/.*Throughput/lotes\/s/') | GPU Compute $(grep -E '\] GPU Compute Time: min' "$D/tempo_b$N.log" | sed 's/.*GPU Compute Time: //' | cut -c1-110)"
  grep -E "binding for|\[E\]" "$D/tempo_b$N.log" | sed 's/^\[[^]]*\] //' | head -3
  cp -v "$R/configs/deepstream/config_infer_yolo11n_pose_b$N.txt" "$DS/"
done
