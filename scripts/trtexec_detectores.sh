#!/bin/bash
# Uso (na Jetson): bash scripts/trtexec_detectores.sh   Saída em resultados/trtexec_<data>/; modelos em modelos/.
# Custo dos detectores da família DETR (pesos COCO; o custo não depende do treino). ONNX do onnx-community (Hugging Face,
# exportados do Transformers, Apache 2.0), engine FP16 de lote 1 com o trtexec e tempo só do modelo
# (--warmUp=2000 --duration=15 --avgRuns=100), clock da GPU (cur_freq) e tegrastats a 100 ms.
# O RF-DETR precisa antes do scripts/onnx_entrada_fixa.py, e o FP16 dele sai errado: ver scripts/engine_misto.py.
set -u; export LC_ALL=C  # $EPOCHREALTIME com ponto decimal
R=$(cd "$(dirname "$0")/.." && pwd); S=$R/resultados/trtexec_$(date +%Y%m%d); M=$R/modelos
if [ -e "$S" ]; then echo "JÁ EXISTE: $S"; exit 1; fi
if pgrep -a -x python || pgrep -a -x pt_main_thread || pgrep -a -x trtexec || pgrep -a -x tegrastats; then echo "HÁ PROCESSO ATIVO"; exit 1; fi
mkdir -p "$S" "$M"
F=$(ls /sys/class/devfreq/*gpu*/cur_freq | head -1); G=${F%/cur_freq}
Z=$(grep -l '^gpu-thermal$' /sys/class/thermal/thermal_zone*/type | head -1); Z=${Z%/type}/temp
HF=https://huggingface.co/onnx-community
# nome:repositório:altura:largura
MODELOS="rtdetrv2_s:rtdetr_v2_r18vd-ONNX:640:640 dfine_n:dfine_n_coco-ONNX:640:640 dfine_s:dfine_s_coco-ONNX:640:640
rfdetr_nano:rfdetr_nano-ONNX:384:384 rfdetr_small:rfdetr_small-ONNX:512:512"
{ date '+%F %T'; uptime; nvpmodel -q 2>&1 | tail -2; echo "gpu min/max/governor: $(cat "$G/min_freq") $(cat "$G/max_freq") $(cat "$G/governor")"
  echo "oc: $(cat /sys/class/hwmon/hwmon*/oc*_event_cnt | tr '\n' /)"; df -h / | tail -1; } > "$S/ambiente.txt" 2>&1
cat "$S/ambiente.txt"

echo "$(date +%T) download e build"
for m in $MODELOS; do
  IFS=: read -r n repo h w <<< "$m"; d=$M/$n; mkdir -p "$d"
  if [ ! -s "$d/model.onnx" ]; then
    curl -sSfL -o "$d/model.onnx" "$HF/$repo/resolve/main/onnx/model.onnx" || { echo "$n: download falhou"; continue; }
    for f in config.json preprocessor_config.json README.md; do curl -sSfL -o "$d/$f" "$HF/$repo/resolve/main/$f"; done
  fi
  sha256sum "$d/model.onnx" | tee -a "$S/onnx.sha256"
  # entradas e saídas do ONNX (onnxruntime); --shapes só para entradas com dimensão simbólica
  SH=$(python3 - "$d/model.onnx" "$h" "$w" <<'PY' 2>> "$S/onnx_io.txt" | tee -a "$S/onnx_io.txt" | tail -1
import sys
import onnxruntime as ort  # a sessão na CPU só lê o grafo
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
ent, sai = s.get_inputs(), s.get_outputs()
print(sys.argv[1], "entradas", [(v.name, v.shape, v.type) for v in ent], "saídas", [(v.name, v.shape) for v in sai])
din = [v.name for v in ent if any(not isinstance(x, int) for x in v.shape)]
print(",".join(f"{v}:1x3x{sys.argv[2]}x{sys.argv[3]}" for v in din))
PY
)
  if [ ! -s "$d/${n}_fp16.engine" ]; then
    t0=$(date +%s)
    /usr/src/tensorrt/bin/trtexec --onnx="$d/model.onnx" --fp16 ${SH:+--shapes=$SH} \
      --saveEngine="$d/${n}_fp16.engine" --skipInference > "$S/build_$n.log" 2>&1
    echo "$n build rc=$? $(( $(date +%s) - t0 )) s" | tee -a "$S/build.txt"
    grep -E "\[E\]" "$S/build_$n.log" | head -3
  fi
done

echo "$(date +%T) medição"
i=0
for par in $(for m in $MODELOS; do IFS=: read -r n _ _ _ <<< "$m"; echo "$n:$M/$n/${n}_fp16.engine"; done); do
  n=${par%%:*}; f=${par#*:}; i=$((i + 1)); n=$i\_$n
  [ -s "$f" ] || { echo "$n: sem engine"; continue; }
  md5sum "$f" >> "$S/engines.md5"
  ( while :; do read -r v < "$F"; printf '%s,%s\n' "$EPOCHREALTIME" "$v"; sleep 0.1; done ) > "$S/$n.freq.csv" & A=$!
  tegrastats --interval 100 > "$S/$n.tegrastats.log" 2>&1 & B=$!
  sleep 1; read -r tc < "$Z"; t0=$EPOCHREALTIME
  /usr/src/tensorrt/bin/trtexec --loadEngine="$f" --warmUp=2000 --duration=15 --avgRuns=100 > "$S/$n.log" 2>&1; rc=$?
  t1=$EPOCHREALTIME; sleep 1; kill "$A" "$B"; wait "$A" "$B" 2>/dev/null
  echo "rc=$rc t0=$t0 t1=$t1 temp_gpu_mc=$tc hora=$(date +%H:%M:%S)" > "$S/$n.inicio"
  grep -E "\[E\]" "$S/$n.log" | head -3
  sleep 20  # esfria entre engines
done
echo "oc fim: $(cat /sys/class/hwmon/hwmon*/oc*_event_cnt | tr '\n' /)" | tee -a "$S/ambiente.txt"
python3 "$R/scripts/resume_trtexec.py" "$S" auto
echo "$(date +%T) FIM"
