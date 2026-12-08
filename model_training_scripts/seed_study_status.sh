#!/bin/bash
# Estado dos seed studies (segmentação e deteção).
# Uso: bash ~/wsi_jh/code/model_training_scripts/seed_study_status.sh
cd ~/wsi_jh/code/model_training_scripts || exit 1
PY=~/miniconda3/envs/artifact/bin/python
for s in segmentation classification; do
  total=$($PY -c "import launch_artifact_runs_$s as L; print(len(L.RUNS))" 2>/dev/null)
  done=$(ls ../results/seed_study_$s/*.json 2>/dev/null | wc -l)
  failed=$(grep -c FAILED seed_study_$s.out 2>/dev/null)
  echo "== $s: $done / $total runs concluídas, ${failed:-0} falhadas"
  grep -E "start|done|FAILED|Finished" seed_study_$s.out 2>/dev/null | tail -n 4 | sed 's/^/   /'
done
echo "== runs a correr agora"
pgrep -af "artifact_detection.py" | grep -o -- "--run_name [^ ]*" | sed 's/--run_name /   /'
pgrep -f "launch_artifact_runs" > /dev/null || echo "   (nenhum launcher a correr)"
echo "== GPUs (índice, memória, utilização)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/   /'
