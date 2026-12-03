#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
: "${DATA:?Set DATA to the OmniDocBench v1.6 directory}"
DATA=$(realpath "$DATA")
MODEL=$(realpath "${MODEL:-$ROOT/models/Mu-OCR}")
GPU=${GPU:-1}
RUN=${RUN:-$ROOT/omnidocbench_eval_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN"; RUN=$(realpath "$RUN")
[[ -f "$DATA/OmniDocBench.json" && -d "$DATA/images" && -f "$MODEL/model.safetensors" ]]
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'Choose an available GPU index.' >&2; exit 1; }
INFER_IMAGE='vllm/vllm-openai@sha256:e4f88a835143cd22aee2397a26ec6bb80b3a4a6fe0c882bcbc63822904766089'
EVAL_IMAGE='ghcr.io/zeng-weijun/omnidocbench-eval@sha256:6116ad72172e763b5c43e963d5efebf2093f2362b975f58156ce4f6c9142e617'
COMMIT=f133a71e9e91c3621c7ce8994200a7b394a06eb3
# Refuse to mix predictions from different model or dataset paths.
printf '%s\n%s\n' "$MODEL" "$DATA" > "$RUN/inputs.current"
if [[ -f "$RUN/inputs.txt" ]]; then cmp "$RUN/inputs.txt" "$RUN/inputs.current"; fi
mv "$RUN/inputs.current" "$RUN/inputs.txt"
mkdir -p "$RUN/predictions" "$RUN/score"
if [[ ! -d "$RUN/evaluator/.git" ]]; then
    git clone https://github.com/opendatalab/OmniDocBench.git "$RUN/evaluator"
fi
git -C "$RUN/evaluator" checkout --detach "$COMMIT"
docker image inspect "$INFER_IMAGE" >/dev/null 2>&1 || docker pull "$INFER_IMAGE"
docker image inspect "$EVAL_IMAGE" >/dev/null 2>&1 || docker pull "$EVAL_IMAGE"
USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$USED" -lt 100 ]] || { echo "GPU $GPU is occupied" >&2; exit 1; }
docker run --rm --gpus "device=$GPU" --ipc=host --entrypoint python3 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONPATH=/workspace/code \
    -v "$ROOT:/workspace/code:ro" -v "$MODEL:/workspace/model:ro" \
    -v "$DATA:/workspace/data:ro" -v "$RUN:/workspace/run" \
    "$INFER_IMAGE" -u /workspace/code/infer_omnidocbench.py 2>&1 | tee "$RUN/inference.log"
[[ $(find "$RUN/predictions" -maxdepth 1 -type f -name '*.md' | wc -l) -eq 1651 ]]
cat > "$RUN/score/config.yaml" <<'YAML'
end2end_eval:
  metrics:
    text_block:
      metric: [Edit_dist]
    display_formula:
      metric: [Edit_dist, CDM]
      cdm_workers: 4
    table:
      metric: [TEDS, Edit_dist]
      teds_workers: 4
    reading_order:
      metric: [Edit_dist]
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: /workspace/gt/OmniDocBench.json
    prediction:
      data_path: /workspace/data_md/predictions
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
YAML
docker run --rm --entrypoint bash -w /workspace \
    -v "$DATA/OmniDocBench.json:/workspace/gt/OmniDocBench.json:ro" \
    -v "$RUN/predictions:/workspace/data_md/predictions:ro" \
    -v "$RUN/score:/workspace/result" \
    -v "$RUN/score/config.yaml:/workspace/custom_end2end.yaml:ro" \
    -v "$RUN/evaluator:/workspace/pinned_omni:ro" \
    "$EVAL_IMAGE" -lc 'set -euo pipefail; python /workspace/pinned_omni/pdf_validation.py --config /workspace/custom_end2end.yaml 2>&1 | tee /workspace/result/eval.log'
python3 - "$RUN/score" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
path = root / 'predictions_quick_match_metric_result.json'
m = json.loads(path.read_text())
t = m['text_block']['all']['Edit_dist']['ALL_page_avg']
f = 100*m['display_formula']['page']['CDM']['ALL']
a = 100*m['table']['page']['TEDS']['ALL']
s = 100*m['table']['page']['TEDS_structure_only']['ALL']
r = m['reading_order']['all']['Edit_dist']['ALL_page_avg']
result = dict(Overall=((1-t)*100+f+a)/3, Text_Edit=t, Formula_CDM=f, Table_TEDS=a, TEDS_S=s, Read_Order=r)
(root/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
PY
printf 'Results: %s\n' "$RUN"
