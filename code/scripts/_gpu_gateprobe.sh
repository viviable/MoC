#!/bin/bash
set -e
unset LD_LIBRARY_PATH
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sd
cd /home/wyu3/workspace/moc/code
LAYERS=$(python -c "print(' '.join(str(-i) for i in range(1,37)))")
python -u src/train_probe.py \
  --repr_dir representations/Qwen2.5-Coder-3B \
  --save_path probes/Qwen2.5-Coder-3B_gatemid \
  --kind linear --layers $LAYERS --epochs 100 --seed 42 2>&1 | grep -E "best layer|Error|error" 
echo "=== selected gate layers ==="
python - <<'PY'
import torch, glob, os
for f in sorted(glob.glob("probes/Qwen2.5-Coder-3B_gatemid/*_probe.pt")):
    pkg=torch.load(f,map_location="cpu",weights_only=False)
    print(os.path.basename(f).split("_")[0], "best_layer=",pkg["best_layer"], "val_acc=%.3f"%pkg["val_acc"])
PY
