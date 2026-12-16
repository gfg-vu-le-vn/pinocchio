cd /home/vule/projects/pinocchio/reproduce_gpt2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f runs/sweepC_full.done ] && exit 0
python3 -u -m src.train --data data/tokenized/owt_full --run sweepC_full \
  --n-layer 24 --n-head 16 --n-embd 1024 --block-size 1024 --grad-ckpt \
  --batch-size 4 --grad-accum 8 --max-tokens 720000000 --eval-every 1000 --eval-windows 64 || exit 1
CK=checkpoints/sweepC_full_best.pt
python3 -u -m src.evaluate_cbt --checkpoint $CK --subset all --split valid --limit 500 --name phase_10_cbt_sweepC_full || true
python3 -u -m src.evaluate_winograd --checkpoint $CK --name phase_12_winograd_sweepC_full || true
python3 -u -m src.evaluate_lambada --checkpoint $CK --split test --name phase_11_lambada_sweepC_full || true
touch runs/sweepC_full.done
