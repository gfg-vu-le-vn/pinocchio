# Experiment queue. Lives in the repo, NOT /tmp: a reboot cleared /tmp and took
# every script, log and completion marker with it. Markers are checked before
# each run so a restart resumes instead of repeating finished work.
cd /home/vule/projects/pinocchio/reproduce_gpt2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=runs

done_marker () { [ -f "$M/$1.done" ]; }

# Wait for the GPU to drain before starting a training run.
# An evaluation process that has printed its results can still hold GPU memory
# for several seconds while Python tears down. loop4b died exactly this way:
# "Tried to allocate 1.54 GiB ... Process 813612 has 1.58 GiB memory in use",
# leaving 1.18 GiB free. Every eval->train transition is exposed, so the guard
# belongs in the queue, not in one run's arguments.
wait_for_gpu () {
  local waited=0
  while [ $waited -lt 180 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -lt 1500 ]; then
      [ $waited -gt 0 ] && echo "[queue] GPU drained after ${waited}s (${used} MiB in use)"
      return 0
    fi
    sleep 5; waited=$((waited+5))
  done
  echo "[queue] WARNING: GPU still holds ${used} MiB after ${waited}s; starting anyway"
}

train () {  # tag layers heads batch accum tokens evalevery [sampler]
  if done_marker "$1"; then echo "== $1 already complete, skipping =="; return; fi
  wait_for_gpu
  echo "##### $1 (${2}L, D=$6) #####"; date
  python3 -u -m src.train --data data/tokenized/owt_full --run "$1" \
    --n-layer "$2" --n-head "$3" --n-embd 1024 --block-size 1024 \
    --batch-size "$4" --grad-accum "$5" --max-tokens "$6" \
    --eval-every "$7" --eval-windows 64 ${8:+--sampler $8} || return
  CK=checkpoints/$1_best.pt
  python3 -u -m src.evaluate_cbt --checkpoint $CK --subset all --split valid --limit 500 --name "phase_10_cbt_$1" || true
  python3 -u -m src.evaluate_winograd --checkpoint $CK --name "phase_12_winograd_$1" || true
  python3 -u -m src.evaluate_lambada --checkpoint $CK --split test --name "phase_11_lambada_$1" || true
  touch "$M/$1.done"
}

# loop4c training finished before the reboot; run only its evaluations.
if [ ! -f "$M/loop4c_full.done" ]; then
  CK=checkpoints/loop4c_full_best.pt
  echo "##### loop4c evaluations (training already complete) #####"; date
  python3 -u -m src.evaluate_cbt --checkpoint $CK --subset all --split valid --limit 500 --name phase_10_cbt_loop4c_full || true
  python3 -u -m src.evaluate_winograd --checkpoint $CK --name phase_12_winograd_loop4c_full || true
  python3 -u -m src.evaluate_lambada --checkpoint $CK --split test --name phase_11_lambada_loop4c_full || true
  touch "$M/loop4c_full.done"
fi

train loop4b_full       6  8 8 4  2000000000  2000          # sweep, D/N 15.61
train sweepB_full      12 16 4 8  1260000000  1500          # sweep, D/N 6.18
train sweepC_full      24 16 4 8   720000000  1000          # sweep, D/N 2.03
train llama_2L_dn100    2  8 8 4  7770624000  4000 epoch    # LLaMA, D/N 100

echo "##### QUEUE COMPLETE #####"; date
touch "$M/queue.done"
