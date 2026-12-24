#!/bin/sh
# Runs the whole study; one process per graph, JOBS at a time. Usage: run.sh BUILD_DIR OUT.csv
set -eu
bin="$1/research/scheduling_study"
echo "model,derivative,fused,ops,program,greedy,beam32,best,lower_bound,optimal,states,seconds,states_no_dominance,optimal_no_dominance,measured_program,measured_best,arena_best,outputs" > "$2"
for m in mlp4 mlp8 mlp16 cnn resnet unet inception gpt2l gpt4l gpt2l-ref llama2l llama4l; do
    for k in forward grad train hvp-fr hvp-rr; do
        for f in 0 1; do echo "$m $k $f ${STATES:-2000000}"; done
    done
done | OMP_NUM_THREADS=1 xargs -P "${JOBS:-4}" -L 1 "$bin" | tee "$2.partial" | sort >> "$2"
rm "$2.partial"
