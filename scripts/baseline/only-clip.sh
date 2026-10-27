# Clip-only baseline: selective PA clip tables, full-precision weights/activations.
# pi05 LIBERO; selective PA clip tables; full-precision weights/activations (W16A16).
export HF_ENDPOINT=https://hf-mirror.com
CUDA_VISIBLE_DEVICES=5 uv run python scripts/build_pack.py build \
    --model pi05 \
    --checkpoint /data/share/pi05_libero_finetuned_v044 \
    --device cuda \
    --params-dtype bfloat16 \
    --build-seed 0 \
    --calibration-source file \
    --calibration-data ../calibration_data/pi05_libero_rollout_ns120_s7_c50_j2_e10_v2.npz \
    --calibration-noise-mode reproducible \
    --num-samples 120 \
    --noise-ensemble-k 1 \
    --llm-weight-format int \
    --llm-act-format int \
    --dit-weight-format int \
    --dit-act-format int \
    --llm-weight-bits 16 \
    --llm-act-bits 16 \
    --dit-weight-bits 16 \
    --dit-act-bits 16 \
    --llm-pipeline clip \
    --llm-act-outlier-std-k 3 \
    --llm-act-outlier-fit-tokens image \
    --llm-act-outlier-median-amax-ratio 0.05 \
    --dit-pipeline clip \
    --dit-act-outlier-std-k 3 \
    --dit-act-outlier-fit-tokens all \
    --dit-act-outlier-output-budget 0.001 \
    --dit-act-outlier-action-sensitivity \
    --action-sensitivity-batch-size 8 \
    --output /data/share/qvla-packs-v1/pi05_libero-chunksize50-seed0-reproducible_noise-W16A16_only_clip-cal_rollout_v2-ns120-k1-llm_clip-mean_3std_img_med005-dit_clip-mean_3std_all_ob1e3_gc_b8-test1.pt
