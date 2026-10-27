# Ω-QVLA NVFP4×NVFP4 baseline: perm → SVD → Hadamard, then NVFP4 W4A4.
# pi05 LIBERO; Ω-QVLA NVFP4×NVFP4 (perm → SVD → Hadamard).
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
    --llm-weight-format nvfp \
    --llm-act-format nvfp \
    --dit-weight-format nvfp \
    --dit-act-format nvfp \
    --llm-weight-bits 4 \
    --llm-act-bits 4 \
    --dit-weight-bits 4 \
    --dit-act-bits 4 \
    --llm-act-scale-mode dynamic \
    --llm-act-scale-granularity per_block \
    --llm-group-size 16 \
    --dit-act-scale-mode dynamic \
    --dit-act-scale-granularity per_block \
    --dit-group-size 16 \
    --llm-quant gptq \
    --llm-gptq-block-size 128 \
    --dit-quant gptq \
    --dit-gptq-block-size 128 \
    --llm-pipeline perm,svd,hadamard \
    --dit-pipeline perm,svd,hadamard \
    --llm-perm-score weight \
    --dit-perm-score weight \
    --llm-svd-source weight \
    --dit-svd-source weight \
    --output /data/share/qvla-packs-v1/pi05_libero-chunksize50-seed0-reproducible_noise-W4A4_llm_dit_nvfpxnvfp-cal_rollout_v2-ns120-k1-pipeline_perm_svd_hadamard-test1.pt
