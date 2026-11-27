# MXFP4×MXFP4 W4A4: pipeline=smooth + block-max MXFP4 refine (shared γ + QDQ).
# No clip / rotation. Mutually exclusive with --*-smooth-mxfp4-refine.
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
    --llm-weight-format mxfp \
    --llm-act-format mxfp \
    --dit-weight-format mxfp \
    --dit-act-format mxfp \
    --llm-weight-bits 4 \
    --llm-act-bits 4 \
    --dit-weight-bits 4 \
    --dit-act-bits 4 \
    --llm-act-scale-mode dynamic \
    --llm-act-scale-granularity per_block \
    --llm-group-size 32 \
    --dit-act-scale-mode dynamic \
    --dit-act-scale-granularity per_block \
    --dit-group-size 32 \
    --llm-quant gptq \
    --llm-gptq-block-size 128 \
    --dit-quant gptq \
    --dit-gptq-block-size 128 \
    --llm-pipeline smooth \
    --llm-smooth-alpha 0.5 \
    --llm-smooth-mxfp4-block-refine \
    --dit-pipeline smooth \
    --dit-smooth-alpha 0.5 \
    --dit-smooth-mxfp4-block-refine \
    --output /data/share/qvla-packs-v1/pi05_libero-c50-s0-W4A4_mxfpxmxfp-cal_rollout_v2-ns120-k1-llm_pipeline_smooth-smooth_alpha_05-mxfp4_block_refine-dit_pipeline_smooth-smooth_alpha_05-mxfp4_block_refine-test1.pt
