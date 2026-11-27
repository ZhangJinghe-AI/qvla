# INT4×INT4 W4A4: pi05 RoboCasa; pipeline=smooth (alpha=0.7); group_size=32.
# No clip / rotation.
export HF_ENDPOINT=https://hf-mirror.com
CUDA_VISIBLE_DEVICES=1 uv run python scripts/build_pack.py build \
    --model pi05 \
    --checkpoint /data/share/pi05_robocasa \
    --device cuda \
    --params-dtype bfloat16 \
    --build-seed 100 \
    --calibration-source file \
    --calibration-data ../calibration_data/pi05_robocasa_rollout_ns300_s7_c50_j2_e10_prompt_v3.npz \
    --calibration-noise-mode reproducible \
    --num-samples 300 \
    --noise-ensemble-k 1 \
    --llm-weight-format int \
    --llm-act-format int \
    --dit-weight-format int \
    --dit-act-format int \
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
    --llm-smooth-alpha 0.7 \
    --dit-pipeline smooth \
    --dit-smooth-alpha 0.7 \
    --output /data/share/qvla-packs-v1/pi05_robocasa-chunksize50-seed100-reproducible_noise-W4A4_intxint-cal_rollout_prompt_v3-ns300-k1-llm_pipeline_smooth-smooth_alpha_07-dit_pipeline_smooth-smooth_alpha_07-test1.pt
