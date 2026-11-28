---
name: halo-modal-vlm
description: >-
  Use when writing, debugging, or running White Circle Halo post-training configs,
  VLM dataset exports, Modal H100 training/serving wrappers, or checkpoint exports
  for Qwen/Qwen3.5-4B in this repository. Routes to the locally synced upstream
  Halo agent-docs and example YAML recipes.
---

# Halo + Modal VLM Post-Training (`Qwen/Qwen3.5-4B`)

Project-specific playbook and documentation index for running **White Circle Halo** (`public.ecr.aws/whitecircle/halo:hopper`) on **1x Modal H100** with `Qwen/Qwen3.5-4B`.

## 1. Local Upstream Reference Docs

Full upstream Halo `agent-docs/`, `skills/`, and `examples/` live in the gitignored mirror at `./references/upstream/`.

If `./references/upstream/` is missing (e.g. fresh clone) or needs updating, run:

```bash
./.agents/skills/halo-modal-vlm/scripts/sync_halo_docs.sh
# Or pull latest main instead of the pinned commit:
HALO_REF=main ./.agents/skills/halo-modal-vlm/scripts/sync_halo_docs.sh
```

### Which Upstream Doc to Read (Progressive Disclosure)

Only open the specific file(s) needed for the current task:

| Task | Local Reference Path (relative to this skill dir) |
| :--- | :--- |
| Overview & doc map | [agent-docs/README.md](./references/upstream/agent-docs/README.md) |
| Qwen3.5 architecture, FLA kernels, chat templates | [agent-docs/models/qwen3_5.md](./references/upstream/agent-docs/models/qwen3_5.md) |
| SFT config, VLM limits, LR/batch sizing, launch CLI | [agent-docs/training-methods/sft.md](./references/upstream/agent-docs/training-methods/sft.md) |
| Dataset formats (`messages`, `images_field`, splits) | [agent-docs/data/dataset-formats.md](./references/upstream/agent-docs/data/dataset-formats.md) |
| VLM collators & completion-only masking rules | [agent-docs/data/collators.md](./references/upstream/agent-docs/data/collators.md) |
| Full YAML schema, CLI overrides & env vars | [agent-docs/reference/configuration-reference.md](./references/upstream/agent-docs/reference/configuration-reference.md) |
| LoRA / PEFT hyperparameters & adapter merging | [agent-docs/optimization/peft.md](./references/upstream/agent-docs/optimization/peft.md) |
| Online GRPO (RLVR) rules & limitations | [agent-docs/training-methods/grpo/online.md](./references/upstream/agent-docs/training-methods/grpo/online.md) |
| VLM Preference (SMPO / DPO) alternative | [agent-docs/training-methods/preference/smpo.md](./references/upstream/agent-docs/training-methods/preference/smpo.md) |
| Checkpoints, export & resume | [agent-docs/reference/checkpoints.md](./references/upstream/agent-docs/reference/checkpoints.md) |
| Troubleshooting & OOM/hang debugging | [agent-docs/reference/troubleshooting.md](./references/upstream/agent-docs/reference/troubleshooting.md) |
| Qwen3.5 VLM OCR SFT YAML recipe | [examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml](./references/upstream/examples/sft/qwen3_5/qwen3.5-9b-vl-ocr-olmocr.yaml) |
| Qwen3.5 VLM DocVQA SFT YAML recipe | [examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml](./references/upstream/examples/sft/qwen3_5/qwen3.5-9b-vl-docvqa.yaml) |
| Single-GPU Qwen3 4B LoRA YAML recipe | [examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml](./references/upstream/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml) |
| Online GRPO 4B smoke YAML recipe | [examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml](./references/upstream/examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml) |

## 2. Verified `Qwen/Qwen3.5-4B` VLM Rules & Gotchas

Capture these invariants before generating datasets or writing `ml/configs/*.yaml`:

1. **VLM Data Path Trigger:** `Qwen/Qwen3.5-4B` is natively multimodal (`AutoModelForImageTextToText`), and Halo activates the VLM data path only when the dataset declares images via:
   - an `images_field` config mapping (or an `images` / `image` / `pixel_values` column), **or**
   - embedded `{"type": "image", "image": "<path|data-uri|PIL|bytes>"}` parts inside `conversation_field` (no `http(s)` URLs).
2. **Required VLM SFT YAML Settings:**
   - `remove_unused_columns: false` (required so image columns are kept).
   - `packing: false` / no `padding_free` (Halo refuses both on image runs).
   - `train_on_last_assistant_only` is refused on VLM runs; use `train_on_completions_only: true` with `assistant_message_template: "<|im_start|>assistant\n"`, `pad_token: <|endoftext|>`, `eos_token: <|im_end|>`.
   - `gradient_checkpointing_kwargs: { use_reentrant: false }`.
   - Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the launch environment.
3. **Over-Length Failure Mode:** The VLM collator **never truncates** — any row whose vision + text tokens exceed `max_length` raises an error. Bound vision token cost with `min_pixels` and `max_pixels` (supported on Qwen processors and persisted in the exported processor) and verify max token length before launching.
4. **No Holdout Leakage via `test_size`:** Setting `test_size` on a dataset that already ships a `test` or `validation` split concatenates and re-splits it. Keep `eval_holdout` in a completely separate directory/file from the dataset passed to Halo (or pin `@train`).
5. **PEFT vs Full Fine-Tune:**
   - Full FT LR: typically `2.5e-6` to `1e-5`; LoRA (`use_peft: true`) LR: ~`1e-4` (merge adapters with Halo's `scripts/after_training/merge_peft_adapters.py` if needed for vLLM serving).
   - `freeze_vision_tower: true` works with full FT, and is refused when `use_peft: true` (adapters already freeze the base).
6. **RL / Preference Caveat for Stage 2 Stretch:**
   - Halo's `scripts/training/grpo/online.py` requires **separate GPUs** for the vLLM rollout server and trainer (`vllm_mode: server`; colocate is rejected) and its `/v1/completions` route is **text-only** (image prompts raise).
   - For multimodal Stage 2 post-training on 1x H100, prefer **VLM SMPO** (`scripts/training/preference/smpo.py`, reference-model-free, `DataCollatorForVLMSMPO`) or text-only transcription GRPO if testing Stage 2.

## 3. Modal & Repo Guardrails

- **Modal Credentials:** Always follow [AGENTS.md](../../../AGENTS.md) — use primary `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` strictly; never use `MODAL_TOKEN_ID_2` / `MODAL_TOKEN_SECRET_2` without explicit human permission; never print or commit `.env` or secrets.
- **Container Image:** Use `public.ecr.aws/whitecircle/halo:hopper` via `modal.Image.from_registry(...)` on Modal H100 (`gpu="H100"`).
- **Smoke Test First:** Before any full training run, run a 5–10 step smoke test (`--max_steps=10`) verifying image batching, loss decrease, VRAM headroom, and SafeTensors + processor export to the Modal Volume.
