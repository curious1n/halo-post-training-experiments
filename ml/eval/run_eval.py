"""Modal H100 evaluation harness for Elderly Personal Medical Agent.

Supports:
- Untouched base `Qwen/Qwen3.5-4B` or fine-tuned Halo checkpoints / LoRA adapters on Modal Volume
- Halo FLA + FlashAttention-2 kernel dispatch (`import halo` prior to `from_pretrained`)
- `--mode image` (end-to-end VLM on document photo)
- `--mode text` (text-only verified-transcription diagnostic)
- `--mode both` (runs both in one GPU container session and logs Image-vs-Text gap)
- Volume-hosted images (`--from-volume`) or chunked, pre-resized local RPC payloads
- Offline re-scoring from saved predictions JSONL (`--predictions-in`) without GPU

Example usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run modal run ml/eval/run_eval.py \
        --dataset data/processed/seed_baseline_20/eval.jsonl \
        --report ml/eval/reports/baseline_20.md \
        --mode both
"""

import io
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.modal_common import (
    BASE_MODEL_ID,
    CHECKPOINTS_MOUNT,
    DATASETS_MOUNT,
    HF_CACHE_MOUNT,
    app,
    checkpoints_vol,
    datasets_vol,
    get_runtime_secrets,
    hf_cache_vol,
    inference_image,
)

if TYPE_CHECKING:
    from ml.eval.metrics import EvalExampleResult

DEFAULT_PROMPT_PATH = REPO_ROOT / "shared" / "prompts" / "extract_v1.txt"
DEFAULT_RPC_CHUNK_SIZE = 20
DEFAULT_MAX_UPLOAD_EDGE = 1600


def load_eval_dataset(dataset_path: Path, limit: int = 0) -> list[dict[str, Any]]:
    """Load an eval JSONL dataset and resolve relative `image_path` fields."""
    base_dir = dataset_path.resolve().parent
    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "case_id" not in row or "reference" not in row:
                raise ValueError(f"{dataset_path}:{line_no} missing 'case_id' or 'reference'")
            img_rel = row.get("image_path")
            if img_rel:
                img_abs = Path(img_rel)
                if not img_abs.is_absolute():
                    img_abs = base_dir / img_rel
                row["_resolved_image_path"] = str(img_abs)
            records.append(row)
            if limit > 0 and len(records) >= limit:
                break
    return records


def _build_text_user_message(prompt: str, source_text: str) -> str:
    return (
        f"{prompt}\n\n"
        "Verified document transcription:\n"
        "<<<DOCUMENT_TEXT>>>\n"
        f"{source_text.strip()}\n"
        "<<<END_DOCUMENT_TEXT>>>"
    )


def _encode_local_image_for_rpc(img_path: Path, max_edge: int = DEFAULT_MAX_UPLOAD_EDGE) -> bytes:
    """Read local image bytes, downscaling very large camera photos to stay well under RPC limits."""
    raw_bytes = img_path.read_bytes()
    if max_edge <= 0:
        return raw_bytes
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) <= max_edge and len(raw_bytes) <= 1_500_000:
            return raw_bytes
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def _has_processor_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        (directory / fname).exists()
        for fname in (
            "processor_config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
        )
    )


@app.cls(
    image=inference_image,
    gpu="H100",
    timeout=3600,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        CHECKPOINTS_MOUNT: checkpoints_vol,
        DATASETS_MOUNT: datasets_vol,
    },
    secrets=get_runtime_secrets(),
)
class VlmEvalRunner:
    """Stateful Modal H100 runner that loads Qwen3.5-4B once across chunked eval batches."""

    model_id: str = modal.parameter(default=BASE_MODEL_ID)
    adapter_path: str = modal.parameter(default="")
    min_pixels: int = modal.parameter(default=0)
    max_pixels: int = modal.parameter(default=0)

    @modal.enter()
    def load_model(self) -> None:
        # Import Halo first so `halo/kernels/hub_kernel_dispatch.py` binds FLA/Triton kernels
        # for Qwen3.5 GatedDeltaNet layers instead of falling back to slow pure-PyTorch scans.
        try:
            import halo  # noqa: F401
        except ImportError:
            pass

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        t_load0 = time.perf_counter()
        if (
            self.model_id.startswith(CHECKPOINTS_MOUNT)
            or self.adapter_path.startswith(CHECKPOINTS_MOUNT)
        ):
            checkpoints_vol.reload()

        processor_source = self.model_id
        if self.adapter_path and _has_processor_files(Path(self.adapter_path)):
            processor_source = self.adapter_path

        proc_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if self.min_pixels > 0 and self.max_pixels > 0:
            proc_kwargs["size"] = {
                "shortest_edge": self.min_pixels,
                "longest_edge": self.max_pixels,
            }

        try:
            self.processor = AutoProcessor.from_pretrained(processor_source, **proc_kwargs)
        except TypeError:
            # Fallback for processors expecting legacy min_pixels/max_pixels kwargs
            proc_kwargs.pop("size", None)
            if self.min_pixels > 0:
                proc_kwargs["min_pixels"] = self.min_pixels
            if self.max_pixels > 0:
                proc_kwargs["max_pixels"] = self.max_pixels
            self.processor = AutoProcessor.from_pretrained(processor_source, **proc_kwargs)

        model_kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": False,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                attn_implementation="flash_attention_2",
                **model_kwargs,
            )
            attn_used = "flash_attention_2"
        except Exception as exc:  # noqa: BLE001
            print(f"[run_eval] FA2 load fallback ({exc}); loading default attention", flush=True)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                **model_kwargs,
            )
            attn_used = "default"

        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)

        self.model.eval()
        try:
            hf_cache_vol.commit()
        except Exception as exc:  # noqa: BLE001
            print(f"[run_eval] Warning: non-fatal hf_cache_vol.commit() error on load: {exc}", flush=True)
        load_s = time.perf_counter() - t_load0
        print(
            f"[run_eval] Loaded model={self.model_id} adapter={self.adapter_path or 'none'} "
            f"attn={attn_used} in {load_s:.1f}s",
            flush=True,
        )

    @modal.method()
    def infer_batch(
        self,
        items: list[dict[str, Any]],
        prompt: str,
        max_new_tokens: int = 1536,
        enable_thinking: bool = False,
        reload_datasets_vol: bool = False,
    ) -> list[dict[str, Any]]:
        """Run deterministic greedy decoding over a chunk of image or text-only items."""
        import torch
        from PIL import Image, ImageOps

        if reload_datasets_vol:
            datasets_vol.reload()

        tokenizer = self.processor.tokenizer
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

        outputs: list[dict[str, Any]] = []
        try:
            for idx, item in enumerate(items, start=1):
                case_id = item["case_id"]
                mode = item["mode"]
                t0 = time.perf_counter()

                image_obj: Image.Image | None = None
                if mode == "image":
                    vol_path = item.get("image_volume_path")
                    if vol_path:
                        full_path = Path(vol_path)
                        if not full_path.is_absolute():
                            full_path = Path(DATASETS_MOUNT) / vol_path
                        with Image.open(full_path) as opened:
                            image_obj = ImageOps.exif_transpose(opened).convert("RGB")
                    else:
                        img_bytes = item.get("image_bytes")
                        if not img_bytes:
                            raise ValueError(
                                f"Item {case_id} in image mode missing image_bytes/image_volume_path"
                            )
                        with Image.open(io.BytesIO(img_bytes)) as opened:
                            image_obj = ImageOps.exif_transpose(opened).convert("RGB")

                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_obj},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]
                elif mode == "text":
                    source_text = item.get("source_text") or ""
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": _build_text_user_message(prompt, source_text),
                                }
                            ],
                        }
                    ]
                else:
                    raise ValueError(f"Unsupported inference mode: {mode}")

                template_kwargs: dict[str, Any] = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                }
                try:
                    rendered_prompt = self.processor.apply_chat_template(
                        messages,
                        enable_thinking=enable_thinking,
                        **template_kwargs,
                    )
                except TypeError:
                    rendered_prompt = self.processor.apply_chat_template(
                        messages, **template_kwargs
                    )

                if image_obj is not None:
                    model_inputs = self.processor(
                        text=[rendered_prompt],
                        images=[image_obj],
                        padding=True,
                        return_tensors="pt",
                    )
                else:
                    model_inputs = self.processor(
                        text=[rendered_prompt],
                        padding=True,
                        return_tensors="pt",
                    )

                model_inputs = {
                    k: v.to(self.model.device) if hasattr(v, "to") else v
                    for k, v in model_inputs.items()
                }
                prompt_len = int(model_inputs["input_ids"].shape[1])

                with torch.inference_mode():
                    generated_ids = self.model.generate(
                        **model_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )

                new_token_ids = generated_ids[0][prompt_len:]
                raw_text = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
                latency_s = time.perf_counter() - t0
                comp_tokens = int(new_token_ids.shape[0])

                print(
                    f"[run_eval] ({idx}/{len(items)}) {case_id} [{mode}] "
                    f"prompt_tok={prompt_len} comp_tok={comp_tokens} latency={latency_s:.2f}s",
                    flush=True,
                )
                outputs.append(
                    {
                        "case_id": case_id,
                        "mode": mode,
                        "raw_output": raw_text,
                        "latency_s": round(latency_s, 3),
                        "prompt_tokens": prompt_len,
                        "completion_tokens": comp_tokens,
                    }
                )
        finally:
            # Persist newly compiled Triton/FLA autotune caches without risking shard failure on contention
            try:
                hf_cache_vol.commit()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[run_eval] Warning: non-fatal hf_cache_vol.commit() error after batch: {exc}",
                    flush=True,
                )

        return outputs


def score_predictions_against_dataset(
    dataset_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    mode: str,
) -> list["EvalExampleResult"]:
    """Deterministically score raw model predictions against ground-truth eval records."""
    from ml.eval.metrics import EvalExampleResult
    from ml.rewards import parse_model_output, score_prediction

    pred_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for pred in prediction_rows:
        key = (pred["case_id"], pred.get("mode", mode))
        if key in pred_by_key:
            raise ValueError(f"Duplicate prediction entry for case_id={key[0]!r}, mode={key[1]!r}")
        pred_by_key[key] = pred

    results: list[EvalExampleResult] = []
    for row in dataset_rows:
        case_id = row["case_id"]
        pred = pred_by_key.get((case_id, mode))
        if pred is None:
            raise KeyError(f"Missing prediction for case_id={case_id!r}, mode={mode!r}")
        raw_out = pred.get("raw_output", "")
        source_text = row.get("source_text")
        reference = row["reference"]

        ver = score_prediction(raw_out, reference, source_text=source_text)
        parsed = parse_model_output(raw_out).parsed
        results.append(
            EvalExampleResult(
                case_id=case_id,
                category=row.get("category", "uncategorized"),
                mode=mode,
                document_type=str(reference.get("document_type", "unknown")),
                raw_output=raw_out,
                parsed_output=parsed,
                verification=ver,
                reference=reference,
                source_text=source_text,
                latency_s=float(pred.get("latency_s", 0.0)),
                prompt_tokens=int(pred.get("prompt_tokens", 0)),
                completion_tokens=int(pred.get("completion_tokens", 0)),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return results


def _prepare_inference_payloads(
    dataset_rows: list[dict[str, Any]],
    modes: list[str],
    volume_prefix: str = "",
    max_upload_edge: int = DEFAULT_MAX_UPLOAD_EDGE,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for mode in modes:
        for row in dataset_rows:
            item: dict[str, Any] = {
                "case_id": row["case_id"],
                "mode": mode,
            }
            if mode == "image":
                if volume_prefix:
                    rel_img = row.get("image_path")
                    if not rel_img:
                        raise ValueError(f"Row {row['case_id']} missing image_path for volume mode")
                    item["image_volume_path"] = str(Path(volume_prefix) / rel_img)
                else:
                    img_path = Path(row["_resolved_image_path"])
                    if not img_path.is_file():
                        raise FileNotFoundError(
                            f"Image not found for {row['case_id']}: {img_path}"
                        )
                    item["image_bytes"] = _encode_local_image_for_rpc(
                        img_path, max_edge=max_upload_edge
                    )
            elif mode == "text":
                source_text = row.get("source_text")
                if not source_text:
                    raise ValueError(f"Row {row['case_id']} missing source_text for text mode")
                item["source_text"] = source_text
            else:
                raise ValueError(f"Invalid mode: {mode}")
            payloads.append(item)
    return payloads


def run_evaluation(
    *,
    dataset: str = "data/processed/seed_baseline_20/eval.jsonl",
    report: str = "ml/eval/reports/baseline_20.md",
    predictions_out: str = "",
    predictions_in: str = "",
    model_id: str = BASE_MODEL_ID,
    adapter_path: str = "",
    mode: str = "image",
    prompt_path: str = str(DEFAULT_PROMPT_PATH),
    title: str = "",
    max_new_tokens: int = 1536,
    enable_thinking: bool = False,
    min_pixels: int = 0,
    max_pixels: int = 0,
    volume_prefix: str = "",
    chunk_size: int = DEFAULT_RPC_CHUNK_SIZE,
    concurrency: int = 1,
    limit: int = 0,
) -> dict[str, Any]:
    """Run Modal H100 evaluation (or offline rescoring) and write Markdown + JSON artifacts."""
    from ml.eval.metrics import compute_eval_summary, format_eval_markdown
    from ml.rewards import load_prompt

    if mode not in {"image", "text", "both"}:
        raise ValueError(f"--mode must be 'image', 'text', or 'both'; got {mode!r}")
    if concurrency < 1:
        raise ValueError(f"--concurrency must be >= 1; got {concurrency!r}")

    dataset_path = Path(dataset)
    report_path = Path(report)
    dataset_rows = load_eval_dataset(dataset_path, limit=limit)
    if not dataset_rows:
        raise ValueError(f"No evaluation records found in {dataset_path}")

    modes = ["image", "text"] if mode == "both" else [mode]

    if predictions_in:
        pred_in_path = Path(predictions_in)
        raw_predictions = [
            json.loads(line)
            for line in pred_in_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        prompt_text = load_prompt(Path(prompt_path))
        payloads = _prepare_inference_payloads(
            dataset_rows,
            modes,
            volume_prefix=volume_prefix,
        )
        runner = VlmEvalRunner(
            model_id=model_id,
            adapter_path=adapter_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        raw_predictions = []
        if concurrency > 1 and len(payloads) > 1:
            # Spread payloads evenly across parallel Modal H100 containers via `.map(...)`
            # while respecting `chunk_size` in local RPC mode to stay well under payload caps.
            n_workers = min(concurrency, len(payloads))
            per_shard = max(1, (len(payloads) + n_workers - 1) // n_workers)
            if not volume_prefix:
                per_shard = min(per_shard, max(1, chunk_size))
            shards = [payloads[i : i + per_shard] for i in range(0, len(payloads), per_shard)]
            mapped_results = runner.infer_batch.map(
                shards,
                kwargs={
                    "prompt": prompt_text,
                    "max_new_tokens": max_new_tokens,
                    "enable_thinking": enable_thinking,
                    "reload_datasets_vol": bool(volume_prefix),
                },
            )
            for shard_out in mapped_results:
                raw_predictions.extend(shard_out)
        else:
            step = max(1, chunk_size)
            for idx in range(0, len(payloads), step):
                chunk = payloads[idx : idx + step]
                chunk_out = runner.infer_batch.remote(
                    items=chunk,
                    prompt=prompt_text,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=enable_thinking,
                    reload_datasets_vol=bool(volume_prefix and idx == 0),
                )
                raw_predictions.extend(chunk_out)

    # Avoid clobbering `predictions_in` unless `predictions_out` is explicitly set to another path.
    pred_out_path: Path | None = None
    if predictions_out:
        pred_out_path = Path(predictions_out)
    elif not predictions_in:
        pred_out_path = dataset_path.parent / f"predictions_{report_path.stem}.jsonl"

    if pred_out_path is not None:
        pred_out_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_out_path.open("w", encoding="utf-8") as fh:
            for rec in raw_predictions:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    primary_mode = "image" if "image" in modes else "text"
    primary_results = score_predictions_against_dataset(
        dataset_rows, raw_predictions, mode=primary_mode
    )
    primary_summary = compute_eval_summary(primary_results)

    text_diag_summary: dict[str, Any] | None = None
    if mode == "both":
        text_results = score_predictions_against_dataset(
            dataset_rows, raw_predictions, mode="text"
        )
        text_diag_summary = compute_eval_summary(text_results)

    model_label = f"{model_id} (+ {adapter_path})" if adapter_path else model_id
    report_title = title or f"Evaluation Report — {report_path.stem}"
    prompt_display = Path(prompt_path)
    try:
        prompt_display = prompt_display.resolve().relative_to(REPO_ROOT)
    except ValueError:
        pass
    notes = [
        f"Greedy decoding (`do_sample=False`, `max_new_tokens={max_new_tokens}`, `enable_thinking={enable_thinking}`).",
        f"Prompt template: `{prompt_display.as_posix()}`.",
    ]

    md_text = format_eval_markdown(
        title=report_title,
        model_id=model_label,
        dataset_label=dataset_path.as_posix(),
        mode=mode,
        results=primary_results,
        summary=primary_summary,
        text_diagnostic_summary=text_diag_summary,
        notes=notes,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md_text, encoding="utf-8")

    summary_json_path = report_path.with_suffix(".summary.json")
    summary_payload: dict[str, Any] = {
        "model_id": model_label,
        "dataset": dataset_path.as_posix(),
        "mode": mode,
        "summary": primary_summary,
    }
    if text_diag_summary is not None:
        summary_payload["text_diagnostic_summary"] = text_diag_summary
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    ov = primary_summary["overall"]
    print(f"\n[run_eval] Wrote report: {report_path}")
    print(f"[run_eval] Wrote summary JSON: {summary_json_path}")
    if pred_out_path is not None:
        print(f"[run_eval] Wrote raw predictions: {pred_out_path}")
    print(
        f"[run_eval] Mean reward={ov['mean_reward']:.3f} | "
        f"Schema(strict)={ov['schema_validity_rate'] * 100:.1f}% | "
        f"Med F1={ov['medication_name_f1'] * 100:.1f}% | "
        f"Rem Recall={(ov['valid_reminder_proposal_recall'] or 0.0) * 100:.1f}% | "
        f"False Rem Rate={(ov['prediction_false_reminder_proposal_rate'] or 0.0) * 100:.1f}% "
        f"(unmatched={ov['unmatched_invented_reminder_count']}) | "
        f"Ineligible Leak={(ov['ineligible_case_leakage_rate'] or 0.0) * 100:.1f}%"
    )
    return summary_payload


@app.local_entrypoint()
def main(
    dataset: str = "data/processed/seed_baseline_20/eval.jsonl",
    report: str = "ml/eval/reports/baseline_20.md",
    predictions_out: str = "",
    predictions_in: str = "",
    model_id: str = BASE_MODEL_ID,
    adapter_path: str = "",
    mode: str = "image",
    prompt_path: str = str(DEFAULT_PROMPT_PATH),
    title: str = "",
    max_new_tokens: int = 1536,
    enable_thinking: bool = False,
    min_pixels: int = 0,
    max_pixels: int = 0,
    volume_prefix: str = "",
    chunk_size: int = DEFAULT_RPC_CHUNK_SIZE,
    concurrency: int = 1,
    limit: int = 0,
) -> None:
    """Modal CLI entrypoint wrapping `run_evaluation`."""
    run_evaluation(
        dataset=dataset,
        report=report,
        predictions_out=predictions_out,
        predictions_in=predictions_in,
        model_id=model_id,
        adapter_path=adapter_path,
        mode=mode,
        prompt_path=prompt_path,
        title=title,
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        volume_prefix=volume_prefix,
        chunk_size=chunk_size,
        concurrency=concurrency,
        limit=limit,
    )
