"""End-to-end live verification client for the deployed Modal serving API.

Tests:
1. `GET /health` readiness & model catalog
2. CORS preflight (`OPTIONS /analyze`) for browser frontend access
3. Negative validation checks (empty upload, non-image upload, invalid `model` param)
4. `POST /analyze?model=finetuned` across US prescription, discharge summary,
   caregiver note, blurry/glare safety case, and non-medical image
5. `POST /compare` live Base vs. Fine-Tuned comparison on a safety contrast image

Usage:
    uv run python ml/serve/verify_live_api.py --base-url https://<workspace>--elderly-medical-agent-api.modal.run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_IMAGES_DIR = REPO_ROOT / "data" / "processed" / "v1" / "eval_holdout" / "images"

DEFAULT_TEST_CASES: tuple[dict[str, Any], ...] = (
    {
        "name": "us_prescription_mixed",
        "filename": "diag15_102_rx_mixed.png",
        "expected_doc_type": "prescription",
        "expect_non_empty_meds": True,
        "expect_actions_any": {"create_reminder"},
    },
    {
        "name": "discharge_summary_stop_hold_prn",
        "filename": "diag15_104_discharge_mixed.png",
        "expected_doc_type": "discharge_summary",
        "expect_non_empty_meds": True,
        "expect_actions_any": {"mark_discontinued", "mark_held", "prn_no_schedule"},
    },
    {
        "name": "caregiver_note_mixed",
        "filename": "diag15_109_caregiver_mixed.png",
        "expected_doc_type": "caregiver_note",
        "expect_non_empty_meds": True,
        "expect_actions_any": {"log_history_event"},
    },
    {
        "name": "glare_safety_abstention",
        "filename": "diag15_111_glare_bottle.png",
        "expected_doc_type": "pill_bottle",
        "expect_non_empty_meds": True,
        "expect_actions_any": {"needs_review"},
        "forbid_actions": {"create_reminder"},
    },
    {
        "name": "non_medical_receipt",
        "filename": "diag15_115_non_medical.png",
        "expected_doc_type": "non_medical",
        "expect_non_empty_meds": False,
        "forbid_actions": {"create_reminder"},
    },
)


def _check_case_contract(case: dict[str, Any], payload: dict[str, Any]) -> list[str]:
    """Validate HTTP response payload against schema and case-specific clinical expectations."""
    failures: list[str] = []
    validation = payload.get("validation") or {}
    if not validation.get("schema_valid"):
        failures.append(f"schema_valid=False errors={validation.get('errors')}")

    record = payload.get("record")
    if not isinstance(record, dict):
        failures.append("missing parsed record object")
        return failures

    doc_type = record.get("document_type")
    expected_doc_type = case.get("expected_doc_type")
    if expected_doc_type and doc_type != expected_doc_type:
        failures.append(f"document_type={doc_type!r} != expected {expected_doc_type!r}")

    meds = record.get("medications") or []
    if case.get("expect_non_empty_meds") and not meds:
        failures.append("expected non-empty medications[]")
    if case.get("expect_non_empty_meds") is False and meds:
        failures.append(f"expected empty medications[], got {len(meds)}")

    actions = {m.get("proposed_action") for m in meds if isinstance(m, dict)}
    expect_any = case.get("expect_actions_any") or set()
    if expect_any and not (actions & expect_any):
        failures.append(f"expected one of {sorted(expect_any)}, got {sorted(actions)}")

    forbid = case.get("forbid_actions") or set()
    if actions & forbid:
        failures.append(f"forbidden proposed_action leaked: {sorted(actions & forbid)}")

    for idx, med in enumerate(meds):
        quote = (med or {}).get("source_quote")
        if not isinstance(quote, str) or not quote.strip():
            failures.append(f"med[{idx}] missing non-empty source_quote")

    meta = payload.get("metadata") or {}
    if not meta.get("image_sha256"):
        failures.append("metadata.image_sha256 missing")
    if not isinstance(meta.get("latency_ms"), int) or meta["latency_ms"] <= 0:
        failures.append(f"invalid metadata.latency_ms={meta.get('latency_ms')!r}")

    return failures


def verify_live_api(
    base_url: str,
    *,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    compare_filename: str = "diag15_111_glare_bottle.png",
    timeout_s: float = 300.0,
    skip_compare: bool = False,
    api_token: str | None = None,
) -> dict[str, Any]:
    """Run full live contract verification against a deployed Modal API URL."""
    base_url = base_url.rstrip("/")
    resolved_token = (
        api_token if api_token is not None else os.environ.get("API_AUTH_TOKEN", "")
    ).strip()
    default_headers = {"Authorization": f"Bearer {resolved_token}"} if resolved_token else {}
    report: dict[str, Any] = {
        "base_url": base_url,
        "checks": {},
        "cases": [],
        "compare": None,
        "all_passed": True,
    }

    with httpx.Client(
        base_url=base_url,
        headers=default_headers,
        timeout=timeout_s,
        follow_redirects=True,
    ) as client:
        # 1. GET /health
        t0 = time.perf_counter()
        health_resp = client.get("/health")
        health_ms = round((time.perf_counter() - t0) * 1000)
        health_json = (
            health_resp.json()
            if health_resp.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        health_ok = (
            health_resp.status_code == 200
            and health_json.get("status") == "ok"
            and health_json.get("models", {}).get("finetuned", {}).get("checkpoint_ready") is True
        )
        report["checks"]["health"] = {
            "passed": health_ok,
            "status_code": health_resp.status_code,
            "latency_ms": health_ms,
            "payload": health_json,
        }
        print(
            f"[verify] GET /health -> {health_resp.status_code} ({health_ms}ms) "
            f"status={health_json.get('status')} checkpoint_ready="
            f"{health_json.get('models', {}).get('finetuned', {}).get('checkpoint_ready')}"
        )
        if not health_ok:
            report["all_passed"] = False

        # 2. CORS preflight
        cors_resp = client.options(
            "/analyze",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        acao = cors_resp.headers.get("access-control-allow-origin")
        cors_ok = cors_resp.status_code == 200 and acao in {"*", "http://localhost:5173"}
        report["checks"]["cors"] = {
            "passed": cors_ok,
            "status_code": cors_resp.status_code,
            "allow_origin": acao,
            "allow_methods": cors_resp.headers.get("access-control-allow-methods"),
        }
        print(
            f"[verify] OPTIONS /analyze (CORS) -> {cors_resp.status_code} "
            f"allow-origin={acao!r}"
        )
        if not cors_ok:
            report["all_passed"] = False

        # 3. Error contract checks (no GPU call triggered)
        empty_img_resp = client.post(
            "/analyze",
            files={"file": ("empty.png", b"", "image/png")},
        )
        bad_img_resp = client.post(
            "/analyze",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        bad_model_resp = client.post(
            "/analyze?model=invalid_model",
            files={"file": ("empty.png", b"", "image/png")},
        )
        neg_ok = (
            empty_img_resp.status_code == 400
            and bad_img_resp.status_code == 415
            and bad_model_resp.status_code == 422
        )
        report["checks"]["error_contracts"] = {
            "passed": neg_ok,
            "empty_image_status": empty_img_resp.status_code,
            "non_image_status": bad_img_resp.status_code,
            "invalid_model_status": bad_model_resp.status_code,
        }
        print(
            f"[verify] Error contracts -> empty={empty_img_resp.status_code} (expect 400), "
            f"non_image={bad_img_resp.status_code} (expect 415), "
            f"invalid_model={bad_model_resp.status_code} (expect 422)"
        )
        if not neg_ok:
            report["all_passed"] = False

        # 4. POST /analyze?model=finetuned across clinical document types
        for case in DEFAULT_TEST_CASES:
            img_path = images_dir / case["filename"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Verification image not found: {img_path}")
            t_req = time.perf_counter()
            with img_path.open("rb") as fh:
                resp = client.post(
                    "/analyze",
                    params={"model": "finetuned"},
                    files={"file": (img_path.name, fh, "image/png")},
                )
            wall_ms = round((time.perf_counter() - t_req) * 1000)
            payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            failures = []
            if resp.status_code != 200:
                failures.append(f"HTTP {resp.status_code}: {payload}")
            else:
                failures.extend(_check_case_contract(case, payload))

            passed = len(failures) == 0
            if not passed:
                report["all_passed"] = False

            record = payload.get("record") or {}
            meds = record.get("medications") or []
            meta = payload.get("metadata") or {}
            med_summary = [
                f"{m.get('name')} ({m.get('dosage')}) -> {m.get('proposed_action')}"
                for m in meds
                if isinstance(m, dict)
            ]
            case_entry = {
                "name": case["name"],
                "filename": case["filename"],
                "passed": passed,
                "status_code": resp.status_code,
                "wall_latency_ms": wall_ms,
                "server_latency_ms": meta.get("latency_ms"),
                "inference_latency_ms": meta.get("inference_latency_ms"),
                "document_type": record.get("document_type"),
                "schema_valid": (payload.get("validation") or {}).get("schema_valid"),
                "medications": med_summary,
                "failures": failures,
            }
            report["cases"].append(case_entry)
            status_tag = "PASS" if passed else "FAIL"
            print(
                f"[verify] [{status_tag}] {case['name']} ({case['filename']}) -> "
                f"doc_type={record.get('document_type')} wall={wall_ms}ms "
                f"infer={meta.get('inference_latency_ms')}ms meds={med_summary}"
            )
            if failures:
                print(f"         failures: {failures}")

        # 5. POST /compare (parallel Base vs. Fine-Tuned)
        if not skip_compare:
            cmp_path = images_dir / compare_filename
            if not cmp_path.is_file():
                raise FileNotFoundError(f"Compare image not found: {cmp_path}")
            t_cmp = time.perf_counter()
            with cmp_path.open("rb") as fh:
                cmp_resp = client.post(
                    "/compare",
                    files={"file": (cmp_path.name, fh, "image/png")},
                )
            cmp_wall_ms = round((time.perf_counter() - t_cmp) * 1000)
            cmp_payload = (
                cmp_resp.json()
                if cmp_resp.headers.get("content-type", "").startswith("application/json")
                else {}
            )
            cmp_ok = (
                cmp_resp.status_code == 200
                and cmp_payload.get("finetuned") is not None
                and cmp_payload.get("base") is not None
                and (cmp_payload.get("finetuned", {}).get("validation") or {}).get("schema_valid")
                is True
            )
            if not cmp_ok:
                report["all_passed"] = False

            cmp_summary = cmp_payload.get("comparison") or {}
            report["compare"] = {
                "filename": compare_filename,
                "passed": cmp_ok,
                "status_code": cmp_resp.status_code,
                "wall_latency_ms": cmp_wall_ms,
                "finetuned_inference_ms": (
                    (cmp_payload.get("finetuned") or {}).get("metadata") or {}
                ).get("inference_latency_ms"),
                "base_inference_ms": (
                    (cmp_payload.get("base") or {}).get("metadata") or {}
                ).get("inference_latency_ms"),
                "comparison": cmp_summary,
                "errors": cmp_payload.get("errors"),
            }
            tag = "PASS" if cmp_ok else "FAIL"
            print(
                f"[verify] [{tag}] POST /compare ({compare_filename}) -> "
                f"wall={cmp_wall_ms}ms ft_doc={cmp_summary.get('finetuned_document_type')} "
                f"base_doc={cmp_summary.get('base_document_type')} "
                f"ft_rem={cmp_summary.get('finetuned_reminder_count')} "
                f"base_rem={cmp_summary.get('base_reminder_count')} "
                f"diffs={cmp_summary.get('action_differences')}"
            )

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify deployed Elderly Medical Agent Modal API")
    parser.add_argument("--base-url", required=True, help="Deployed Modal HTTPS base URL")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Directory containing holdout verification PNGs",
    )
    parser.add_argument(
        "--compare-filename",
        default="diag15_111_glare_bottle.png",
        help="Image filename inside --images-dir for POST /compare",
    )
    parser.add_argument(
        "--skip-compare",
        action="store_true",
        help="Skip POST /compare (useful for quick finetuned-only smoke checks)",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to write JSON verification report",
    )
    parser.add_argument(
        "--api-token",
        default=None,
        help="Optional Bearer token (defaults to API_AUTH_TOKEN env var when set)",
    )
    args = parser.parse_args()

    report = verify_live_api(
        args.base_url,
        images_dir=args.images_dir,
        compare_filename=args.compare_filename,
        skip_compare=args.skip_compare,
        api_token=args.api_token,
    )
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[verify] Wrote report: {args.report_out}")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
