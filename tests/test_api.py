"""Black-box FastAPI integration tests for VERIFIRE (Milestone M4)."""

from __future__ import annotations

import csv
import io
import struct
import zlib

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app

CANONICAL_PILLARS = [
    "Fee & Financial Trap",
    "Recruiter Identity",
    "Compensation Realism",
    "Off-Platform & Urgency",
    "Linguistic Patterns",
]


def _make_png_bytes(width: int = 120, height: int = 80, text_chunks: dict[str, str] | None = None) -> bytes:
    """Create a valid in-memory PNG, optionally injecting tEXt metadata chunks."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(24, 32, 48))
    img.save(buf, format="PNG")
    raw = buf.getvalue()

    if not text_chunks:
        return raw

    # Insert tEXt chunks right before the IEND chunk (last 12 bytes)
    assert raw.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
    prefix = raw[:-12]
    iend = raw[-12:]

    extra = bytearray()
    for key, value in text_chunks.items():
        payload = key.encode("latin-1") + b"\x00" + value.encode("utf-8")
        crc = zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF
        extra.extend(struct.pack(">I", len(payload)))
        extra.extend(b"tEXt")
        extra.extend(payload)
        extra.extend(struct.pack(">I", crc))

    return prefix + bytes(extra) + iend


def test_health_metrics_and_presets_endpoints() -> None:
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["model_version"]
        assert health["engine"] in ("LGBMClassifier", "HistGradientBoostingClassifier")
        assert health["live_inference_ms"] >= 0.0

        metrics_resp = client.get("/api/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["test_metrics"]["pr_auc"] >= 0.90
        assert metrics["test_metrics"]["f1"] >= 0.85
        assert len(metrics["ablation_comparison"]) == 3

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets_body = presets_resp.json()
        assert len(presets_body["presets"]) == 4
        ids = [p["id"] for p in presets_body["presets"]]
        assert ids == ["preset_1", "preset_2", "preset_3", "preset_4"]


def test_analyze_endpoint_all_presets_and_validation() -> None:
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        scores: dict[str, float] = {}

        for item in presets:
            posting = item["posting"]
            resp = client.post("/api/analyze", json=posting)
            assert resp.status_code == 200
            data = resp.json()
            scores[item["id"]] = data["risk_score"]

            assert 0.0 <= data["risk_score"] <= 100.0
            assert 0.5 <= data["confidence"] <= 1.0
            assert data["inference_ms"] >= 0.0
            assert [p["name"] for p in data["pillars"]] == CANONICAL_PILLARS
            assert 3 <= len(data["action_checklist"]) <= 5

            desc = posting["description"]
            prev_end = -1
            for span in data["highlights"]:
                assert 0 <= span["start"] < span["end"] <= len(desc)
                assert span["start"] >= prev_end
                assert desc[span["start"] : span["end"]] == span["phrase"]
                prev_end = span["end"]

        assert scores["preset_1"] < 25.0
        assert scores["preset_4"] < 25.0
        assert scores["preset_2"] > 80.0
        assert scores["preset_3"] > 80.0

        # Blank title & description -> 422
        invalid_resp = client.post(
            "/api/analyze",
            json={
                "title": "   ",
                "company": "Acme Corp",
                "description": "",
            },
        )
        assert invalid_resp.status_code == 422


def test_analyze_batch_json_and_csv_and_error_codes() -> None:
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        postings = [p["posting"] for p in presets]

        # 1. Object payload {"postings": [...]}
        resp_obj = client.post("/api/analyze-batch", json={"postings": postings})
        assert resp_obj.status_code == 200
        body_obj = resp_obj.json()
        assert body_obj["total"] == 4
        scores = [r["risk_score"] for r in body_obj["results"]]
        assert scores == sorted(scores, reverse=True), "Batch results must be sorted descending by risk_score"
        summary = body_obj["summary"]
        assert (
            summary["critical_scam"]
            + summary["high_risk"]
            + summary["moderate_caution"]
            + summary["low_risk"]
        ) == 4
        assert summary["low_risk"] >= 2
        assert summary["critical_scam"] >= 2

        csv_rows = list(csv.reader(io.StringIO(body_obj["csv_content"])))
        assert len(csv_rows) == 5  # header + 4 rows

        # 2. Bare JSON array [...]
        resp_arr = client.post("/api/analyze-batch", json=postings)
        assert resp_arr.status_code == 200
        assert resp_arr.json()["total"] == 4

        # 3. CSV multipart upload
        csv_buf = io.StringIO()
        writer = csv.DictWriter(
            csv_buf,
            fieldnames=[
                "title",
                "company",
                "recruiter_email",
                "application_url",
                "salary_text",
                "location",
                "description",
            ],
        )
        writer.writeheader()
        for p in postings:
            writer.writerow(p)

        resp_csv = client.post(
            "/api/analyze-batch",
            files={"file": ("batch.csv", csv_buf.getvalue().encode("utf-8"), "text/csv")},
        )
        assert resp_csv.status_code == 200
        body_csv = resp_csv.json()
        assert body_csv["total"] == 4
        csv_scores = [r["risk_score"] for r in body_csv["results"]]
        assert csv_scores == sorted(csv_scores, reverse=True)

        # 4. Unsupported content-type -> 415
        resp_415 = client.post(
            "/api/analyze-batch",
            content=b"title,description\nTest,Hello",
            headers={"Content-Type": "text/plain"},
        )
        assert resp_415.status_code == 415

        # 5. Empty batch -> 422
        assert client.post("/api/analyze-batch", json={"postings": []}).status_code == 422
        assert client.post("/api/analyze-batch", json=[]).status_code == 422
        assert (
            client.post(
                "/api/analyze-batch",
                files={"file": ("empty.csv", b"title,description\n", "text/csv")},
            ).status_code
            == 422
        )


def test_analyze_image_fallback_embedded_text_and_invalid_bytes() -> None:
    with TestClient(app) as client:
        # 1. Valid blank PNG -> HTTP 200 (graceful fallback when local OCR binary absent)
        blank_png = _make_png_bytes()
        resp_blank = client.post(
            "/api/analyze-image",
            files={"file": ("screenshot.png", blank_png, "image/png")},
        )
        assert resp_blank.status_code == 200
        data_blank = resp_blank.json()
        assert data_blank["image_info"] == {"format": "PNG", "width": 120, "height": 80}
        if not data_blank["ocr_available"]:
            assert data_blank["ocr_engine"] == "unavailable_fallback"
            assert data_blank["extracted_text"] == ""
            assert data_blank["analysis"] is None
            assert data_blank["warning"]

        # 2. PNG with embedded tEXt chunk containing scam details -> extracts & analyzes
        scam_text = (
            "URGENT HIRING! Pay refundable registration fee of Rs 1500 via UPI within 2 hours. "
            "Contact HR on WhatsApp https://wa.me/919845123490. Direct provisional offer letter, "
            "no coding test required!"
        )
        tagged_png = _make_png_bytes(text_chunks={"Description": scam_text})
        resp_tagged = client.post(
            "/api/analyze-image",
            files={"file": ("scam_post.png", tagged_png, "image/png")},
            data={"title": "Urgent Campus Intern"},
        )
        assert resp_tagged.status_code == 200
        data_tagged = resp_tagged.json()
        assert "1500" in data_tagged["extracted_text"] or "URGENT HIRING" in data_tagged["extracted_text"]
        assert data_tagged["analysis"] is not None
        assert data_tagged["analysis"]["risk_score"] > 55.0

        # 3. Corrupt / non-image bytes -> HTTP 400
        resp_corrupt = client.post(
            "/api/analyze-image",
            files={"file": ("not_an_image.png", b"not-valid-png-bytes-12345", "image/png")},
        )
        assert resp_corrupt.status_code == 400


def test_adaption_observatory_endpoints_mocked(monkeypatch) -> None:
    import backend.adaption_client as ac

    class _FakeResp:
        def __init__(self, payload: dict, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, headers: dict, timeout: float):
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("/datasets"):
            return _FakeResp(
                {
                    "datasets": [
                        {
                            "dataset_id": "ds-123",
                            "name": "verifire_sample",
                            "status": "succeeded",
                            "kind": "uploaded",
                            "row_count": 320,
                            "updated_at": "2026-12-11T10:00:00Z",
                            "evaluation_summary": {
                                "grade_before": "C",
                                "grade_after": "A",
                                "score_before": 5.0,
                                "score_after": 9.5,
                                "improvement_percent": 90.0,
                            },
                        }
                    ]
                }
            )
        if url.endswith("/autoscientist"):
            return _FakeResp({"runs": []})
        if url.endswith("/autoscientist/models"):
            return _FakeResp(
                {
                    "models": [
                        {
                            "id": "Qwen/Qwen3.5-4B",
                            "display_name": "Qwen3.5 4B",
                            "model_size": "4B",
                            "train_with_reasoning": True,
                        }
                    ]
                }
            )
        return _FakeResp(
            {
                "dataset_id": "ds-123",
                "status": "succeeded",
                "quality": {
                    "grade_before": "C",
                    "grade_after": "A",
                    "score_before": 5.0,
                    "score_after": 9.5,
                    "percentile_after": 33,
                    "improvement_percent": 90.0,
                },
                "raw_results": {
                    "gains": {"overall_percentage_gain": 90.0},
                    "metrics": {
                        "timings": {"data_loading": 0.25, "original_quality": 1.0, "enhanced_quality": 1.5},
                        "row_counts": {"input": 320},
                    },
                },
            }
        )

    monkeypatch.setenv("ADAPTION_API_KEY", "pt_live_test_mock_key")
    monkeypatch.setattr(ac.httpx, "get", _fake_get)

    with TestClient(app) as client:
        r1 = client.get("/api/adaption/datasets")
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["configured"] is True
        assert body1["connected"] is True
        assert len(body1["datasets"]) == 1
        assert body1["datasets"][0]["dataset_id"] == "ds-123"

        r2 = client.get("/api/adaption/datasets/ds-123/evaluation")
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["quality"]["grade_after"] == "A"
        assert body2["gains"]["overall_percentage_gain"] == 90.0
        assert body2["input_rows"] == 320

        r3 = client.get("/api/adaption/autoscientist/runs")
        assert r3.status_code == 200
        assert r3.json()["configured"] is True

        r4 = client.get("/api/adaption/autoscientist/models")
        assert r4.status_code == 200
        assert r4.json()[0]["id"] == "Qwen/Qwen3.5-4B"


def test_security_headers_and_healthz() -> None:
    with TestClient(app) as client:
        resp = client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert "camera=()" in resp.headers.get("permissions-policy", "")
        assert "default-src 'self'" in resp.headers.get("content-security-policy", "")
