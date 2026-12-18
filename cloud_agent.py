# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright", "openai"]
# ///

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from openai import OpenAI
from playwright.sync_api import sync_playwright

GA6_URL = os.environ["GA6_URL"]
PUBLIC_REPO = os.environ["PUBLIC_REPO"]
GH_PAT = os.environ["GH_PAT"]
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aipipe.org/openai/v1").rstrip("/")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

POLL_SECONDS = 25
MAX_RUNTIME_SECONDS = 5 * 3600  # 5 hours (safely under 6h GitHub Actions limit)
FORBIDDEN_PATTERNS = [
    r"@ds\.study\.iitm\.ac\.in",
    r"quizSign=",
    r"ghp_[A-Za-z0-9_]+",
    r"github_pat_[A-Za-z0-9_]+",
    r"sk-[A-Za-z0-9_\-]+",
    r"AIza[0-9A-Za-z_\-]{20,}",
    r"gsk_[A-Za-z0-9_]+",
]

# Per-provider cooldown timestamps so 429 models back off instead of getting hammered
PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}


def mask_in_logs(value: str | None):
    """Register a dynamic string with GitHub Actions so it is redacted as *** in public logs."""
    if value:
        print(f"::add-mask::{value}", flush=True)


def sanitize_log_text(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    for pat in FORBIDDEN_PATTERNS:
        cleaned = re.sub(pat, "[REDACTED]", cleaned, flags=re.I)
    return cleaned[:max_len]


def restore_session() -> str:
    raw = base64.b64decode(os.environ["GA6_STORAGE_STATE"])
    path = Path("/tmp/storage_state.json")
    path.write_bytes(raw)
    return str(path)


def safe_goto(page, url: str, timeout_ms: int = 25000):
    """Navigate with networkidle, falling back cleanly if background polling keeps the network busy."""
    try:
        page.goto(url, wait_until="networkidle", timeout=timeout_ms)
    except Exception:
        if page.url == "about:blank":
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        else:
            page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)


def is_full_score(body_text: str) -> bool:
    return bool(
        re.search(r"Best score:\s*1(?:\.0+)?\b", body_text)
        or re.search(r"Best mark:\s*1(?:\.0+)?\s*out of\s*1\b", body_text, re.I)
    )


def _coerce_exact_int(val):
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str) and re.fullmatch(r"\$?\s*-?\d[\d,]*", val.strip()):
        return int(val.replace("$", "").replace(",", "").strip())
    return val


def validate_payload(data: dict) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "Payload is not a JSON object"
    assignment = data.get("assignment")
    if (
        not isinstance(assignment, str)
        or len(assignment.strip()) < 3
        or assignment.strip() in ("EXACT-ID", "<exact ID string>")
    ):
        return False, f"Invalid assignment: {assignment}"
    values = data.get("values")
    if not isinstance(values, dict) or len(values) < 2:
        return False, "Missing or insufficient values"
    for k, v in values.items():
        if not re.fullmatch(r"D\d+", str(k)):
            return False, f"Bad date key: {k}"
        coerced = _coerce_exact_int(v)
        if not isinstance(coerced, int) or isinstance(coerced, bool):
            return False, f"Non-integer value for {k}: {v}"
    return True, "OK"


def check_date_continuity(values: dict) -> tuple[bool, str]:
    nums = sorted(int(str(k)[1:]) for k in values.keys())
    missing = [n for n in range(nums[0], nums[-1] + 1) if n not in nums]
    if missing:
        return False, f"Missing date sequence numbers: {missing}"
    return True, "OK"


def _suspicious_values_reason(values: dict[str, int]) -> str | None:
    if len(values) < 4:
        return None
    round_1000 = sum(1 for v in values.values() if v % 1000 == 0)
    if round_1000 / len(values) >= 0.8:
        return f"{round_1000}/{len(values)} values are exact multiples of 1000"
    return None


def normalize_report(data: dict) -> dict:
    cleaned_vals = {
        str(k).strip(): _coerce_exact_int(v)
        for k, v in data["values"].items()
    }
    sorted_vals = dict(sorted(cleaned_vals.items(), key=lambda kv: int(kv[0][1:])))
    return {
        "assignment": str(data["assignment"]).strip(),
        "values": sorted_vals,
    }


def _parse_int_amount(val) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(val))
    if not m:
        return None
    return int(round(float(m.group(0).replace(",", ""))))


def _walk_json(obj, values: dict, assignment_box: list):
    if isinstance(obj, dict):
        labels = obj.get("labels") or obj.get("dates") or obj.get("x")
        nums = obj.get("values") or obj.get("data") or obj.get("y")
        if isinstance(labels, list) and isinstance(nums, list) and len(labels) == len(nums):
            for lbl, raw in zip(labels, nums):
                if re.fullmatch(r"D\d+", str(lbl).strip()):
                    parsed = _parse_int_amount(raw)
                    if parsed is not None:
                        values[str(lbl).strip()] = parsed

        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("assignment", "assignment_id", "assignmentid") and isinstance(v, str) and len(v.strip()) >= 4:
                assignment_box.insert(0, v.strip())
            elif kl == "id" and isinstance(v, str) and len(v.strip()) >= 16 and re.fullmatch(r"[A-Za-z0-9_\-]+", v.strip()):
                assignment_box.append(v.strip())

            if re.fullmatch(r"D\d+", str(k)):
                num = _parse_int_amount(v)
                if num is not None:
                    values[str(k)] = num
            else:
                _walk_json(v, values, assignment_box)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                date_key = None
                amount = None
                for k, v in item.items():
                    if isinstance(v, str) and re.fullmatch(r"D\d+", v.strip()):
                        date_key = v.strip()
                    elif str(k).lower() in ("value", "amount", "y", "revenue", "sales", "dollars", "total", "price"):
                        amount = _parse_int_amount(v)
                if date_key and amount is not None:
                    values[date_key] = amount
            _walk_json(item, values, assignment_box)


def deterministic_extract(bundle: dict) -> dict | None:
    values: dict[str, int] = {}
    assignment_box: list[str] = []

    for item in bundle.get("network", []):
        try:
            _walk_json(json.loads(item.get("body", "")), values, assignment_box)
        except Exception:
            pass

    js = bundle.get("js_dump", {})

    for raw_json in js.get("jsonScripts", []):
        try:
            _walk_json(json.loads(raw_json), values, assignment_box)
        except Exception:
            pass
    _walk_json(js.get("d3Data", []), values, assignment_box)
    _walk_json(js.get("echarts", []), values, assignment_box)

    for ch in js.get("chartjs", []):
        labels = ch.get("labels") or []
        for ds in ch.get("datasets") or []:
            for lbl, raw in zip(labels, ds.get("data") or []):
                if re.fullmatch(r"D\d+", str(lbl).strip()):
                    num = _parse_int_amount(raw.get("y") if isinstance(raw, dict) else raw)
                    if num is not None:
                        values[str(lbl).strip()] = num

    for traces in js.get("plotly", []):
        for tr in traces if isinstance(traces, list) else []:
            for lbl, raw in zip(tr.get("x") or [], tr.get("y") or []):
                if re.fullmatch(r"D\d+", str(lbl).strip()):
                    num = _parse_int_amount(raw)
                    if num is not None:
                        values[str(lbl).strip()] = num

    for series_list in js.get("highcharts", []):
        for s in series_list if isinstance(series_list, list) else []:
            for pt in s.get("data") or []:
                lbl = str(pt.get("name") or pt.get("category") or pt.get("x") or "").strip()
                if re.fullmatch(r"D\d+", lbl):
                    num = _parse_int_amount(pt.get("y"))
                    if num is not None:
                        values[lbl] = num

    text_sources = list(bundle.get("tooltips", []))
    text_sources.extend(
        f"{x.get('aria') or ''} {x.get('text') or ''}" for x in js.get("svgLabels", [])
    )
    for txt in text_sources:
        for d_key, raw_num in re.findall(r"\b(D\d+)\b[^0-9\-]{1,25}\$?(-?\d[\d,]*(?:\.\d+)?)", txt):
            num = _parse_int_amount(raw_num)
            if num is not None:
                values.setdefault(d_key, num)

    if not assignment_box:
        body_text = js.get("bodyText", "")
        m = re.search(r"Assignment(?:\s*ID)?\s*[:#\-]\s*([A-Za-z0-9][A-Za-z0-9_\-]{3,})", body_text, re.I)
        if m:
            assignment_box.append(m.group(1).strip())
        else:
            m_hex = re.search(r"\b([0-9a-f]{24})\b", body_text)
            if m_hex:
                assignment_box.append(m_hex.group(1))

    if assignment_box and len(values) >= 2:
        candidate = normalize_report({"assignment": assignment_box[0], "values": values})
        ok, ok_msg = validate_payload(candidate)
        continuous, gap_msg = check_date_continuity(candidate["values"])
        if ok and continuous:
            return candidate
        print(
            f"Deterministic partial match rejected (ok={ok}:{ok_msg}, continuous={continuous}:{gap_msg}, "
            f"values={len(values)})."
        )
    else:
        print(
            f"Deterministic miss (assignments={len(assignment_box)}, values={len(values)}, "
            f"net={len(bundle.get('network', []))}, d3={len(js.get('d3Data', []))}, "
            f"chartjs={len(js.get('chartjs', []))}, echarts={len(js.get('echarts', []))}, "
            f"tooltips={len(bundle.get('tooltips', []))}, svg={len(js.get('svgLabels', []))})."
        )
    return None


def probe_chart_js(page) -> dict:
    return page.evaluate(r"""() => {
        const dump = {
            bodyText: document.body ? document.body.innerText.slice(0, 6000) : "",
            jsonScripts: Array.from(document.querySelectorAll('script[type="application/json"]'))
                .map(s => s.textContent).filter(Boolean).slice(0, 10),
            scripts: Array.from(document.scripts)
                .filter(s => s.type !== "application/json")
                .map(s => s.textContent).filter(Boolean).slice(0, 10),
            chartjs: [], plotly: [], highcharts: [], echarts: [], d3Data: [], svgLabels: []
        };
        if (window.Chart && typeof window.Chart.getChart === "function") {
            document.querySelectorAll("canvas").forEach(c => {
                const inst = window.Chart.getChart(c);
                if (inst && inst.data) dump.chartjs.push(inst.data);
            });
        }
        document.querySelectorAll(".js-plotly-plot").forEach(el => {
            if (el.data) dump.plotly.push(el.data);
        });
        if (window.Highcharts && Array.isArray(window.Highcharts.charts)) {
            window.Highcharts.charts.filter(Boolean).forEach(ch => {
                dump.highcharts.push(ch.series.map(s => ({
                    name: s.name,
                    data: s.data.map(p => ({ name: p.name, x: p.x, y: p.y, category: p.category }))
                })));
            });
        }
        if (window.echarts && typeof window.echarts.getInstanceByDom === "function") {
            document.querySelectorAll("div, canvas").forEach(el => {
                try {
                    const inst = window.echarts.getInstanceByDom(el);
                    const opt = inst && inst.getOption();
                    if (opt) dump.echarts.push({ xAxis: opt.xAxis, series: opt.series });
                } catch (e) {}
            });
        }
        const seenD3 = new Set();
        document.querySelectorAll("svg circle, svg rect, svg path, svg g").forEach(el => {
            if (dump.d3Data.length < 150 && el.__data__ !== undefined && el.__data__ !== null) {
                try {
                    const s = JSON.stringify(el.__data__);
                    if (s && s.length < 2000 && !seenD3.has(s)) {
                        seenD3.add(s);
                        dump.d3Data.push(el.__data__);
                    }
                } catch (e) {}
            }
        });
        document.querySelectorAll("svg [aria-label], svg title, svg [data-value], svg [data-date], svg text").forEach(el => {
            const text = el.textContent?.trim();
            const aria = el.getAttribute("aria-label");
            if (text || aria) {
                dump.svgLabels.push({ tag: el.tagName, text, aria });
            }
        });
        return dump;
    }""")


def hover_sweep_chart(page) -> list[str]:
    observations = set()
    page.evaluate(r"""() => {
        const lines = (document.body?.innerText || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
        window.__ga6Baseline = new Set(lines);
    }""")

    def read_tooltip():
        res = page.evaluate(r"""() => {
            const tips = Array.from(document.querySelectorAll(
                '[role="tooltip"], .tooltip, .chartjs-tooltip, .hovertext, .highcharts-tooltip, #tooltip'
            )).map(e => (e.innerText || e.textContent || "").trim()).filter(Boolean);
            const base = window.__ga6Baseline || new Set();
            const curr = (document.body?.innerText || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
            const diff = curr.filter(line => !base.has(line));
            return { tip: tips.join(" | "), diff: diff.join(" | ") };
        }""")
        if res.get("tip"):
            observations.add(res["tip"])
        if res.get("diff"):
            observations.add(res["diff"])

    svg_points = page.locator("svg circle, svg rect")
    pt_count = min(svg_points.count(), 120)
    for idx in range(pt_count):
        try:
            box = svg_points.nth(idx).bounding_box()
            if box and 0 < box["width"] < 300 and box["height"] > 0:
                page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.wait_for_timeout(20)
                read_tooltip()
        except Exception:
            pass

    target = page.locator("canvas, svg").first
    if target.count() > 0:
        box = target.bounding_box()
        if box:
            for y_frac in [0.12, 0.28, 0.45, 0.62, 0.78, 0.90]:
                y = box["y"] + box["height"] * y_frac
                for i in range(60):
                    x = box["x"] + (box["width"] * (i + 0.5) / 60)
                    page.mouse.move(x, y)
                    page.wait_for_timeout(15)
                    read_tooltip()

    return sorted(observations)


def _strip_and_parse_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _build_compact_bundle(bundle: dict) -> dict:
    js = bundle.get("js_dump", {})
    has_structured = bool(
        bundle.get("network")
        or js.get("jsonScripts")
        or js.get("d3Data")
        or js.get("echarts")
        or js.get("chartjs")
        or js.get("plotly")
        or js.get("highcharts")
        or bundle.get("tooltips")
    )
    compact = {
        "bodyText": js.get("bodyText", "")[:2500],
        "tooltips": bundle.get("tooltips", [])[:150],
        "d3Data": js.get("d3Data", [])[:120],
        "echarts": js.get("echarts", []),
        "chartjs": js.get("chartjs", []),
        "plotly": js.get("plotly", []),
        "highcharts": js.get("highcharts", []),
        "svgLabels": js.get("svgLabels", [])[:120],
        "jsonScripts": js.get("jsonScripts", [])[:5],
        "network": bundle.get("network", [])[:6],
    }
    if not has_structured:
        compact["scripts"] = [s[:2000] for s in js.get("scripts", [])[:4]]
    return compact


def _get_llm_providers() -> list[dict]:
    """4 independent free-tier quota pools interleaved for accuracy and zero single-provider lockouts."""
    providers = []
    gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    openrouter_headers = {"X-Title": "GA6-Chart-Watcher"}

    # 1. Gemini Hydrogen + Flash-Lite (separate per-model free buckets)
    if GEMINI_API_KEY:
        providers.append({
            "label": "gemini-4-hydrogen",
            "model": "gemini-4-hydrogen",
            "base_url": gemini_url,
            "api_key": GEMINI_API_KEY,
            "extra": {"reasoning_effort": "low"},
            "vision": True,
            "max_chars": 14000,
        })
        providers.append({
            "label": "gemini-3.5-flash-lite",
            "model": "gemini-3.5-flash-lite",
            "base_url": gemini_url,
            "api_key": GEMINI_API_KEY,
            "extra": {"temperature": 0},
            "vision": True,
            "max_chars": 14000,
        })

    # 2. OpenRouter independent free Vision pool
    if OPENROUTER_API_KEY:
        providers.append({
            "label": "openrouter/nemotron-3.5-super-vl:free",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": OPENROUTER_API_KEY,
            "extra": {"temperature": 0},
            "headers": openrouter_headers,
            "vision": True,
            "max_chars": 14000,
        })

    # 3. AI Pipe OpenAI Vision (student quota)
    if LLM_API_KEY:
        providers.append({
            "label": "openai/gpt-6-luna",
            "model": "gpt-6-luna",
            "base_url": LLM_BASE_URL,
            "api_key": LLM_API_KEY,
            "extra": {"reasoning_effort": "low"},
            "vision": True,
            "max_chars": 14000,
        })

    # 4. Separate high-quota Gemini 3.1 Flash-Lite + 3.8 Flash
    if GEMINI_API_KEY:
        providers.append({
            "label": "gemini-3.1-flash-lite",
            "model": "gemini-3.1-flash-lite",
            "base_url": gemini_url,
            "api_key": GEMINI_API_KEY,
            "extra": {"temperature": 0},
            "vision": True,
            "max_chars": 14000,
        })
        providers.append({
            "label": "gemini-3.8-flash",
            "model": "gemini-3.8-flash",
            "base_url": gemini_url,
            "api_key": GEMINI_API_KEY,
            "extra": {"temperature": 0},
            "vision": True,
            "max_chars": 14000,
        })

    # 5. OpenRouter auto-routed free pool
    if OPENROUTER_API_KEY:
        providers.append({
            "label": "openrouter/free",
            "model": "openrouter/free",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": OPENROUTER_API_KEY,
            "extra": {"temperature": 0},
            "headers": openrouter_headers,
            "vision": True,
            "max_chars": 14000,
        })

    # 6. Groq free tier (trimmed to stay safely under 8K TPM)
    if GROQ_API_KEY:
        providers.append({
            "label": "groq/gpt-oss-120b",
            "model": "openai/gpt-oss-120b",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": GROQ_API_KEY,
            "extra": {"temperature": 0},
            "vision": False,
            "max_chars": 9000,
        })
        providers.append({
            "label": "groq/qwen3.8-27b",
            "model": "qwen/qwen3.8-27b",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": GROQ_API_KEY,
            "extra": {"temperature": 0},
            "vision": False,
            "max_chars": 9000,
        })
        providers.append({
            "label": "groq/gpt-oss-20b",
            "model": "openai/gpt-oss-20b",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": GROQ_API_KEY,
            "extra": {"temperature": 0},
            "vision": False,
            "max_chars": 9000,
        })

    # 7. AI Pipe lightweight Vision fallback
    if LLM_API_KEY:
        providers.append({
            "label": "openai/gpt-4o-mini",
            "model": "gpt-4o-mini",
            "base_url": LLM_BASE_URL,
            "api_key": LLM_API_KEY,
            "extra": {"temperature": 0},
            "vision": True,
            "max_chars": 14000,
        })

    return providers


def _register_rate_limit_cooldown(label: str, exc: Exception) -> int:
    msg = str(exc).lower()
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    retry_after_raw = headers.get("retry-after") or headers.get("Retry-After")

    if any(tok in msg for tok in ("perday", "per day", "daily", "limit: 0", "insufficient_quota", "exceeded your current quota", "budget", "billing")):
        cooldown = 1800
    else:
        cooldown = 65
        if retry_after_raw:
            try:
                cooldown = max(30, min(300, int(float(retry_after_raw)) + 2))
            except ValueError:
                pass
        else:
            m = re.search(r"retry(?:\s+in|\s+after)?\s+(\d+(?:\.\d+)?)\s*s", msg)
            if m:
                cooldown = max(30, min(300, int(float(m.group(1))) + 2))

    PROVIDER_COOLDOWN_UNTIL[label] = time.time() + cooldown
    return cooldown


def soonest_provider_wait(skip_labels: set[str] | None = None) -> int | None:
    now = time.time()
    skip = skip_labels or set()
    waits = []
    for prov in _get_llm_providers():
        if prov["label"] in skip:
            continue
        until = PROVIDER_COOLDOWN_UNTIL.get(prov["label"], 0.0)
        if until <= now:
            return 0
        waits.append(int(until - now))
    return min(waits) if waits else None


def llm_extract_with_fallbacks(
    bundle: dict,
    screenshot_b64: str | None,
    skip_labels: set[str] | None = None,
) -> tuple[dict, str] | tuple[None, None]:
    all_providers = _get_llm_providers()
    if not all_providers:
        raise RuntimeError("No LLM API keys configured (set GEMINI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY).")

    skip = skip_labels or set()
    untried = [p for p in all_providers if p["label"] not in skip]
    if not untried:
        return None, None

    now = time.time()
    providers = [p for p in untried if PROVIDER_COOLDOWN_UNTIL.get(p["label"], 0.0) <= now]
    if not providers:
        wait_s = soonest_provider_wait(skip) or 60
        raise RuntimeError(f"ALL_COOLDOWN:{wait_s}")

    compact_raw = json.dumps(_build_compact_bundle(bundle))
    last_err = None
    best_fallback: tuple[dict, str] | None = None

    for prov in providers:
        compact_json = compact_raw[:prov.get("max_chars", 14000)]
        prompt = (
            "Extract the exact chart data from the structured dump AND the attached chart image (if provided).\n"
            'Return ONLY valid JSON matching this schema: {"assignment": "<exact ID string>", "values": {"D01": <integer>, "D02": <integer>}}\n'
            "Rules:\n"
            "1. Every date value must be an exact whole-dollar integer (no decimals, no commas, no $).\n"
            "2. Do NOT copy placeholder text or invent/guess numbers—read exact values from the data, tooltips, or chart.\n"
            "3. Include EVERY single date code shown on the chart (do not skip any date).\n"
            "4. Copy the exact assignment ID shown on the page.\n"
            "5. Never include emails, URLs, or tokens.\n\n"
            f"Structured page data:\n{compact_json}"
        )

        # max_retries=0 stops hidden SDK retry storms that blow past free-tier RPM/RPD caps
        client = OpenAI(
            base_url=prov["base_url"],
            api_key=prov["api_key"],
            timeout=40.0,
            max_retries=0,
            default_headers=prov.get("headers") or {},
        )
        attempts = [
            (prov["vision"] and bool(screenshot_b64), True, prov["extra"]),
            (prov["vision"] and bool(screenshot_b64), False, {}),
            (False, False, {}),
        ]
        if not (prov["vision"] and bool(screenshot_b64)):
            attempts = [(False, True, prov["extra"]), (False, False, {})]

        for use_vision, use_json_mode, extra_kwargs in attempts:
            if use_vision:
                content = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"}},
                ]
            else:
                content = prompt

            try:
                kwargs = {
                    "model": prov["model"],
                    "messages": [{"role": "user", "content": content}],
                    **extra_kwargs,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                resp = client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or ""
                parsed = _strip_and_parse_json(raw)
                ok, msg = validate_payload(parsed)
                if not ok:
                    print(f"Provider {prov['label']} failed validation ({msg}), trying next...")
                    last_err = ValueError(msg)
                    break

                report = normalize_report(parsed)
                continuous, gap_msg = check_date_continuity(report["values"])
                suspicious_msg = _suspicious_values_reason(report["values"])
                if continuous and not suspicious_msg:
                    print(f"Extracted via {prov['label']} ({len(report['values'])} contiguous dates).")
                    return report, prov["label"]

                reason = gap_msg if not continuous else suspicious_msg
                print(f"Provider {prov['label']} flagged ({reason}); saving backup and trying next model...")
                if best_fallback is None or (continuous and not check_date_continuity(best_fallback[0]["values"])[0]):
                    best_fallback = (report, prov["label"])
                break
            except Exception as exc:
                err_name = type(exc).__name__
                err_code = getattr(exc, "status_code", "")
                detail = sanitize_log_text(exc)
                if err_code == 429 or err_name == "RateLimitError":
                    cd = _register_rate_limit_cooldown(prov["label"], exc)
                    print(f"Provider {prov['label']} 429 (cooldown {cd}s): {detail}")
                    last_err = exc
                    break
                if err_code in (401, 402, 403, 404) or err_name in ("AuthenticationError", "NotFoundError"):
                    PROVIDER_COOLDOWN_UNTIL[prov["label"]] = time.time() + 3600
                    print(f"Provider {prov['label']} disabled 1h ({err_name} {err_code}): {detail}")
                    last_err = exc
                    break
                print(f"Provider {prov['label']} error ({err_name} {err_code}): {detail}")
                last_err = exc

    if best_fallback is not None:
        print(f"Using best schema-valid fallback report from {best_fallback[1]}.")
        return best_fallback

    raise last_err or RuntimeError("All remaining LLM providers failed.")


def push_to_public_repo(report: dict) -> str:
    repo_dir = Path("/tmp/public_repo")
    if repo_dir.exists():
        subprocess.run(["rm", "-rf", str(repo_dir)], check=True)

    remote_url = f"https://x-access-token:{GH_PAT}@github.com/{PUBLIC_REPO}.git"
    subprocess.run(["git", "clone", remote_url, str(repo_dir)], check=True)

    files = {
        "report.json": json.dumps(report, indent=2) + "\n",
        "README.md": f"# GA6 Night Chart Report\n\n- Assignment: `{report['assignment']}`\n- Dates: `{len(report['values'])}`\n",
        "extract.txt": (
            "Headless Playwright + deterministic/multimodal LLM cloud agent (GitHub Actions):\n"
            "1. Polled GA6 every 25s using authenticated browser storage state.\n"
            "2. Captured network payloads, D3/ECharts/Chart.js/Plotly/Highcharts/SVG DOM, hover tooltips, and in-memory chart screenshot.\n"
            "3. Extracted and schema-validated whole-dollar integers per date code across independent free-tier providers with rate-limit backoff, then pushed an atomic commit.\n"
        ),
    }

    for fname, content in files.items():
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, content, re.IGNORECASE):
                raise RuntimeError(f"Blocked push: sensitive pattern {pat} in {fname}")
        (repo_dir / fname).write_text(content, encoding="utf-8")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo_dir, text=True).strip()

    git("config", "user.name", "ga6-chart-watcher")
    git("config", "user.email", "actions@users.noreply.github.com")
    git("add", "report.json", "README.md", "extract.txt")
    if git("status", "--porcelain"):
        git("commit", "-m", f"Publish report for {report['assignment']}")
        git("push", "origin", "HEAD")
    else:
        print("Report unchanged from latest commit; reusing existing permalink.")
    sha = git("rev-parse", "HEAD")
    return f"https://github.com/{PUBLIC_REPO}/blob/{sha}/report.json"


def scrape_chart(context, chart_url: str, settle_ms: int = 2500) -> tuple[dict, str]:
    chart_page = context.new_page()
    network_payloads = []

    def on_response(resp):
        try:
            ctype = resp.headers.get("content-type", "")
            if any(t in ctype for t in ("json", "csv", "text/plain", "javascript")):
                if not any(skip in resp.url for skip in ("google", "analytics", "gtag", "fonts", "cdn.jsdelivr", "cdnjs")):
                    network_payloads.append({
                        "url_path": resp.url.split("?")[0],
                        "body": resp.text()[:25000],
                    })
        except Exception:
            pass

    chart_page.on("response", on_response)

    try:
        safe_goto(chart_page, chart_url)
        chart_page.wait_for_timeout(settle_ms)
        jpg_bytes = chart_page.screenshot(type="jpeg", quality=80, full_page=True)
        screenshot_b64 = base64.b64encode(jpg_bytes).decode("ascii")
        bundle = {
            "network": network_payloads,
            "js_dump": probe_chart_js(chart_page),
            "tooltips": hover_sweep_chart(chart_page),
        }
        return bundle, screenshot_b64
    finally:
        if not chart_page.is_closed():
            chart_page.close()


def main():
    start = time.time()
    state_path = restore_session()
    print("Configured LLM providers:", [p["label"] for p in _get_llm_providers()])

    cached_url: str | None = None
    cached_bundle: dict | None = None
    cached_screenshot_b64: str | None = None
    skip_deterministic = False
    tried_providers: set[str] = set()
    submitted_payloads: set[str] = set()
    rescrape_done = False

    def reset_window_state():
        nonlocal cached_url, cached_bundle, cached_screenshot_b64
        nonlocal skip_deterministic, rescrape_done
        cached_url = None
        cached_bundle = None
        cached_screenshot_b64 = None
        skip_deterministic = False
        tried_providers.clear()
        submitted_payloads.clear()
        rescrape_done = False

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(storage_state=state_path)
        page = context.new_page()
        safe_goto(page, GA6_URL)

        while time.time() - start < MAX_RUNTIME_SECONDS:
            if "accounts.google.com" in page.url:
                print("ERROR: Session expired and redirected to Google Sign-In.")
                sys.exit(1)

            try:
                refresh_btn = page.get_by_role("button", name=re.compile("Refresh status", re.I))
                if refresh_btn.count() > 0:
                    refresh_btn.first.click()
                    page.wait_for_timeout(2000)

                body = page.inner_text("body")
            except Exception as exc:
                print(f"[{time.strftime('%H:%M:%S')}] Page read error ({type(exc).__name__}). Reloading GA6...")
                safe_goto(page, GA6_URL)
                time.sleep(POLL_SECONDS)
                continue

            if is_full_score(body):
                print("Already scored 1/1. Stopping.")
                sys.exit(0)

            if "No chart currently available" in body:
                if cached_url is not None:
                    reset_window_state()
                print(f"[{time.strftime('%H:%M:%S')}] Closed. Sleeping {POLL_SECONDS}s...")
                time.sleep(POLL_SECONDS)
                continue

            chart_link = page.locator(
                'a[href*="q-night-chart-server"], a[href*="questionData"]'
            ).or_(page.get_by_role("link", name=re.compile("Open your chart", re.I)))

            try:
                href = chart_link.first.get_attribute("href", timeout=5000)
            except Exception:
                print(f"[{time.strftime('%H:%M:%S')}] Page glitch or loading state (no chart link found). Reloading GA6...")
                safe_goto(page, GA6_URL)
                time.sleep(POLL_SECONDS)
                continue

            if not href:
                print(f"[{time.strftime('%H:%M:%S')}] Chart link has no href yet. Sleeping {POLL_SECONDS}s...")
                time.sleep(POLL_SECONDS)
                continue

            origin = "/".join(page.url.split("/")[:3])
            chart_url = href if href.startswith("http") else (origin + href)
            mask_in_logs(href)
            mask_in_logs(chart_url)

            if chart_url != cached_url:
                reset_window_state()
                cached_url = chart_url
                print(f"[{time.strftime('%H:%M:%S')}] WINDOW OPEN!")

            if cached_bundle is None:
                try:
                    settle = 3500 if rescrape_done else 2500
                    cached_bundle, cached_screenshot_b64 = scrape_chart(context, chart_url, settle_ms=settle)
                    print(f"[{time.strftime('%H:%M:%S')}] Chart scraped and cached for this window.")
                except Exception as exc:
                    print(f"Chart page scrape error ({type(exc).__name__}). Retrying in 10s...")
                    time.sleep(10)
                    continue

            try:
                report = None if skip_deterministic else deterministic_extract(cached_bundle)
                used_deterministic = report is not None
                active_provider = "deterministic" if used_deterministic else None

                if used_deterministic:
                    print(f"Extracted deterministically ({len(report['values'])} dates, 0 LLM calls).")
                else:
                    report, active_provider = llm_extract_with_fallbacks(
                        cached_bundle,
                        cached_screenshot_b64,
                        skip_labels=tried_providers,
                    )
                    if report is None:
                        if not rescrape_done:
                            print("All models tried without 1/1; running one fresh chart re-scrape in case data loaded late...")
                            cached_bundle = None
                            cached_screenshot_b64 = None
                            skip_deterministic = False
                            tried_providers.clear()
                            rescrape_done = True
                            time.sleep(5)
                        else:
                            print(f"[{time.strftime('%H:%M:%S')}] All extractors tried for this window; monitoring for delayed grading or next window...")
                            time.sleep(POLL_SECONDS)
                        continue

                ok, msg = validate_payload(report)
            except Exception as exc:
                msg_str = str(exc)
                if msg_str.startswith("ALL_COOLDOWN:"):
                    wait_s = min(60, max(20, int(msg_str.split(":")[1])))
                    print(f"[{time.strftime('%H:%M:%S')}] All providers cooling down from rate limits; waiting {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                err_code = getattr(exc, "status_code", "")
                sleep_s = 65 if (err_code == 429 or type(exc).__name__ == "RateLimitError") else 15
                print(f"All active extractors failed ({type(exc).__name__} {err_code}). Waiting {sleep_s}s...")
                time.sleep(sleep_s)
                continue

            if not ok:
                print(f"Validation failed ({msg}). Rotating to next extractor...")
                if used_deterministic:
                    skip_deterministic = True
                elif active_provider:
                    tried_providers.add(active_provider)
                time.sleep(3)
                continue

            payload_sig = json.dumps(report, sort_keys=True)
            if payload_sig in submitted_payloads:
                if used_deterministic:
                    print("Deterministic payload already submitted without 1/1; rotating to Vision LLMs.")
                    skip_deterministic = True
                elif active_provider:
                    print(f"Provider {active_provider} matched an already-submitted payload; rotating to next model.")
                    tried_providers.add(active_provider)
                time.sleep(2)
                continue

            try:
                permalink = push_to_public_repo(report)
                print(f"Published: {permalink}")
            except Exception as exc:
                print(f"Git publish error ({type(exc).__name__}). Retrying in 10s...")
                time.sleep(10)
                continue

            try:
                page.locator("input[type='url'], input[type='text']").last.fill(permalink, timeout=10000)
                page.get_by_role("button", name=re.compile("Submit and grade", re.I)).first.click(timeout=10000)
            except Exception as exc:
                print(f"GA6 submit UI error ({type(exc).__name__}). Reloading GA6 and retrying in 10s...")
                safe_goto(page, GA6_URL)
                time.sleep(10)
                continue

            submitted_payloads.add(payload_sig)

            for _ in range(3):
                page.wait_for_timeout(5000)
                if is_full_score(page.inner_text("body")):
                    print("SUCCESS: 1/1 achieved!")
                    sys.exit(0)

            if used_deterministic:
                print("Deterministic submission did not score 1/1; rotating to Vision LLMs (reusing cached scrape).")
                skip_deterministic = True
            elif active_provider:
                print(f"Submission via {active_provider} did not score 1/1; rotating to next untried model (reusing cached scrape).")
                tried_providers.add(active_provider)

            time.sleep(5)

        print("5-hour slice complete without solving. Signaling re-dispatch.")
        sys.exit(42)


if __name__ == "__main__":
    main()
