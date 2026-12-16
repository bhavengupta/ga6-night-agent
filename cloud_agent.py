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
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://aipipe.org/openai/v1")
LLM_API_KEY = os.environ["OPENAI_API_KEY"]
LLM_MODEL = "gpt-4o-mini"

POLL_SECONDS = 25
MAX_RUNTIME_SECONDS = 5 * 3600  # 5 hours (safely under 6h GitHub Actions limit)
FORBIDDEN_PATTERNS = [
    r"@ds\.study\.iitm\.ac\.in",
    r"quizSign=",
    r"ghp_[A-Za-z0-9_]+",
    r"github_pat_[A-Za-z0-9_]+",
    r"sk-[A-Za-z0-9_\-]+",
]


def mask_in_logs(value: str | None):
    """Register a dynamic string with GitHub Actions so it is redacted as *** in public logs."""
    if value:
        print(f"::add-mask::{value}", flush=True)


def restore_session() -> str:
    raw = base64.b64decode(os.environ["GA6_STORAGE_STATE"])
    path = Path("/tmp/storage_state.json")
    path.write_bytes(raw)
    return str(path)


def validate_payload(data: dict) -> tuple[bool, str]:
    if not isinstance(data, dict) or not isinstance(data.get("assignment"), str):
        return False, "Invalid assignment"
    values = data.get("values")
    if not isinstance(values, dict) or len(values) < 2:
        return False, "Missing values"
    for k, v in values.items():
        if not re.fullmatch(r"D\d+", str(k)):
            return False, f"Bad date key: {k}"
        if not isinstance(v, int) or isinstance(v, bool):
            return False, f"Non-integer value for {k}: {v}"
    return True, "OK"


def probe_chart_js(page) -> dict:
    return page.evaluate("""() => {
        const dump = {
            bodyText: document.body ? document.body.innerText.slice(0, 8000) : "",
            scripts: Array.from(document.scripts).map(s => s.textContent).filter(Boolean).slice(0, 15),
            chartjs: [], plotly: [], highcharts: [], svgLabels: []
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
        document.querySelectorAll("svg [aria-label], svg title, svg [data-value], svg [data-date]").forEach(el => {
            dump.svgLabels.push({
                tag: el.tagName,
                text: el.textContent?.trim(),
                aria: el.getAttribute("aria-label")
            });
        });
        return dump;
    }""")


def hover_sweep_chart(page) -> list[str]:
    observations = set()
    target = page.locator("canvas, svg").first
    if target.count() == 0:
        return []
    box = target.bounding_box()
    if not box:
        return []
    for y_frac in [0.25, 0.45, 0.65, 0.8]:
        y = box["y"] + box["height"] * y_frac
        for i in range(80):
            x = box["x"] + (box["width"] * (i + 0.5) / 80)
            page.mouse.move(x, y)
            page.wait_for_timeout(20)
            tip = page.evaluate("""() => {
                const els = Array.from(document.querySelectorAll(
                    '[role="tooltip"], .tooltip, .chartjs-tooltip, .hovertext, .highcharts-tooltip, #tooltip'
                ));
                return els.map(e => e.innerText || e.textContent).filter(Boolean).join(" | ");
            }""")
            if tip:
                observations.add(tip.strip())
    return sorted(observations)


def llm_extract(bundle: dict) -> dict:
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    prompt = (
        "Extract exact chart data as JSON: "
        '{"assignment":"EXACT-ID","values":{"D01":12345}}\n'
        "Whole-dollar integers only. No missing dates. No emails or tokens.\n\n"
        f"{json.dumps(bundle)[:45000]}"
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(resp.choices[0].message.content)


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
            "Headless Playwright + LLM cloud agent (GitHub Actions):\n"
            "1. Polled GA6 every 25s using authenticated browser storage state.\n"
            "2. Intercepted network JSON/text, probed Chart.js/Plotly/Highcharts/SVG DOM, and swept hover tooltips.\n"
            "3. Extracted and schema-validated whole-dollar integers per date code, then pushed an atomic commit.\n"
        ),
    }

    for fname, content in files.items():
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, content, re.IGNORECASE):
                raise RuntimeError(f"Blocked push: sensitive pattern {pat} in {fname}")
        (repo_dir / fname).write_text(content, encoding="utf-8")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo_dir, text=True).strip()

    git("config", "user.name", "ga6-night-agent")
    git("config", "user.email", "actions@users.noreply.github.com")
    git("add", "report.json", "README.md", "extract.txt")
    git("commit", "-m", f"Publish report for {report['assignment']}")
    git("push", "origin", "HEAD")
    sha = git("rev-parse", "HEAD")
    return f"https://github.com/{PUBLIC_REPO}/blob/{sha}/report.json"


def main():
    start = time.time()
    state_path = restore_session()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(storage_state=state_path)
        page = context.new_page()
        page.goto(GA6_URL, wait_until="networkidle")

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
                page.goto(GA6_URL, wait_until="networkidle")
                time.sleep(POLL_SECONDS)
                continue

            if "Best score: 1" in body:
                print("Already scored 1/1. Stopping.")
                sys.exit(0)

            if "No chart currently available" in body:
                print(f"[{time.strftime('%H:%M:%S')}] Closed. Sleeping {POLL_SECONDS}s...")
                time.sleep(POLL_SECONDS)
                continue

            # Verify the chart link actually exists (guards against loading states or transient glitches)
            chart_link = page.locator(
                'a[href*="q-night-chart-server"], a[href*="questionData"]'
            ).or_(page.get_by_role("link", name=re.compile("Open your chart", re.I)))

            try:
                href = chart_link.first.get_attribute("href", timeout=5000)
            except Exception:
                print(f"[{time.strftime('%H:%M:%S')}] Page glitch or loading state (no chart link found). Reloading GA6...")
                page.goto(GA6_URL, wait_until="networkidle")
                time.sleep(POLL_SECONDS)
                continue

            if not href:
                print(f"[{time.strftime('%H:%M:%S')}] Chart link has no href yet. Sleeping {POLL_SECONDS}s...")
                time.sleep(POLL_SECONDS)
                continue

            print(f"[{time.strftime('%H:%M:%S')}] WINDOW OPEN!")
            origin = "/".join(page.url.split("/")[:3])
            chart_url = href if href.startswith("http") else (origin + href)

            # Mask both relative and full dynamic chart URLs before any network/navigation call
            mask_in_logs(href)
            mask_in_logs(chart_url)

            chart_page = context.new_page()
            network_payloads = []

            def on_response(resp):
                try:
                    ctype = resp.headers.get("content-type", "")
                    if any(t in ctype for t in ("json", "text", "javascript")):
                        if any(k in resp.url for k in ("questionData", "api", "chart")):
                            network_payloads.append({
                                "url_path": resp.url.split("?")[0],
                                "body": resp.text()[:20000],
                            })
                except Exception:
                    pass

            chart_page.on("response", on_response)

            try:
                chart_page.goto(chart_url, wait_until="networkidle")
                chart_page.wait_for_timeout(2000)

                bundle = {
                    "network": network_payloads,
                    "js_dump": probe_chart_js(chart_page),
                    "tooltips": hover_sweep_chart(chart_page),
                }
                report = llm_extract(bundle)
                ok, msg = validate_payload(report)
            except Exception as exc:
                print(f"Chart extraction error ({type(exc).__name__}). Retrying in 10s...")
                time.sleep(10)
                continue
            finally:
                if not chart_page.is_closed():
                    chart_page.close()

            if not ok:
                print(f"Validation failed: {msg}. Retrying...")
                time.sleep(10)
                continue

            permalink = push_to_public_repo(report)
            print(f"Published: {permalink}")

            page.locator("input[type='url'], input[type='text']").last.fill(permalink)
            page.get_by_role("button", name=re.compile("Submit and grade", re.I)).first.click()
            page.wait_for_timeout(5000)

            if "Best score: 1" in page.inner_text("body"):
                print("SUCCESS: 1/1 achieved!")
                sys.exit(0)

            time.sleep(POLL_SECONDS)

        print("5-hour slice complete without solving. Signaling re-dispatch.")
        sys.exit(42)


if __name__ == "__main__":
    main()
