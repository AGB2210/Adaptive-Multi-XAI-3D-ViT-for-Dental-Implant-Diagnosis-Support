"""The app in a real browser: what a person clicks, and what they then see.

`test_app_api.py` drives the server over HTTP. These drive the page: the real
server on a free port, the toy scan and a tiny checkpoint, and Edge or Chrome
under Playwright doing what a demonstration does -- add a model in the dialog,
upload a scan, pick a tooth, change a threshold, explain a site -- and the
wrong things a person does too. Every test also fails on a script error in the
page, which no API test can see.

Not part of the CI gate: Playwright is not in requirements-app.txt, so on a
machine without it this module is skipped. Run it from its own venv, which
sees the installed packages and adds Playwright alone:

    python -m venv --system-site-packages .venv-e2e
    .venv-e2e\\Scripts\\python -m pip install -r requirements-e2e.txt
    .venv-e2e\\Scripts\\python -m pytest tests/test_browser.py

It uses the Edge or Chrome already installed, so `playwright install` (a
browser download) is not needed; with neither present the module is skipped.
"""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from app.server import create_app  # noqa: E402
from app.settings import load_settings  # noqa: E402
from tests.toy_scan import write_tiny_checkpoint, write_toy_scan  # noqa: E402

TINY_XAI = {"ig_steps": 4, "ig_batch": 2, "shap_samples": 2, "shap_batch": 2,
            "fusion_steps": 4, "default_gate_threshold": -0.25}
HOST = "127.0.0.1"
# Long enough for an analysis and a four-method explanation of the toy scan on
# a CPU; a real failure shows as a message on the page well before this.
WAIT_MS = 60_000


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("browser")
    ckpt = write_tiny_checkpoint(root / "upload" / "cv_fold0_best.pt")
    cal = root / "upload" / "calibration.json"
    cal.write_text(json.dumps({"temperature": 1.3, "gate_threshold": -0.2,
                               "gate_uncertainty": "margin",
                               "fitted_on": "validation split only"}))
    # Decision threshold 0, as in test_app_api: every site needs an implant, so
    # the feasibility rule decides each tile and a threshold change shows.
    metrics = root / "upload" / "best_val_metrics.json"
    metrics.write_text(json.dumps(
        {"thresholds": {"needs_implant": 0.0},
         "regression": {"available_height_mm": {"mae": 3.7}, "ridge_width_mm": {"mae": 2.6}}}))
    image, mask = write_toy_scan(root / "scan")
    notes = root / "notes.txt"
    notes.write_text("not a scan")
    return {"model": [ckpt, cal, metrics], "image": image, "mask": mask, "notes": notes}


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        for channel in ("msedge", "chrome", None):
            try:
                b = pw.chromium.launch(channel=channel) if channel else pw.chromium.launch()
                break
            except Exception:                   # this channel is not installed here
                continue
        else:
            pytest.skip("no Edge, Chrome or Playwright Chromium on this machine")
        yield b
        b.close()


class Server:
    """The app's own server, run in this process on a free port."""

    def __init__(self, data_dir, **xai):
        self.settings = load_settings("configs/app.yaml", data_dir=str(data_dir),
                                      device="cpu", port=free_port())
        self.settings.xai = {**TINY_XAI, **xai}
        self.app = create_app(self.settings)
        self.server = uvicorn.Server(uvicorn.Config(
            self.app, host=HOST, port=self.settings.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.settings.port}/"

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            if time.monotonic() > deadline or not self.thread.is_alive():
                raise RuntimeError("the app did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=30)


@pytest.fixture
def make_page(browser, tmp_path):
    """A page on a fresh server. A script error fails the test, and so does any
    request the server refuses, unless the test says it expects that one:
    `page.refusals_expected.append("/api/scans")`."""
    opened = []

    def open_page(**xai):
        server = Server(tmp_path / f"data{len(opened)}", **xai).__enter__()
        context = browser.new_context(viewport={"width": 1400, "height": 1000})
        page = context.new_page()
        page.errors, page.refused, page.refusals_expected = [], [], []
        page.on("pageerror", lambda err: page.errors.append(str(err)))
        # The browser logs every refused request as a console error too; those
        # are judged by URL below, so only the other console errors count here.
        page.on("console", lambda msg: msg.type == "error"
                and not msg.text.startswith("Failed to load resource")
                and page.errors.append(msg.text))
        page.on("response", lambda r: r.status >= 400 and page.refused.append(f"{r.status} {r.url}"))
        page.on("dialog", lambda dialog: dialog.accept())     # confirm() on Remove
        page.goto(server.url)
        page.wait_for_selector("#version-chip:not(:empty)")
        opened.append((server, context, page))
        return page

    yield open_page
    for server, context, page in opened:
        errors = list(page.errors)
        refused = [r for r in page.refused
                   if not any(path in r for path in page.refusals_expected)]
        context.close()
        server.__exit__(None, None, None)
        assert not errors, f"the page reported errors: {errors}"
        assert not refused, f"requests the server refused: {refused}"


def add_model(page, paths):
    page.click("#open-models")
    page.set_input_files("#model-form input[name=files]", [str(p) for p in paths])
    page.click("#model-form button[type=submit]")
    page.wait_for_selector("#model-list .active-label", timeout=WAIT_MS)
    page.click("#models-dialog .dialog-head button")


def analyse(page, files, mask=True):
    page.set_input_files("#scan-form input[name=image]", str(files["image"]))
    if mask:
        page.set_input_files("#scan-form input[name=mask]", str(files["mask"]))
    page.click("#scan-form button[type=submit]")


def analysed(page, files):
    """Add the model, upload the scan, and return once its RESULT is on the page.

    Not once the progress bar is hidden: it starts hidden, so that wait could
    return before the analysis had begun. On a busy machine a test then read
    the page early ('sites from' missing from `#scan-meta`), or removed a scan
    mid-analysis and the server's correct 409 counted as a page error --
    one run in four failed on 19 November, each test passing alone.
    """
    add_model(page, files["model"])
    analyse(page, files)
    page.wait_for_selector("#scan-columns:not([hidden])", timeout=WAIT_MS)
    page.wait_for_function(
        "() => document.querySelectorAll('#tooth-chart .tooth').length === 14"
        " && document.querySelector('#scan-meta').textContent.includes('sites from')"
        # The sites are written before the predictions; `model ...` joins the
        # line only when the predictions are in. textContent, not innerText,
        # which collapses the separator's double space.
        " && document.querySelector('#scan-meta').textContent.includes('  model ')",
        timeout=WAIT_MS)
    page.wait_for_selector("#scan-progress[hidden]", state="attached", timeout=WAIT_MS)


class TestFirstOpen:
    def test_the_page_says_what_to_do_first(self, make_page):
        page = make_page()
        assert page.is_visible("#empty-state")
        assert "Models" in page.inner_text("#empty-state")
        assert page.inner_text("#top-model") == "No model"
        assert page.inner_text("#scan-list") == "No scans yet."

    def test_the_configured_thresholds_are_filled_in(self, make_page):
        page = make_page()
        assert float(page.input_value("#rule-height")) == 12.0
        assert float(page.input_value("#rule-width")) == 6.0


class TestModels:
    def test_a_model_added_in_the_dialog_is_active(self, make_page, files):
        page = make_page()
        add_model(page, files["model"])
        assert page.inner_text("#top-model") != "No model"
        page.click("#open-models")
        listed = page.inner_text("#model-list")
        assert "Site model" in listed and "Active" in listed and "fold 0" in listed

    def test_a_file_that_is_not_a_model_is_refused_with_a_reason(self, make_page, files):
        page = make_page()
        page.refusals_expected.append("/api/models")
        page.click("#open-models")
        page.set_input_files("#model-form input[name=files]", str(files["model"][1]))
        page.click("#model-form button[type=submit]")
        page.wait_for_selector("#model-error:not(:empty)", timeout=WAIT_MS)
        assert page.inner_text("#model-error").strip()
        assert "No models yet" in page.inner_text("#model-list")


class TestScans:
    def test_a_scan_with_its_mask_is_analysed_site_by_site(self, make_page, files):
        page = make_page()
        analysed(page, files)
        tiles = page.query_selector_all("#tooth-chart .tooth")
        assert len(tiles) == 14
        assert all(t.get_attribute("title") for t in tiles)
        assert "with mask" in page.inner_text("#scan-list")
        assert "sites from" in page.inner_text("#scan-meta")

    def test_a_tooth_shows_its_prediction_and_the_models_input(self, make_page, files):
        page = make_page()
        analysed(page, files)
        page.click('#tooth-chart [data-tooth="36"]')
        page.wait_for_selector("#site-body:not([hidden])")
        assert page.get_attribute('#tooth-chart [data-tooth="36"]', "aria-selected") == "true"
        assert "mm" in page.inner_text("#site-figures")
        page.wait_for_selector("#viewer-card:not([hidden])")
        for plane in ("axial", "coronal", "sagittal"):
            assert page.eval_on_selector(f"#plane-{plane}", "c => c.width * c.height") > 0

    def test_a_threshold_change_rescores_without_running_the_model(self, make_page, files):
        page = make_page()
        analysed(page, files)
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        every_tile = ("status => [...document.querySelectorAll('#tooth-chart .tooth')]"
                      ".every(t => t.title.endsWith(status))")
        # As in test_app_api: every site needs an implant at decision threshold
        # 0, so half a millimetre makes all fourteen feasible and 90 none.
        page.fill("#rule-height", "0.5")
        page.fill("#rule-width", "0.5")
        page.wait_for_function(every_tile, arg="Needs implant · feasible", timeout=WAIT_MS)
        page.fill("#rule-height", "90")
        page.fill("#rule-width", "90")
        page.wait_for_function(every_tile, arg="Needs implant · not feasible", timeout=WAIT_MS)
        assert any("/score" in u for u in requests)
        assert not any("/analyse" in u for u in requests), "the model must not run again"
        page.click("#rules-reset")
        assert float(page.input_value("#rule-height")) == 12.0

    def test_an_implausible_threshold_is_refused_on_the_page(self, make_page, files):
        page = make_page()
        analysed(page, files)
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        page.fill("#rule-height", "200")
        page.wait_for_selector("#rule-error:not(:empty)", timeout=WAIT_MS)
        # Refused in the page, and the box says what is still applied.
        assert "Still scored at 12" in page.inner_text("#rule-error")
        page.wait_for_timeout(500)                  # past the 200 ms debounce
        assert not any("/score" in u for u in requests)

    def test_a_file_that_is_not_a_scan_is_refused_with_a_reason(self, make_page, files):
        page = make_page()
        add_model(page, files["model"])
        page.refusals_expected.append("/api/scans")
        page.set_input_files("#scan-form input[name=image]", str(files["notes"]))
        page.click("#scan-form button[type=submit]")
        page.wait_for_selector("#scan-error:not(:empty)", timeout=WAIT_MS)
        assert page.is_visible("#empty-state")

    def test_without_a_mask_or_a_localiser_the_scan_fails_and_says_why(self, make_page, files):
        page = make_page()
        add_model(page, files["model"])
        analyse(page, files, mask=False)
        page.wait_for_selector("#scan-progress.failed", timeout=WAIT_MS)
        assert "localiser" in page.inner_text("#scan-progress").lower()
        page.wait_for_selector("#reanalyse:not([hidden])")

    def test_a_removed_scan_is_gone_from_the_page(self, make_page, files):
        page = make_page()
        analysed(page, files)
        page.click("#remove-scan")
        page.wait_for_selector("#empty-state:not([hidden])")
        page.wait_for_function("() => document.querySelector('#scan-list').innerText.includes('No scans yet')")


class TestExplanations:
    def explain_all_four(self, page):
        page.click('#tooth-chart [data-tooth="36"]')
        page.wait_for_selector("#viewer-card:not([hidden])")
        page.select_option("#explain-target", "available_height_mm")
        page.check("#explain-force")
        page.click("#explain-run")
        page.wait_for_selector("#explain-result:not([hidden])", timeout=WAIT_MS)

    def test_the_four_methods_their_weights_and_the_selection_are_shown(self, make_page, files):
        page = make_page()
        analysed(page, files)
        self.explain_all_four(page)
        options = page.eval_on_selector_all("#overlay-select option", "os => os.map(o => o.value)")
        assert set(options) == {"", "attention_rollout", "gradcam", "integrated_gradients",
                                "gradient_shap", "fused"}
        # The blend is the answer by default, and is the overlay shown.
        assert page.input_value("#overlay-select") == "fused"
        assert "agreement-weighted fusion" in page.inner_text("#explain-routing")
        assert page.inner_text("#explain-weights").count("\n") >= 4
        diagnostics = page.inner_text("#explain-diagnostics")
        assert "Top-ranked method" in diagnostics and "Selection beats fusion" in diagnostics
        assert not page.is_disabled("#goto-peak")

    def test_in_select_mode_the_top_ranked_map_is_shown_first(self, make_page, files):
        page = make_page(adaptive_mode="select")
        analysed(page, files)
        self.explain_all_four(page)
        shown = page.input_value("#overlay-select")
        assert shown not in ("", "fused")
        assert "the answer" in page.inner_text("#explain-routing")

    def test_an_explanation_comes_back_when_the_tooth_is_reopened(self, make_page, files):
        page = make_page()
        analysed(page, files)
        self.explain_all_four(page)
        page.click('#tooth-chart [data-tooth="35"]')
        page.click('#tooth-chart [data-tooth="36"]')
        page.wait_for_selector("#explain-result:not([hidden])", timeout=WAIT_MS)
        assert "Saved earlier" in page.inner_text("#explain-routing")
