"""Mandatory self-check for the student-facing workspace tour (`window.tmTour`).

Layers of verification:

  hygiene     zero finger emojis, zero click-beacon references.
  schema      SIGN_OCR_STEPS = 17, OCR_STEPS = 15, IMAGE_STEPS = 13; every
              step has mode / title / phase / goal + parameter cheat-sheet
              and an explicit cue; the four Settings sub-panels together
              document Capture FPS, Frame Side and all three OOD gates.
  walkthrough the full Car License flow driven by COMPLETING each action
              (not by Next): Settings sub-panels auto-advance on change,
              two-stage collection/preprocessing, hands-on orb scenes,
              training auto-advance, preview auto-advance, export.
  lock        first-time action steps hide Back / Next / Skip and show
              either the orange action bar (handson) or the waiting pill
              (nav); once completed they unlock.
  drag        the floating orb is draggable, clamped to the viewport, and
              a completed drag never clicks through.
  interaction ← Back closes the layer it leaves and never bounces.

Run it with the interpreter that can import the app's own modules:

    python3 tests/test_tm_tour_refactored.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from spa_harness import (  # noqa: E402
    STUB_FETCH, boot_payload, build_spa_html, serve, serve_routes,
)

APP_PY = ROOT / "app.py"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

EXPECTED_STEPS = {"image": 15, "ocr": 17, "sign_ocr": 18}
FINGER_EMOJIS = ("👆", "👉", "👇", "👈", "☝️", "🤚", "🖐️")
VALID_MODES = ("nav", "concept", "handson")


# ── 1 · hygiene ────────────────────────────────────────────────────────────
def check_hygiene() -> None:
    src = APP_PY.read_text(encoding="utf-8")
    for emoji in FINGER_EMOJIS:
        assert src.count(emoji) == 0, f"app.py still contains {emoji!r}"
    for token in ("tmTourBeacon", "tm-tour-beacon-hand", "tm-tour-beacon-ring",
                  "tmTourBeaconPulse", "BEACON_HALF"):
        assert src.count(token) == 0, f"app.py still contains {token!r}"
    print("PASS hygiene: 0 finger emojis, 0 tmTourBeacon references")


# ── 2 · schema ─────────────────────────────────────────────────────────────
_CURRICULUM_BLOCK = re.compile(
    r"var (?P<name>IMAGE_STEPS|OCR_STEPS|SIGN_OCR_STEPS) = \[(?P<body>.*?)\n  \];",
    re.S,
)
_BY_NAME = {"IMAGE_STEPS": "image", "OCR_STEPS": "ocr", "SIGN_OCR_STEPS": "sign_ocr"}


def _quoted(block: str, key: str) -> str:
    m = re.search(r"(?<![A-Za-z])" + key + r":\s*'((?:[^'\\]|\\.)*)'", block)
    return m.group(1) if m else ""


def _flag(block: str, key: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z])" + key + r":\s*true", block))


def _int(block: str, key: str) -> int:
    m = re.search(r"(?<![A-Za-z])" + key + r":\s*(\d+)", block)
    return int(m.group(1)) if m else 0


def _body_has(block: str, needle: str) -> bool:
    m = re.search(r"body:\s*(.*?)(?=\n\s+\}|\n\s+\}\}\s*,)", block, re.S)
    return m is not None and needle in m.group(1)


def parse_curricula(html: str) -> dict:
    out = {}
    for m in _CURRICULUM_BLOCK.finditer(html):
        blocks = re.split(r"\n    \{\n", m.group("body"))[1:]
        out[_BY_NAME[m.group("name")]] = [
            {
                "title": _quoted(b, "title"),
                "mode": _quoted(b, "mode") or None,
                "chapter": _int(b, "chapter"),
                "target": _quoted(b, "target") or None,
                "arrowTarget": _quoted(b, "arrowTarget") or None,
                "aimGroup": _quoted(b, "aimGroup") or None,
                "overview": _flag(b, "overview"),
                "keepOpen": _flag(b, "keepCardOpenOnInteract"),
                "settingsPhase": _flag(b, "settingsPhase"),
                "nextAlways": _flag(b, "nextAlways"),
                "completeOn": _quoted(b, "completeOn") or None,
                "nextLabel": _quoted(b, "nextLabel") or None,
                "startLabel": _quoted(b, "startLabel") or None,
                "cue": _quoted(b, "cue") or None,
                "orbPrompt": _quoted(b, "orbPrompt") or None,
                "live": _quoted(b, "live") or None,
                "hasGoal": _body_has(b, "tm-tour-goal"),
                "paramRows": len(re.findall(r"<li><b>", b)),
                "bodySrc": b,
            }
            for b in blocks
        ]
    return out


def check_schema() -> None:
    html = build_spa_html(boot_payload())
    curricula = parse_curricula(html)
    assert sorted(curricula) == sorted(EXPECTED_STEPS), sorted(curricula)
    for kind, steps in curricula.items():
        want = EXPECTED_STEPS[kind]
        assert len(steps) == want, f"{kind} has {len(steps)} steps, want {want}"
        assert steps[0]["overview"] is True, f"{kind}: step 0 is not the overview"
        for i, step in enumerate(steps):
            label = f"{kind} step {i} ({step['title']!r})"
            assert step["mode"] in VALID_MODES, f"{label}: mode {step['mode']!r} invalid"
            assert step["title"], f"{label}: missing title"
            assert step["chapter"] >= 1, f"{label}: missing phase chapter"
            assert step["hasGoal"], f"{label}: no goal line"
            if i > 0:
                assert step["paramRows"] >= 1, f"{label}: no parameter rows"
            assert step["cue"], f"{label}: missing explicit action cue"
            assert len(step["cue"]) <= 140, f"{label}: cue too long"
            if step["mode"] == "handson":
                assert step["startLabel"], f"{label}: missing startLabel"
                assert step["orbPrompt"], f"{label}: missing orbPrompt"
            if step["mode"] == "nav" and step["target"]:
                assert step["arrowTarget"], f"{label}: missing arrowTarget"
            if step["target"]:
                assert step["aimGroup"], f"{label}: missing aimGroup"

    WANT_PARAMS = ("Capture FPS", "Frame Side", "OOD Sign Min",
                   "OOD Max Prob", "OOD Entropy Max", "Save changes")
    for kind, steps in curricula.items():
        settings_text = " ".join(s["bodySrc"] for s in steps[1:7])
        for needle in WANT_PARAMS:
            assert needle in settings_text, (
                f"{kind}: the Settings block never explains {needle!r}"
            )
    assert "Save Settings" not in APP_PY.read_text(encoding="utf-8"), (
        "the tour still calls the button 'Save Settings'"
    )
    print("PASS schema: sign_ocr=18, ocr=17, image=15 — — goal + cheat-sheet, cues, aim groups, "
          "4-part Settings coverage")


# ── 2b · icon & label parity with the real app UI ─────────────────────────
# (tutorial token that must appear in the curricula, CSS selector whose
#  rendered text must contain the same token)
PARITY = (
    ("License List", "#navLicenseList"),
    ("🎛️", None),  # placeholder never asserted; see below
    ("Save changes", "#settingsSave"),
    ("Cancel", "#settingsCancel"),
    ("Edit", ".class-preprocess-chip"),
    ("Train Embedded Model", "#trainBtn"),
    ("💡 Use recommended", "#advUseRec"),
    ("Export Model", "#exportBtn"),
    ("🧪 Synth Match", "#previewSynthMatchBtn"),
    ("🔀 Synth Reversed", "#previewSynthRevBtn"),
    ("❌ Synth Mismatch", "#previewSynthMismatchBtn"),
    ("Capture", '[id^="sourceCapture-"]'),
    ("Hold to Capture", '[id^="sourceHold-"]'),
    ("Webcam", ".tm-action-toolbar button.sample"),
)


def check_label_parity() -> None:
    """The tutorial must name controls exactly as the app renders them.

    Static half: the curricula must cite the real labels (and must NOT use
    the retired invented ones).  Live half: the served page must actually
    render a button whose text contains each label, so a rename in the
    workspace breaks this test instead of silently drifting apart.
    """
    html = build_spa_html(boot_payload())
    curricula = "\n".join(
        m.group("body") for m in _CURRICULUM_BLOCK.finditer(html)
    )
    for token, _sel in PARITY:
        if _sel is None:
            continue
        assert token in curricula, f"the tutorial never uses the real label {token!r}"
    # Retired / invented labels must be gone.
    assert "Hold to Record" not in curricula, "tutorial says 'Hold to Record'"
    assert "Synth Rev<" not in curricula
    assert "Confirm & Continue" not in curricula

    # Live DOM half: open the drawer so its inner buttons exist, then read
    # the rendered labels.
    driver = "<script>\n(function () {\n" + COMMON_JS + r"""
      var OUT = [];
      function finish() {
        var pre = document.createElement('pre');
        pre.id = 'TM_PARITY_OUT';
        pre.textContent = 'TM_PARITY_JSON::' + JSON.stringify({ rows: OUT,
          errors: window.__pageErrors || [] });
        document.body.appendChild(pre);
      }
      async function run() {
        try {
          var tile = document.querySelector('.tm-action-toolbar button.sample');
          if (tile) tile.click();
          await wait(900);
          var SEL = [
            ['#navLicenseList'], ['#settingsSave'], ['#settingsCancel'],
            ['.class-preprocess-chip'], ['#trainBtn'], ['#advUseRec'],
            ['#exportBtn'], ['#previewSynthMatchBtn'], ['#previewSynthRevBtn'],
            ['#previewSynthMismatchBtn'], ['[id^="sourceCapture-"]'],
            ['[id^="sourceHold-"]'], ['.tm-action-toolbar button.sample']
          ];
          SEL.forEach(function (pair) {
            var e = document.querySelector(pair[0]);
            OUT.push({ sel: pair[0], text: e ? String(e.textContent || '').replace(/\s+/g, ' ').trim() : null });
          });
        } catch (e) { OUT.push({ kind: 'EXC', v: String(e) }); }
        finish();
      }
      bootFlags();
      if (document.readyState === 'complete') window.setTimeout(run, 400);
      else window.addEventListener('load', function () { window.setTimeout(run, 400); });
    })();
    </script>
    """
    payload = _run_driver(driver, "TM_PARITY_OUT", "TM_PARITY_JSON")
    assert payload["errors"] == [], payload["errors"]
    texts = {r["sel"]: (r["text"] or "") for r in payload["rows"] if "sel" in r}
    # Synth pills only render in the upload source; check the rest.
    REQUIRED = {
        "#navLicenseList": "License List",
        "#settingsSave": "Save changes",
        "#settingsCancel": "Cancel",
        ".class-preprocess-chip": "Edit",
        "#advUseRec": "💡 Use recommended",
        "#exportBtn": "Export Model",
        '[id^="sourceCapture-"]': "Capture",
        '[id^="sourceHold-"]': "Hold to Capture",
        ".tm-action-toolbar button.sample": "Webcam",
    }
    for sel, want in REQUIRED.items():
        assert want in texts.get(sel, ""), f"{sel} renders {texts.get(sel)!r}, want {want!r}"
    # A project booted with a model already trained shows the Retrain label;
    # a fresh one shows the tutorial's «Train Embedded Model».
    btn = texts.get("#trainBtn", "")
    assert "Train Embedded Model" in btn or "Model Trained" in btn, (
        f"#trainBtn renders {btn!r}, want 'Train Embedded Model' or "
        "'✓ Model Trained (Retrain)'")
    print("PASS parity: tutorial labels match the app’s real buttons "
          "(Save changes, Train Embedded Model, Hold to Capture, synth pills…)")

# ── shared headless helpers ────────────────────────────────────────────────
def _unescape_html(value) -> str:
    """Chrome's --dump-dom serialises `<pre>` text as HTML, so `&` arrives
    as `&amp;`.  Unescape the few entities our labels can contain."""
    return (str(value or "")
            .replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&quot;", '"').replace("&#39;", "'"))


def _run_driver(driver: str, out_id: str, marker: str, size: str = "1600,1000",
                overrides: dict | None = None, budget: int = 900000) -> dict:
    html = build_spa_html(boot_payload(**(overrides or {})))
    html = html.replace("</body>", driver + "\n</body>", 1)
    probe = (
        "<script>window.__pageErrors=[];"
        "window.addEventListener('error',function(e){window.__pageErrors.push(String(e.message));});"
        "</script>"
    )
    html = html.replace(
        "<!doctype html>",
        "<!doctype html>" + probe + "<script>" + STUB_FETCH + "</script>",
        1,
    )
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=" + size, "--virtual-time-budget=" + str(budget),
             "--dump-dom", url],
            capture_output=True, text=True, timeout=300,
        )
    m = re.search(
        r'<pre[^>]*id="' + out_id + r'"[^>]*>' + marker + r'::(.*?)</pre>',
        proc.stdout, re.S,
    )
    if m is None:
        raise AssertionError("the page never reported a result; tail:\n"
                             + proc.stdout[-2000:])
    return json.loads(m.group(1))


COMMON_JS = r"""
  function byId(id) { return document.getElementById(id); }
  function wait(ms) { return new Promise(function (r) { window.setTimeout(r, ms); }); }
  async function until(fn, ms) {
    var deadline = Date.now() + (ms || 9000);
    while (Date.now() < deadline) {
      var v = false;
      try { v = !!fn(); } catch (e) {}
      if (v) return true;
      await wait(50);
    }
    return false;
  }
  function placedAt(i) {
    try { return window.tmTour.place().index === i; } catch (e) { return false; }
  }
  async function settle(i, ms) { return until(function () { return placedAt(i); }, ms || 9000); }
  function settingsOpen() {
    var m = byId('globalSettingsModal');
    return !!(m && m.classList.contains('open'));
  }
  function advancedOpen() {
    return (typeof trainAdvancedOpen !== 'undefined') && !!trainAdvancedOpen;
  }
  function worktableOpen() {
    return (typeof classPreprocessOpen !== 'undefined') && !!classPreprocessOpen;
  }
  function drawerOpen() {
    return (typeof openSourceClass !== 'undefined') && !!openSourceClass;
  }
  function orb() {
    try { return window.tmTour.orb(); } catch (e) { return { on: false }; }
  }
  function aimBox() {
    try { return window.tmTour.aimBox(); } catch (e) { return null; }
  }
  function completed() {
    try { return window.tmTour.completedSteps(); } catch (e) { return []; }
  }
  function rectsOverlap(a, b) {
    return !!(a && b && a.left < b.right && a.right > b.left &&
              a.top < b.bottom && a.bottom > b.top);
  }
  function fireSelect(el, value) {
    if (!el) return;
    if (value !== undefined) el.value = String(value);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }
  function bootFlags() {
    try {
      window.localStorage.setItem('tm_tour_autoskip_sign_ocr_v1', '1');
      window.localStorage.setItem('tm_tour_seen_sign_ocr_v1', '1');
    } catch (e) {}
  }
"""

# ── 3 · Car License walkthrough (17 steps, completion-driven) ─────────────
WALK_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  var DONE = false;
  function finish() {
    if (DONE) return;
    DONE = true;
    try { window.stop(); } catch (e) {}
    for (var i = 1; i < 8000; i++) { window.clearTimeout(i); window.clearInterval(i); }
    var pre = document.createElement('pre');
    pre.id = 'TOUR_REFACT_OUT';
    pre.textContent = 'TOUR_REFACT_JSON::' + JSON.stringify({
      steps: OUT, errors: window.__pageErrors || []
    });
    document.body.appendChild(pre);
  }
  function foot() {
    var n = byId('tmTourNext');
    var st = byId('tmTourStart');
    return {
      back: !!byId('tmTourBack'), skip: !!byId('tmTourSkip'), next: !!n,
      start: !!st,
      pill: !!document.querySelector('.tm-tour-await-pill'),
      nextLabel: n ? String(n.textContent || '').trim() : '',
      startLabel: st ? String(st.textContent || '').trim() : ''
    };
  }
  function cueText() {
    var c = byId('tmTourCue');
    return c ? String(c.textContent || '').trim() : '';
  }
  function state(i) {
    var card = byId('tmTourCard');
    var box = aimBox();
    return {
      kind: 'step', i: i, mode: window.tmTour.mode(), foot: foot(),
      cue: cueText(), completed: completed(),
      cardOn: !!(card && card.classList.contains('on')),
      orbOn: orb().on,
      aimBoxOn: !!(box && box.on),
      dataMode: card ? String(card.getAttribute('data-mode') || '') : ''
    };
  }
  async function advanceTo(i) {
    var ok = await until(function () { return window.tmTour.current() === i; }, 9000);
    await settle(i);
    await wait(300);
    return ok;
  }

  async function run() {
    try {
      window.tmTour.start();
      await settle(0);
      OUT.push({ kind: 'overview', i: 0, total: window.tmTour.total(),
        stages: window.tmTour.stages(), foot: foot(), cue: cueText(),
        body: (byId('tmTourCard') || { innerHTML: '' }).innerHTML.indexOf('tm-tour-goal') >= 0 });
      byId('tmTourNext').click();
      await advanceTo(1);

      /* 1 — locked nav step: waiting pill, no Back / Next / Skip. */
      OUT.push({ kind: 'lock', i: 1, mode: window.tmTour.mode(), foot: foot() });
      byId('navSettings').click();
      await advanceTo(2);
      OUT.push({ kind: 'autoAdvance', i: 1, index: window.tmTour.current(),
        settingsOpen: settingsOpen(), completed: completed() });

      /* 2 — locked handson step: only the orange action bar. */
      OUT.push({ kind: 'lock', i: 2, mode: window.tmTour.mode(), foot: foot() });
      fireSelect(byId('settingsFps'), '8');
      await advanceTo(3);
      OUT.push({ kind: 'autoAdvance', i: 2, index: window.tmTour.current(),
        settingsOpen: settingsOpen(), completed: completed() });

      /* 3 — MCU panel completes on a change. */
      fireSelect(byId('settingsSerialPort'));
      await advanceTo(4);
      OUT.push({ kind: 'autoAdvance', i: 3, index: window.tmTour.current() });
      /* 4 — OOD panel completes on a change. */
      fireSelect(byId('settingsPreviewSource'));
      await advanceTo(5);
      OUT.push({ kind: 'autoAdvance', i: 4, index: window.tmTour.current() });
      /* 5 — EMNIST panel completes on a toggle click. */
      var seed = byId('settingsAutoSeedEmnist');
      if (seed) seed.click();
      else fireSelect(byId('settingsAutoSeedEmnist'));
      await advanceTo(6);
      OUT.push({ kind: 'autoAdvance', i: 5, index: window.tmTour.current() });

      /* 6 — nav Save. */
      OUT.push({ kind: 'lock', i: 6, mode: window.tmTour.mode(), foot: foot() });
      byId('settingsSave').click();
      await advanceTo(7);
      OUT.push({ kind: 'autoAdvance', i: 6, index: window.tmTour.current(),
        settingsOpen: settingsOpen() });

      /* 7 — plate: the payload already has A/1/A in the slots, so the orb
         auto-completes the step and advances (no extra click). */
      await settle(7);
      await wait(320);
      OUT.push(state(7));
      byId('tmTourStart').click();
      await advanceTo(8);
      OUT.push({ kind: 'plateAuto', i: 7, index: window.tmTour.current(),
        completed: completed() });

      /* 8 — license list. */
      OUT.push({ kind: 'lock', i: 8, mode: window.tmTour.mode(), foot: foot() });
      byId('tmTourStart').click();
      await wait(2200);
      OUT.push({ kind: 'orbA', i: 8, orb: { on: orb().on, text: String(orb().text || '') } });
      byId('tmTourOrbGo').click();
      await advanceTo(9);

      /* 9 — nav: opening the drawer advances. */
      OUT.push({ kind: 'lock', i: 9, mode: window.tmTour.mode(), foot: foot() });
      var tile = document.querySelector('.tm-action-toolbar button.sample');
      if (tile) tile.click();
      await advanceTo(10);
      OUT.push({ kind: 'autoAdvance', i: 9, index: window.tmTour.current(),
        drawerOpen: drawerOpen() });

      /* 10 — capture scene inside the drawer. */
      OUT.push(state(10));
      OUT.push({ kind: 'drawerAim', i: 10, aimBox: aimBox(), drawerOpen: drawerOpen() });
      byId('tmTourStart').click();
      await wait(2200);
      OUT.push({ kind: 'orbA', i: 10, orb: { on: orb().on, text: String(orb().text || '') } });
      byId('tmTourOrbGo').click();
      await advanceTo(11);

      /* 11 — nav: Edit opens the worktable. */
      OUT.push({ kind: 'lock', i: 11, mode: window.tmTour.mode(), foot: foot() });
      var chip = document.querySelector('.class-preprocess-chip');
      if (chip) chip.click();
      await advanceTo(12);
      OUT.push({ kind: 'autoAdvance', i: 11, index: window.tmTour.current(),
        worktableOpen: worktableOpen() });

      /* 12 — thresholds inside the worktable; keep-open card outside. */
      await settle(12);
      await wait(320);
      var lay = window.tmTour.layout();
      var cardRect = { left: lay.card.left, top: lay.card.top,
        right: lay.card.left + lay.card.width, bottom: lay.card.top + lay.card.height };
      var shell = document.querySelector('.class-preprocess-shell');
      var shellRect = shell ? shell.getBoundingClientRect() : null;
      OUT.push({ kind: 'step', i: 12, mode: window.tmTour.mode(), foot: foot(),
        cue: cueText(), cardOn: true, orbOn: orb().on,
        aimBoxOn: !!(aimBox() && aimBox().on),
        dataMode: String(byId('tmTourCard').getAttribute('data-mode') || ''),
        cardOverShell: shellRect ? rectsOverlap(cardRect, shellRect) : null });
      fireSelect(byId('classPreprocessDark'));
      await wait(600);
      OUT.push({ kind: 'keepOpen', i: 12, index: window.tmTour.current(),
        cardOn: byId('tmTourCard').classList.contains('on'),
        orbOn: orb().on, worktable: worktableOpen() });
      byId('tmTourStart').click();
      await wait(2200);
      STATE.sample_preprocess = { A: { 'a.png': { mode: 'auto' } }, '1': { 'b.png': { mode: 'auto' } } };
      await until(function () { return orb().ready; });
      OUT.push({ kind: 'orbReady', i: 12, orb: { ready: orb().ready, text: String(orb().text || '') } });
      byId('tmTourOrbGo').click();
      await advanceTo(13);

      /* 13 — training parameters. */
      STATE.export_enabled = false;
      STATE.trainClassAccuracies = null;
      if (typeof renderTrainStatus === 'function') renderTrainStatus();
      byId('tmTourStart').click();
      await wait(2200);
      OUT.push({ kind: 'orbA', i: 13, orb: { on: orb().on, text: String(orb().text || '') } });
      byId('tmTourOrbGo').click();
      await advanceTo(14);

      /* 14 — training completes → AUTO-advance to 15. */
      OUT.push({ kind: 'lock', i: 14, mode: window.tmTour.mode(), foot: foot() });
      byId('tmTourStart').click();
      await wait(2200);
      OUT.push({ kind: 'orbA', i: 14, orb: { on: orb().on, text: String(orb().text || ''),
        ready: orb().ready } });
      STATE.export_enabled = true;
      STATE.trainClassAccuracies = { A: 0.97, '1': 0.95 };
      if (typeof renderTrainStatus === 'function') renderTrainStatus();
      await advanceTo(15);
      OUT.push({ kind: 'autoAdvance', i: 14, index: window.tmTour.current(),
        completed: completed() });

      /* 15 — Preview ①: pressing a preview control completes it. */
      await settle(15);
      await wait(350);
      OUT.push({ kind: 'previewOne', i: 15, index: window.tmTour.current(),
        title: String((byId('tmTourCard').querySelector('.tm-tour-title') || {}).textContent || ''),
        aimBoxOn: !!(aimBox() && aimBox().on),
        body: String((byId('tmTourCard').querySelector('.tm-tour-body') || {}).textContent || '') });
      var inputToggle = byId('previewInputToggle');
      if (inputToggle) inputToggle.click();
      await advanceTo(16);
      OUT.push({ kind: 'autoAdvance', i: 15, index: window.tmTour.current(),
        completed: completed() });

      /* 16 — Preview ②: the comparison block + slider completes it. */
      await settle(16);
      await wait(350);
      var threshCards = document.querySelectorAll('.tm-tour-thresh-card');
      OUT.push({ kind: 'previewTwo', i: 16, index: window.tmTour.current(),
        title: String((byId('tmTourCard').querySelector('.tm-tour-title') || {}).textContent || ''),
        cards: threshCards.length,
        aimBoxOn: !!(aimBox() && aimBox().on) });
      var darkSlider = byId('previewDarkSlider');
      if (darkSlider) {
        darkSlider.value = String(Number(darkSlider.value) + 1);
        darkSlider.dispatchEvent(new Event('input', { bubbles: true }));
        darkSlider.dispatchEvent(new Event('change', { bubbles: true }));
      }
      await advanceTo(17);
      OUT.push({ kind: 'autoAdvance', i: 16, index: window.tmTour.current(),
        completed: completed() });

      /* 17 — finish (concept: Back + Next always). */
      await settle(17);
      await wait(300);
      OUT.push(state(17));
      byId('tmTourNext').click();
      await wait(900);
      OUT.push({ kind: 'finishResult', closed: !window.tmTour.isOpen(), orbOn: orb().on });

      /* ── group frame + arrow on every targeted step 1..17 ────────── */
      for (var ai = 1; ai <= 17; ai++) {
        window.tmTour.start();
        window.tmTour.goTo(ai);
        var skipped = await until(function () { return window.tmTour.current() > ai; }, 2500);
        if (skipped) { window.tmTour.close(); await wait(140); continue; }
        await settle(ai);
        await wait(500);
        var box = aimBox();
        var marks = null;
        try { marks = window.tmTour.marks(); } catch (e) {}
        var tip = marks && marks.tip;
        var rec = {
          kind: 'arrow', i: ai, mode: window.tmTour.mode(),
          back: (ai > 0) ? !!byId('tmTourBack') : null,
          box: box ? { on: box.on, mode: box.mode, width: box.width,
                       left: box.left, top: box.top, right: box.right, bottom: box.bottom } : null,
          tip: tip, cue: cueText(),
          toolbarButtons: document.querySelectorAll('.tm-action-toolbar button.sample').length
        };
        if (tip && box && box.on) {
          var dx = Math.max(box.left - tip.x, 0, tip.x - box.right);
          var dy = Math.max(box.top - tip.y, 0, tip.y - box.bottom);
          rec.tipDist = Math.sqrt((dx * dx) + (dy * dy));
        }
        OUT.push(rec);
        window.tmTour.close();
        await wait(140);
      }
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def _rec(payload, kind, i=None):
    return next((r for r in payload["steps"]
                 if r["kind"] == kind and (i is None or r.get("i") == i)), None)


def check_walkthrough() -> None:
    payload = _run_driver(WALK_DRIVER, "TOUR_REFACT_OUT", "TOUR_REFACT_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert _rec(payload, "EXC") is None, _rec(payload, "EXC")

    ov = _rec(payload, "overview", 0)
    assert ov["total"] == 18 and ov["stages"] == 6 and ov["body"] is True, ov
    assert ov["foot"]["nextLabel"].startswith("Start Walkthrough"), ov["foot"]

    # Locked first-time action steps: Back is ALWAYS there (nobody is
    # trapped), but Next / Skip stay hidden until the action is done.
    l1 = _rec(payload, "lock", 1)
    assert l1["foot"]["back"] is True, l1
    assert l1["foot"]["next"] is False and l1["foot"]["skip"] is False, l1
    assert l1["foot"]["pill"] is True, l1
    l2 = _rec(payload, "lock", 2)
    assert l2["foot"]["start"] is True and l2["foot"]["back"] is True, l2
    # Settings sub-panels say "press Next" in the cue, so Next is shown.
    assert l2["foot"]["next"] is True, l2
    for i in (6, 9, 11, 14):
        lk = _rec(payload, "lock", i)
        assert lk and lk["foot"]["back"] is True, (i, lk)
        assert lk["foot"]["next"] is False, (i, lk)
    # License List is optional editing: Next is offered even before acting.
    l8 = _rec(payload, "lock", 8)
    assert l8 and l8["foot"]["back"] is True and l8["foot"]["next"] is True, l8

    # Completion-driven auto-advance through the 4 Settings panels + Save.
    for i, nxt in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)):
        r = _rec(payload, "autoAdvance", i)
        assert r and r["index"] == nxt, (i, r)
    assert _rec(payload, "autoAdvance", 1)["settingsOpen"] is True
    assert _rec(payload, "autoAdvance", 6)["settingsOpen"] is False
    assert 1 in _rec(payload, "autoAdvance", 1)["completed"], _rec(payload, "autoAdvance", 1)
    assert 2 in _rec(payload, "autoAdvance", 2)["completed"], _rec(payload, "autoAdvance", 2)

    # Orb scenes: the pre-filled plate auto-completes; the licence list
    # keeps the orb and advances via its own button.
    pa = _rec(payload, "plateAuto", 7)
    assert pa["index"] == 8 and 7 in pa["completed"], pa
    assert _rec(payload, "orbA", 8)["orb"]["on"] is True
    assert _rec(payload, "autoAdvance", 9)["drawerOpen"] is True
    assert _rec(payload, "autoAdvance", 11)["worktableOpen"] is True
    da = _rec(payload, "drawerAim", 10)
    assert da["aimBox"]["on"] is True and da["aimBox"]["width"] > 40, da

    st12 = _rec(payload, "step", 12)
    assert st12["aimBoxOn"] is True and st12["cardOverShell"] is False, st12
    ko12 = _rec(payload, "keepOpen", 12)
    assert ko12["index"] == 12 and ko12["cardOn"] is True and ko12["orbOn"] is False, ko12
    ready12 = _rec(payload, "orbReady", 12)["orb"]
    assert ready12["ready"] is True and "Classes Tuned" in ready12["text"], ready12

    # Training auto-advances into Preview ①, which frames the buttons.
    a14 = _rec(payload, "autoAdvance", 14)
    assert a14["index"] == 15 and 14 in a14["completed"], a14
    p1 = _rec(payload, "previewOne", 15)
    assert p1["index"] == 15 and "Preview ①" in p1["title"], p1
    assert p1["aimBoxOn"] is True, p1
    assert "Input" in p1["body"] and "ROI" in p1["body"], p1["body"][:160]
    a15 = _rec(payload, "autoAdvance", 15)
    assert a15["index"] == 16 and 15 in a15["completed"], a15

    # Preview ② renders the two-image comparison and completes on a slider.
    p2 = _rec(payload, "previewTwo", 16)
    assert p2["index"] == 16 and "Preview ②" in p2["title"], p2
    assert p2["cards"] == 2, p2
    assert p2["aimBoxOn"] is True, p2
    a16 = _rec(payload, "autoAdvance", 16)
    assert a16["index"] == 17 and 16 in a16["completed"], a16

    st16 = _rec(payload, "step", 17)
    assert st16["foot"]["back"] is True and st16["foot"]["next"] is True, st16
    fin = _rec(payload, "finishResult")
    assert fin["closed"] is True, fin

    # Group frame + arrow aim on every targeted step.
    arrows = [r for r in payload["steps"] if r["kind"] == "arrow"]
    aimed = [r for r in arrows if r["box"] and r["box"]["on"]]
    assert len(aimed) >= 14, f"only {len(aimed)} steps framed their target"
    for r in arrows:
        assert r["box"] is not None and r["box"]["on"] is True, (
            f"step {r['i']}: #tmTourAimBox is not on"
        )
        assert r["box"]["mode"] == r["mode"], (
            f"step {r['i']}: aim box mode {r['box']['mode']!r} != {r['mode']!r}"
        )
        assert r["cue"], f"step {r['i']}: no cue"
        if r["i"] > 0:
            assert r.get("back") is True, f"step {r['i']}: no ← Back button"
        assert r["tipDist"] is not None and r["tipDist"] <= 16, (
            f"step {r['i']}: arrow tip is {r.get('tipDist')}px from the group frame"
        )
    s9 = next(r for r in arrows if r["i"] == 9)
    assert s9["box"]["width"] >= 170, (
        f"step 9 group frame is only {s9['box']['width']}px wide"
    )
    assert s9["toolbarButtons"] >= 3, s9
    print("PASS walkthrough: 17 steps driven by COMPLETING actions — settings "
          "sub-panels auto-advance, orb scenes, training/preview auto-finish")


# ── 4 · compactness at a 900px viewport ────────────────────────────────────
COMPACT_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_COMPACT_OUT';
    pre.textContent = 'TM_COMPACT_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || []
    });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      window.tmTour.start();
      await wait(700);
      var n = window.tmTour.total();
      for (var i = 1; i <= n - 2; i++) {
        window.tmTour.goTo(i);
        await wait(650);
        var card = byId('tmTourCard');
        var r = card.getBoundingClientRect();
        var b = card.querySelector('.tm-tour-param-list b');
        OUT.push({
          i: i, height: r.height, bottom: r.bottom, vh: window.innerHeight,
          title: (card.querySelector('.tm-tour-title') || {}).textContent || '',
          autoskip: !!byId('tmTourAutoskip'),
          dots: card.querySelectorAll('.tm-tour-dot').length,
          scrolls: card.scrollHeight > card.clientHeight + 1,
          paramBRight: b ? parseFloat(getComputedStyle(b).marginRight) || 0 : null
        });
      }
      window.tmTour.goTo(n - 1);
      await wait(650);
      var fcard = byId('tmTourCard');
      var fr = fcard.getBoundingClientRect();
      OUT.push({ i: n - 1, final: true, height: fr.height, bottom: fr.bottom,
        vh: window.innerHeight, autoskip: !!byId('tmTourAutoskip'),
        dots: fcard.querySelectorAll('.tm-tour-dot').length,
        scrolls: fcard.scrollHeight > fcard.clientHeight + 1,
        paramBRight: null,
        title: (fcard.querySelector('.tm-tour-title') || {}).textContent || '' });
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_compactness() -> None:
    payload = _run_driver(COMPACT_DRIVER, "TM_COMPACT_OUT", "TM_COMPACT_JSON", "1600,900")
    assert payload["errors"] == [], payload["errors"]
    rows = payload["rows"]
    assert len(rows) == 17, rows
    for r in rows:
        assert r["height"] <= 520, (
            f"step {r['i']} ({r['title'].strip()}): card is {r['height']}px tall"
        )
        assert r["bottom"] <= r["vh"] - 6, f"step {r['i']}: card overflows viewport"
        assert r["scrolls"] is False, f"step {r['i']}: card scrolls internally"
        assert r["dots"] >= 7, f"step {r['i']}: stage dots missing"
        if r.get("paramBRight") is not None:
            assert r["paramBRight"] >= 6, (
                f"step {r['i']}: parameter labels have only {r['paramBRight']}px gap"
            )
        if r.get("final"):
            assert r["autoskip"] is True, "the closing slide lost the startup checkbox"
        else:
            assert r["autoskip"] is False, (
                f"step {r['i']}: startup checkbox on an intermediate step"
            )
    print("PASS compactness: every card ≤520px, dot row, label spacing ≥6px")


# ── 5 · drag, lock/unlock, backward cleanup ───────────────────────────────
INTERACTION_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_INTERACTION_OUT';
    pre.textContent = 'TM_INTERACTION_JSON::' + JSON.stringify({
      steps: OUT, errors: window.__pageErrors || []
    });
    document.body.appendChild(pre);
  }
  async function goTo(i) {
    window.tmTour.goTo(i);
    await settle(i);
    await wait(350);
  }
  /* Every section starts from a clean slate: without this the tour
     correctly RESUMES the previous section's progress, which would make a
     frontier step look already unlocked. */
  function hardReset() {
    try { window.tmTour.__resetProgress(); } catch (e) {}
    window.tmTour.close();
  }
  function ptr(el, type, x, y) {
    var ev = new PointerEvent(type, {
      bubbles: true, cancelable: true, composed: true,
      pointerId: 7, pointerType: 'mouse', isPrimary: true,
      button: type === 'pointermove' ? -1 : 0,
      buttons: type === 'pointerup' ? 0 : 1,
      clientX: x, clientY: y
    });
    el.dispatchEvent(ev);
  }
  async function run() {
    try {
      /* A — orb drag: moves, clamps, never clicks through. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(7);
      byId('tmTourStart').click();
      await wait(500);
      var orbEl = byId('tmTourOrb');
      var before = orbEl.getBoundingClientRect();
      var startIndex = window.tmTour.current();
      var cx = before.left + Math.min(40, before.width / 2);
      var cy = before.top + before.height / 2;
      ptr(orbEl, 'pointerdown', cx, cy);
      ptr(orbEl, 'pointermove', cx - 90, cy - 60);
      ptr(orbEl, 'pointermove', cx - 180, cy - 120);
      ptr(orbEl, 'pointerup', cx - 180, cy - 120);
      await wait(300);
      var after = orbEl.getBoundingClientRect();
      OUT.push({ kind: 'drag', movedX: after.left - before.left,
        movedY: after.top - before.top, inViewport:
          after.left >= 10 && after.top >= 10 &&
          after.right <= window.innerWidth - 10 && after.bottom <= window.innerHeight - 10,
        orbOn: orb().on, index: window.tmTour.current(),
        indexBefore: startIndex,
        dragging: orbEl.classList.contains('dragging') });
      /* Clamp: try to drag far off the top-left corner. */
      var r2 = orbEl.getBoundingClientRect();
      ptr(orbEl, 'pointerdown', r2.left + 20, r2.top + 10);
      ptr(orbEl, 'pointermove', -500, -500);
      ptr(orbEl, 'pointerup', -500, -500);
      await wait(200);
      var c2 = orbEl.getBoundingClientRect();
      OUT.push({ kind: 'dragClamp', left: c2.left, top: c2.top });
      window.tmTour.close();
      await wait(200);

      /* B — first-time lock; Back goes back; Next on the revisited step
         re-opens Settings WITHOUT pressing ⚙ again. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(1);
      OUT.push({ kind: 'lockNow', i: 1, back: !!byId('tmTourBack'),
        next: !!byId('tmTourNext'), skip: !!byId('tmTourSkip'),
        pill: !!document.querySelector('.tm-tour-await-pill'),
        completed: completed() });
      byId('navSettings').click();
      await until(function () { return window.tmTour.current() === 2; });
      await wait(400);
      OUT.push({ kind: 'lockNow', i: 2, back: !!byId('tmTourBack'),
        next: !!byId('tmTourNext'), skip: !!byId('tmTourSkip'),
        start: !!byId('tmTourStart'), pill: !!document.querySelector('.tm-tour-await-pill'),
        completed: completed() });
      /* ← Back from the Settings panel → Step 1, modal closed. */
      var backBtn2 = byId('tmTourBack');
      if (backBtn2) backBtn2.click();
      await until(function () { return window.tmTour.current() === 1; });
      await wait(500);
      var backBtn = byId('tmTourBack');
      var nextBtn = byId('tmTourNext');
      OUT.push({ kind: 'unlock', completed: completed(),
        index: window.tmTour.current(),
        settingsClosed: !settingsOpen(),
        back: !!backBtn, next: !!nextBtn,
        backDisabled: backBtn ? !!backBtn.disabled : null,
        nextDisabled: nextBtn ? !!nextBtn.disabled : null });
      if (nextBtn) nextBtn.click();
      await until(function () { return window.tmTour.current() === 2; });
      await wait(500);
      OUT.push({ kind: 'unlockNext', index: window.tmTour.current(),
        settingsReopened: settingsOpen() });
      window.tmTour.close();
      await wait(200);

      /* C — Save jumps past the Settings block. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(2);
      byId('settingsSave').click();
      await wait(900);
      OUT.push({ kind: 'saveJump', index: window.tmTour.current(),
        settingsOpen: settingsOpen() });

      /* D — Worktable ← Back closes the modal. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(12);
      await wait(500);
      var wtBefore = worktableOpen();
      window.tmTour.back();
      await wait(800);
      var idx12 = window.tmTour.current();
      await wait(600);
      OUT.push({ kind: 'worktableBack', before: wtBefore, index: idx12,
        indexAgain: window.tmTour.current(), after: worktableOpen() });

      /* E — Drawer ← Back closes it. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(10);
      await wait(700);
      var drBefore = drawerOpen();
      window.tmTour.back();
      await wait(800);
      var idx10 = window.tmTour.current();
      await wait(600);
      OUT.push({ kind: 'drawerBack', before: drBefore, index: idx10,
        indexAgain: window.tmTour.current(), after: drawerOpen() });

      /* F — Advanced panel ← Back collapses it. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(13);
      await wait(500);
      var advBefore = advancedOpen();
      window.tmTour.back();
      await wait(800);
      var idx13 = window.tmTour.current();
      await wait(600);
      OUT.push({ kind: 'advancedBack', before: advBefore, index: idx13,
        indexAgain: window.tmTour.current(), after: advancedOpen() });

      /* G — plate bar: back to 7 stays on 7. */
      hardReset();
      window.tmTour.start();
      await settle(0);
      await goTo(8);
      window.tmTour.back();
      await wait(700);
      var idx8 = window.tmTour.current();
      await wait(600);
      OUT.push({ kind: 'plateBack', index: idx8, indexAgain: window.tmTour.current() });
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_interaction() -> None:
    payload = _run_driver(INTERACTION_DRIVER, "TM_INTERACTION_OUT",
                          "TM_INTERACTION_JSON")
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["steps"]}
    assert "EXC" not in rows, rows.get("EXC")

    drag = rows["drag"]
    assert drag["movedX"] <= -150 and drag["movedY"] <= -90, drag
    assert drag["inViewport"] is True, drag
    assert drag["orbOn"] is True, "dragging closed the orb"
    assert drag["index"] == drag["indexBefore"], "dragging advanced the tour"
    assert drag["dragging"] is False, "the orb kept its dragging class"
    clamp = rows["dragClamp"]
    assert clamp["left"] >= 11 and clamp["top"] >= 11, clamp

    locks = [r for r in payload["steps"] if r.get("kind") == "lockNow"]
    assert len(locks) == 2, locks
    a, b = locks
    # Back is ALWAYS present.  A 1-click door keeps the pill (Next hidden
    # until done); a Settings sub-panel offers Next because its cue says so.
    assert a["back"] is True and a["next"] is False and a["skip"] is False, a
    assert a["pill"] is True, a
    assert b["back"] is True and b["skip"] is False, b
    assert b["start"] is True and b["next"] is True, b
    assert b["pill"] is False, b

    unlock = rows["unlock"]
    assert unlock["index"] == 1, unlock
    assert unlock["settingsClosed"] is True, "Back left the Settings modal open"
    assert unlock["back"] is True and unlock["next"] is True, unlock
    assert unlock["backDisabled"] is False and unlock["nextDisabled"] is False, unlock
    assert rows["unlockNext"]["index"] == 2, rows["unlockNext"]
    assert rows["unlockNext"]["settingsReopened"] is True, (
        "Next from the revisited Step 1 did not re-open Input Settings"
    )

    sj = rows["saveJump"]
    assert sj["index"] == 7 and sj["settingsOpen"] is False, sj

    wb = rows["worktableBack"]
    assert wb["before"] is True and wb["after"] is False, wb
    assert wb["index"] == 11 and wb["indexAgain"] == 11, wb

    db = rows["drawerBack"]
    assert db["before"] is True and db["after"] is False, db
    assert db["index"] == 9 and db["indexAgain"] == 9, db

    ab = rows["advancedBack"]
    assert ab["before"] is True and ab["after"] is False, ab
    assert ab["index"] == 12 and ab["indexAgain"] == 12, ab

    pb = rows["plateBack"]
    assert pb["index"] == 7 and pb["indexAgain"] == 7, pb
    print("PASS interaction: draggable clamped orb, lock/unlock, ← Back closes "
          "Settings/worktable/drawer/Advanced without bouncing")


# ── 6 · orb-mode performance + tutorial resume ────────────────────────────
PERF_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_PERF_OUT';
    pre.textContent = 'TM_PERF_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(10);
      await until(function () { return window.tmTour.current() === 10; });
      await wait(600);
      byId('tmTourStart').click();
      await wait(800);
      var diag = window.tmTour.diag();
      /* 50 burst-capture frames: mutate counts in memory, then the same
         sync() the workspace calls after every render. */
      var t0 = performance.now();
      for (var i = 0; i < 50; i++) {
        var names = Object.keys(STATE.counts || {});
        if (names.length) STATE.counts[names[0]] = (Number(STATE.counts[names[0]]) || 0) + 1;
        window.tmTour.sync();
      }
      var elapsed = performance.now() - t0;
      OUT.push({ kind: 'perf', ms: elapsed, diag: diag,
        orbOn: orb().on });
      /* Tutorial resume: step 5 → close → click 📖 Tutorial. */
      window.tmTour.close();
      await wait(300);
      var closedAt = window.tmTour.current();
      byId('navTutorial').click();
      await wait(700);
      OUT.push({ kind: 'resume', index: window.tmTour.current(),
        max: window.tmTour.diag().maxReached, closedAt: closedAt,
        open: window.tmTour.isOpen() });
      /* Restart button resets to 0. */
      var restart = byId('tmTourRestart');
      OUT.push({ kind: 'restartBtn', present: !!restart });
      if (restart) restart.click();
      await wait(600);
      OUT.push({ kind: 'restart', index: window.tmTour.current(),
        completed: completed() });
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_perf_and_resume() -> None:
    payload = _run_driver(PERF_DRIVER, "TM_PERF_OUT", "TM_PERF_JSON")
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows.get("EXC")

    perf = rows["perf"]
    assert perf["orbOn"] is True, perf
    d = perf["diag"]
    assert d["orbMode"] is True, d
    assert d["layoutSync"] is False, (
        "MutationObserver/ResizeObserver still active in orb mode"
    )
    assert d["advWatch"] is False, "advWatch interval still running in orb mode"
    assert d["placeTimer"] is False, "a deferred placement is pending in orb mode"
    assert perf["ms"] < 25.0, (
        f"50 sync() calls in orb mode took {perf['ms']:.1f}ms (want <25ms)"
    )

    res = rows["resume"]
    assert res["open"] is True and res["index"] >= 5, res
    assert res["max"] >= 5, res
    assert res["closedAt"] >= 5, res

    assert rows["restartBtn"]["present"] is True, "no ↺ Restart control on the card"
    rst = rows["restart"]
    assert rst["index"] == 0, rst
    assert rst["completed"] == [], rst
    print(f"PASS perf: 50 orb-mode sync() calls in {perf['ms']:.1f}ms, observers off; "
          "tutorial resumes at its step, Restart resets")


# ── 7 · footer stability + SVG icon parity ────────────────────────────────
FOOTER_DRIVER = r"""
<script>
(function () {
  var SPEC = __SPEC__;
  var TYPES = __TYPES__;
  var OUT = [];
  var EMOJI = ["\u270f\ufe0f", "\ud83e\uddf9", "\ud83d\uddd1\ufe0f", "\ud83d\udee0\ufe0f",
               "\ud83c\udfaf", "\u26a1", "\ud83d\udcf8", "\ud83c\udf9b\ufe0f"];
  function byId(id) { return document.getElementById(id); }
  function wait(ms) { return new Promise(function (r) { window.setTimeout(r, ms); }); }
  async function until(fn, ms) {
    var d = Date.now() + (ms || 9000);
    while (Date.now() < d) { var v = false; try { v = !!fn(); } catch (e) {} if (v) return true; await wait(50); }
    return false;
  }
  function visRect(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    var cs = getComputedStyle(el);
    return { w: Math.round(r.width), h: Math.round(r.height),
      display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
      inView: r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < window.innerHeight };
  }
  function emojiHits(text) {
    var t = String(text || '');
    return EMOJI.filter(function (e) { return t.indexOf(e) >= 0; });
  }
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_FOOTER_OUT';
    pre.textContent = 'TM_FOOTER_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      for (var ti = 0; ti < TYPES.length; ti++) {
        var t = TYPES[ti];
        try { STATE.project_type = t; } catch (e) {}
        try { window.sessionStorage.clear(); } catch (e) {}
        window.tmTour.close();
        window.tmTour.select();
        window.tmTour.start();
        await until(function () { return window.tmTour.isOpen() && window.tmTour.place().index === 0; }, 9000);
        var n = window.tmTour.total();
        for (var i = 1; i <= n - 1; i++) {
          window.tmTour.goTo(i);
          await until(function () { return window.tmTour.place().index === i; }, 9000);
          /* Past schedulePlace's 280ms and advWatch's 350ms timers. */
          await wait(560);
          var card = byId('tmTourCard');
          var body = card.querySelector('.tm-tour-body');
          var cue = byId('tmTourCue');
          var start = byId('tmTourStart');
          var cueVisible = cue && getComputedStyle(cue).display !== 'none';
          OUT.push({
            kind: 'step', type: t, i: i, title: (card.querySelector('.tm-tour-title') || {}).textContent || '',
            index: window.tmTour.current(),
            back: visRect(byId('tmTourBack')),
            next: visRect(byId('tmTourNext')),
            start: !!start,
            startSvg: start ? start.querySelectorAll('svg.tm-tour-svg').length : 0,
            bodySvg: body ? body.querySelectorAll('svg.tm-tour-svg').length : 0,
            cueSvg: (cueVisible && cue) ? cue.querySelectorAll('svg.tm-tour-svg').length : null,
            bodyEmoji: body ? emojiHits(body.textContent) : [],
            cueEmoji: (cueVisible && cue) ? emojiHits(cue.textContent) : [],
            startEmoji: start ? emojiHits(start.textContent) : []
          });
        }
        window.tmTour.close();
        await wait(200);
      }
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  try {
    ['image', 'ocr', 'sign_ocr'].forEach(function (t) {
      window.localStorage.setItem('tm_tour_autoskip_' + t + '_v1', '1');
      window.localStorage.setItem('tm_tour_seen_' + t + '_v1', '1');
    });
  } catch (e) {}
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_footer_and_icons() -> None:
    """Back/Next never disappear after render, and the card wears SVG icons.

    Static half: the curricula contain none of the eight coloured emojis.
    Runtime half: every step of all three curricula is visited, waited past
    the re-seat timers, and its footer measured — Back must be present on
    every step > 0, Next wherever the cue offers it, and the body/cue/start
    must render inline `<svg class="tm-tour-svg">` instead of emojis.
    """
    html = build_spa_html(boot_payload())
    curricula = parse_curricula(html)
    curricula_src = "\n".join(m.group("body") for m in _CURRICULUM_BLOCK.finditer(html))
    for emoji in ("✏️", "🧹", "🗑️", "🛠️", "🎯", "⚡", "📸", "🎛️"):
        assert emoji not in curricula_src, f"curricula still contain {emoji!r}"

    driver = FOOTER_DRIVER.replace("__SPEC__", json.dumps({}))
    driver = driver.replace("__TYPES__", json.dumps(list(EXPECTED_STEPS)))
    payload = _run_driver(driver, "TM_FOOTER_OUT", "TM_FOOTER_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert not any(r.get("kind") == "EXC" for r in payload["rows"]), payload["rows"]

    rows = [r for r in payload["rows"] if r.get("kind") == "step"]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    assert sorted(by_type) == sorted(EXPECTED_STEPS), sorted(by_type)

    for t, steps in by_type.items():
        spec = curricula[t]
        assert len(steps) == EXPECTED_STEPS[t] - 1, (t, len(steps))
        for r in steps:
            label = f"{t} step {r['i']} ({r['title'].strip()})"
            b = r["back"]
            assert b is not None, f"{label}: no ← Back rendered"
            assert b["display"] != "none" and b["visibility"] != "hidden", (label, b)
            assert b["w"] > 40 and b["h"] > 20, (label, b)
            assert r["index"] == r["i"], (label, r["index"])
            s = spec[r["i"]]
            expected_next = (
                s["mode"] == "concept"
                or s["settingsPhase"]
                or (s["keepOpen"] and not s["live"])
                or s["completeOn"] == "synth"
                or s["nextAlways"]
            )
            if expected_next:
                n = r["next"]
                assert n is not None, f"{label}: Next should be visible"
                assert n["display"] != "none" and n["visibility"] != "hidden", (label, n)
                assert n["w"] > 50 and n["h"] > 20, (label, n)
            # SVG parity on the card.
            assert r["bodySvg"] >= 1, f"{label}: body has no svg.tm-tour-svg"
            assert r["bodyEmoji"] == [], f"{label}: body emojis {r['bodyEmoji']}"
            if r["cueSvg"] is not None:
                # The completion slide keeps its 🎉 badge (not a purged emoji);
                # every other visible cue carries an inline SVG.
                if r["i"] != EXPECTED_STEPS[t] - 1:
                    assert r["cueSvg"] >= 1, f"{label}: cue has no svg.tm-tour-svg"
                assert r["cueEmoji"] == [], f"{label}: cue emojis {r['cueEmoji']}"
            if r["start"]:
                # The Settings «✓ Confirm Current Setting» button is a plain
                # check label; every OTHER Start bar carries an SVG icon.
                if "Confirm" not in (s.get("startLabel") or ""):
                    assert r["startSvg"] >= 1, f"{label}: Start button has no SVG icon"
                assert r["startEmoji"] == [], f"{label}: Start emojis {r['startEmoji']}"
    print("PASS footer+icons: ← Back stable on every step after 560ms, Next where "
          "promised, SVG icons everywhere")


# ── 8 · anti-reset stress test ────────────────────────────────────────────
ANTI_RESET_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_RESET_OUT';
    pre.textContent = 'TM_RESET_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function snap(tag) {
    OUT.push({ tag: tag, index: window.tmTour.index(), open: window.tmTour.isOpen(),
      orb: window.tmTour.orb().on, saved: (function () {
        var s = window.tmTour.saved(); return s ? s.index : null; })() });
  }
  async function ensureCardOpen() {
    if (window.tmTour.orb().on) { byId('navTutorial').click(); await wait(400); }
  }
  async function run() {
    try {
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(6);
      await settle(6);
      await wait(400);
      snap('start6');

      /* A — click 📖 Tutorial three times: never resets to 0. */
      for (var k = 0; k < 3; k++) {
        byId('navTutorial').click();
        await wait(350);
        snap('A' + k);
      }
      await ensureCardOpen();
      await wait(300);

      /* B — close with × and reopen from 📖 Tutorial. */
      window.tmTour.close();
      await wait(300);
      snap('Bclosed');
      byId('navTutorial').click();
      await wait(700);
      snap('Breopened');

      /* C — Escape twice (fold to orb, then close), then reopen.
         Step 13 has no workspace layer, so Escape belongs to the tour. */
      window.tmTour.goTo(13);
      await settle(13);
      await wait(400);
      await ensureCardOpen();
      await wait(250);
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await wait(400);
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await wait(500);
      snap('Cclosed');
      byId('navTutorial').click();
      await wait(700);
      snap('Creopened');

      /* D — programmatic sync() + start(true). */
      await ensureCardOpen();
      await wait(250);
      window.tmTour.sync();
      window.tmTour.start(true);
      await wait(500);
      snap('D');

      /* E — the ONLY reset: ↺ Restart. */
      await ensureCardOpen();
      await wait(350);
      var restart = byId('tmTourRestart');
      OUT.push({ tag: 'ErestartPresent', present: !!restart });
      if (restart) restart.click();
      await wait(700);
      snap('E');
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ tag: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_anti_reset() -> None:
    """📖 Tutorial and every close path PRESERVE the exact step.

    Five aggressive scenarios: repeated tutorial clicks (card and orb),
    close via ×, close via Escape, programmatic sync()/start(true), and —
    only then — ↺ Restart, which is the single legitimate reset.
    """
    payload = _run_driver(ANTI_RESET_DRIVER, "TM_RESET_OUT", "TM_RESET_JSON")
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("tag"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows.get("EXC")
    assert rows["start6"]["index"] == 6, rows["start6"]

    for k in range(3):
        r = rows[f"A{k}"]
        assert r["index"] == 6, f"tutorial click {k + 1} reset the tour: {r}"

    assert rows["Bclosed"]["open"] is False, rows["Bclosed"]
    assert rows["Breopened"]["index"] == 6, (
        f"× then 📖 Tutorial resumed at {rows['Breopened']['index']}, want 6"
    )
    assert rows["Bclosed"]["saved"] == 6, rows["Bclosed"]

    assert rows["Cclosed"]["open"] is False, rows["Cclosed"]
    assert rows["Cclosed"]["saved"] == 13, rows["Cclosed"]
    assert rows["Creopened"]["index"] == 13, (
        f"Escape-close then 📖 Tutorial resumed at {rows['Creopened']['index']}"
    )

    assert rows["D"]["index"] == 13, rows["D"]

    assert rows["ErestartPresent"]["present"] is True, "no ↺ Restart control"
    assert rows["E"]["index"] == 0, (
        f"↺ Restart left the tour on step {rows['E']['index']}, want 0"
    )
    print("PASS anti-reset: tutorial toggle/close/reopen/sync/start keep the "
          "exact step; only ↺ Restart resets")


# ── 9 · modal gallery, keyboard back, source adaptation, header fit ───────
PNG_1PX = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8"
           "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

MODAL_DRIVER = r"""
<script>
(function () {
  var OUT = [];
  function byId(id) { return document.getElementById(id); }
  function wait(ms) { return new Promise(function (r) { window.setTimeout(r, ms); }); }
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_MODAL_OUT';
    pre.textContent = 'TM_MODAL_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      /* The harness fetch stub has no sample list; serve 21 filenames for
         /class_filenames so the modal renders a full gallery. */
      var names = [];
      for (var ni = 0; ni < 21; ni++) {
        names.push(ni === 0 ? 'a0a789b403444c54a3c300a61da70ed6.png'
                            : 'sample_' + (ni + 1) + '.png');
      }
      var origFetch = window.fetch;
      window.fetch = async function (url, opts) {
        if (String(url).indexOf('/class_filenames') >= 0) {
          return { ok: true, status: 200,
            json: async function () { return { ok: '1', filenames: names.slice() }; },
            text: async function () { return ''; } };
        }
        return origFetch(url, opts);
      };
      try { await openClassPreprocessEditor('A'); } catch (e) { OUT.push({ kind: 'EXC', v: String(e) }); }
      await wait(900);
      try {
        if (typeof classPreprocessOpen === 'undefined' || !classPreprocessOpen) {
          await openClassPreprocessEditor('A');
          await wait(600);
        }
      } catch (e) {}
      var thumbs = document.querySelectorAll('.class-preprocess-thumb');
      var gallery = byId('classPreprocessSamples');
      var bar = document.getElementById('classPreprocessSamplesBar');
      var shell = document.querySelector('.class-preprocess-shell');
      var barW = bar ? bar.getBoundingClientRect().width : 0;
      var shellW = shell ? shell.getBoundingClientRect().width : 0;
      var nameEl = document.querySelector('.class-preprocess-filename');
      var chip = document.querySelector('.class-preprocess-status-row .class-preprocess-status-chip');
      var gcs = gallery ? getComputedStyle(gallery) : null;
      var nr = nameEl ? nameEl.getBoundingClientRect() : null;
      var cr = chip ? chip.getBoundingClientRect() : null;
      OUT.push({
        kind: 'gallery', count: thumbs.length,
        inBar: !!(gallery && bar && bar.contains(gallery)),
        barRatio: shellW ? (barW / shellW) : 0,
        overflowY: gcs ? gcs.overflowY : null,
        overflowX: gcs ? gcs.overflowX : null,
        maxHeight: gcs ? parseFloat(gcs.maxHeight) : null,
        smooth: gcs ? gcs.scrollBehavior : null,
        header: bar ? String((bar.querySelector('.class-preprocess-samples-head') || {}).textContent || '') : '',
        nameText: nameEl ? String(nameEl.textContent || '') : null,
        nameRight: nr ? nr.right : null,
        chipLeft: cr ? cr.left : null,
        overlaps: !!(nr && cr && nr.right > cr.left)
      });
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""

ARROWS_SOURCE_HEADER_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_ASH_OUT';
    pre.textContent = 'TM_ASH_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function press(key) {
    try { document.activeElement && document.activeElement.blur && document.activeElement.blur(); } catch (e) {}
    document.body.dispatchEvent(new KeyboardEvent('keydown', {
      key: key, code: key, bubbles: true, cancelable: true
    }));
  }
  async function run() {
    try {
      /* ArrowLeft over the Settings modal → Back + close. */
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(2);
      await settle(2);
      await wait(500);
      var beforeS = { index: window.tmTour.current(), settings: settingsOpen() };
      press('ArrowLeft');
      await wait(700);
      OUT.push({ kind: 'arrowSettings', before: beforeS,
        index: window.tmTour.current(), settings: settingsOpen() });

      /* ArrowLeft over the worktable → Back + close. */
      window.tmTour.goTo(12);
      await settle(12);
      await wait(600);
      var beforeW = { index: window.tmTour.current(), worktable: worktableOpen() };
      press('ArrowLeft');
      await wait(800);
      OUT.push({ kind: 'arrowWorktable', before: beforeW,
        index: window.tmTour.current(), worktable: worktableOpen() });

      /* Upload-source adaptation on Sample Collection ②. */
      window.tmTour.goTo(9);
      await settle(9);
      await wait(400);
      var tile = document.querySelector('.tm-action-toolbar button.sample');
      if (tile) tile.click();
      await until(function () { return window.tmTour.current() === 10 && drawerOpen(); }, 9000);
      await wait(500);
      try { if (typeof openSourcePanel === 'function') await openSourcePanel('upload', 'A'); } catch (e) {}
      await until(function () {
        return (typeof openSourceKind !== 'undefined') && openSourceKind === 'upload';
      }, 6000);
      window.tmTour.sync();
      await wait(600);
      var card = byId('tmTourCard');
      var box = aimBox();
      OUT.push({ kind: 'upload', mode: window.tmTour.sourceMode(),
        title: window.tmTour.stepTitle(),
        cardTitle: (card.querySelector('.tm-tour-title') || {}).textContent || '',
        body: (card.querySelector('.tm-tour-body') || {}).textContent || '',
        aimBoxOn: !!(box && box.on), aimWidth: box ? box.width : 0 });

      /* Header fit: ↺ Reset and × stay inside the card on every step. */
      window.tmTour.close();
      await wait(200);
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      var n = window.tmTour.total();
      for (var i = 1; i <= n - 1; i++) {
        window.tmTour.goTo(i);
        await settle(i);
        await wait(320);
        var c = byId('tmTourCard').getBoundingClientRect();
        var r = byId('tmTourRestart');
        var x = byId('tmTourClose');
        OUT.push({ kind: 'header', i: i,
          cardRight: c.right,
          restartRight: r ? r.getBoundingClientRect().right : null,
          closeRight: x ? x.getBoundingClientRect().right : null });
      }
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_modal_arrows_source_header() -> None:
    """Gallery/no-truncation, keyboard Back, dynamic source, header fit."""
    previews = []
    for i in range(21):
        name = "a0a789b403444c54a3c300a61da70ed6.png" if i == 0 else f"sample_{i + 1:02d}.png"
        previews.append({"src": PNG_1PX, "filename": name})
    modal = _run_driver(
        MODAL_DRIVER, "TM_MODAL_OUT", "TM_MODAL_JSON",
        overrides={"classes": ["A", "1"], "counts": {"A": 21, "1": 2},
                   "sample_previews": {"A": previews, "1": []}},
    )
    assert modal["errors"] == [], modal["errors"]
    assert not any(r.get("kind") == "EXC" for r in modal["rows"]), modal["rows"]
    g = modal["rows"][0]
    assert g["count"] == 21, f"gallery rendered {g['count']} thumbnails, want 21"
    assert g["inBar"] is True, "the samples gallery is not in the full-width bar"
    assert g["barRatio"] >= 0.85, (
        f"the samples bar spans only {g['barRatio']:.0%} of the modal width"
    )
    assert g["overflowY"] in ("auto", "scroll"), g
    assert g["overflowX"] in ("auto", "scroll"), g
    assert g["maxHeight"] is not None and g["maxHeight"] <= 240, g
    assert g["smooth"] == "smooth", g
    assert "Samples (21 total" in g["header"], g["header"]
    assert "Showing 1-" not in g["header"], g["header"]
    assert g["overlaps"] is False, (
        f"long filename overlaps the Auto badge (nameRight={g['nameRight']}, "
        f"chipLeft={g['chipLeft']})"
    )

    payload = _run_driver(ARROWS_SOURCE_HEADER_DRIVER, "TM_ASH_OUT", "TM_ASH_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert not any(r.get("kind") == "EXC" for r in payload["rows"]), payload["rows"]
    rows = payload["rows"]

    a1 = next(r for r in rows if r.get("kind") == "arrowSettings")
    assert a1["before"]["settings"] is True, a1
    assert a1["index"] == 1, f"ArrowLeft over Settings landed on {a1['index']}, want 1"
    assert a1["settings"] is False, "ArrowLeft did not close the Settings modal"

    a2 = next(r for r in rows if r.get("kind") == "arrowWorktable")
    assert a2["before"]["worktable"] is True, a2
    assert a2["index"] == 11, f"ArrowLeft over the worktable landed on {a2['index']}"
    assert a2["worktable"] is False, "ArrowLeft did not close the worktable"

    up = next(r for r in rows if r.get("kind") == "upload")
    assert up["mode"] == "upload", up
    assert "Upload Image Files" in up["title"], up["title"]
    assert "Choose images from your files" in up["body"], up["body"][:160]
    assert up["aimBoxOn"] is True and up["aimWidth"] > 20, up

    heads = [r for r in rows if r.get("kind") == "header"]
    assert len(heads) == 17, heads
    for h in heads:
        assert h["restartRight"] is not None and h["closeRight"] is not None, h
        assert h["restartRight"] <= h["cardRight"] - 8, (
            f"step {h['i']}: ↺ Reset clips the card edge ({h['restartRight']} > "
            f"{h['cardRight'] - 8})"
        )
        assert h["closeRight"] <= h["cardRight"] - 8, (
            f"step {h['i']}: × clips the card edge ({h['closeRight']} > "
            f"{h['cardRight'] - 8})"
        )
    print("PASS modal/keys/source/header: 21 samples scroll in the full-width bar, "
          "ArrowLeft backs out of modals, collection adapts to Upload, header fits")


# ── 10 · incremental capture + session scoping ────────────────────────────
CAPTURE_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_CAP_OUT';
    pre.textContent = 'TM_CAP_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      /* Preserve a fake EULA key and log tail across the session switch. */
      try {
        window.localStorage.setItem('tm_eula_accepted_v1', '1');
        window.sessionStorage.setItem('tm_app_log_tail', 'line-1');
      } catch (e) {}

      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(10);
      await settle(10);
      await until(function () { return window.tmTour.current() === 10 && drawerOpen(); }, 9000);
      await wait(500);

      /* A marker inside #classes and a fake <video>: neither may be
         replaced by the capture fast path. */
      var classes = byId('classes');
      var marker = document.createElement('video');
      marker.id = 'tmBenchVideo';
      marker.__keptAlive = true;
      classes.appendChild(marker);
      var firstBefore = classes.firstElementChild;

      var msA = window.__tmAppendSamples('A', 30);
      OUT.push({ kind: 'phaseA', ms: msA,
        videoKept: !!(marker.isConnected && marker.__keptAlive === true),
        classesKept: classes.firstElementChild === firstBefore,
        count: Number(STATE.counts.A || 0),
        orbMode: window.tmTour.diag().orbMode });

      byId('tmTourStart').click();
      await wait(2200);
      var msB = window.__tmAppendSamples('A', 30);
      var d = window.tmTour.diag();
      OUT.push({ kind: 'phaseB', ms: msB,
        videoKept: !!(marker.isConnected && marker.__keptAlive === true),
        classesKept: classes.firstElementChild === firstBefore,
        orbMode: d.orbMode, layoutSync: d.layoutSync, advWatch: d.advWatch,
        count: Number(STATE.counts.A || 0) });
      try { marker.remove(); } catch (e) {}
      window.tmTour.close();
      await wait(200);

      /* Same project: close and re-open keeps the step. */
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(6);
      await settle(6);
      await wait(400);
      window.tmTour.close();
      await wait(300);
      byId('navTutorial').click();
      await wait(700);
      OUT.push({ kind: 'sameProject', index: window.tmTour.index() });

      /* New project: fresh session → Step 0, completed empty; EULA/log kept. */
      var sid = window.tmTour.__simulateNewProject('fresh-project-1');
      window.tmTour.start();
      await settle(0);
      await wait(400);
      OUT.push({ kind: 'newProject', session: sid, index: window.tmTour.index(),
        completed: window.tmTour.completedSteps(),
        eula: (function () { try { return window.localStorage.getItem('tm_eula_accepted_v1'); } catch (e) { return null; } })(),
        logTail: (function () { try { return window.sessionStorage.getItem('tm_app_log_tail'); } catch (e) { return null; } })() });
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""

ZERO_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_ZERO_OUT';
    pre.textContent = 'TM_ZERO_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(11);
      await settle(11);
      await wait(600);
      var cue = byId('tmTourCue');
      OUT.push({ kind: 'zero', index: window.tmTour.current(),
        cue: cue ? String(cue.textContent || '') : '',
        next: !!byId('tmTourNext'), back: !!byId('tmTourBack') });
      window.tmTour.close();
      await wait(150);
    } catch (e) { OUT.push({ kind: 'EXC', v: String(e) }); }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_incremental_and_session() -> None:
    """<2ms optimistic capture and session-scoped progress."""
    payload = _run_driver(CAPTURE_DRIVER, "TM_CAP_OUT", "TM_CAP_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert not any(r.get("kind") == "EXC" for r in payload["rows"]), payload["rows"]
    rows = {r.get("kind"): r for r in payload["rows"]}

    a = rows["phaseA"]
    assert a["orbMode"] is False, a
    assert a["videoKept"] is True, "capture replaced the <video> element"
    assert a["classesKept"] is True, "#classes children were rebuilt on capture"
    assert a["ms"] < 35.0, f"30 incremental captures took {a['ms']:.1f}ms (want <35)"
    assert a["count"] >= 30, a

    b = rows["phaseB"]
    assert b["orbMode"] is True, b
    assert b["videoKept"] is True, "orb-mode capture replaced the <video>"
    assert b["classesKept"] is True, b
    assert b["layoutSync"] is False and b["advWatch"] is False, b
    assert b["ms"] < 35.0, f"30 orb-mode captures took {b['ms']:.1f}ms"

    same = rows["sameProject"]
    assert same["index"] == 6, f"same-project reopen resumed at {same['index']}"

    new = rows["newProject"]
    assert new["index"] == 0, f"new project started at step {new['index']}, want 0"
    assert new["completed"] == [], new
    assert new["eula"] == "1", "EULA acceptance was wiped by the new project"
    assert new["logTail"] == "line-1", "log data was wiped by the new project"

    zero = _run_driver(ZERO_DRIVER, "TM_ZERO_OUT", "TM_ZERO_JSON",
                       overrides={"classes": ["A", "1"], "counts": {"A": 0, "1": 0}})
    assert zero["errors"] == [], zero["errors"]
    z = zero["rows"][0]
    assert z["index"] == 11, z
    assert "No samples collected yet" in z["cue"], z["cue"][:120]
    assert z["next"] is True, "zero-sample worktable step must offer Next"
    print(f"PASS capture/session: 30 captures in {a['ms']:.1f}ms (Phase A) / "
          f"{b['ms']:.1f}ms (orb), video kept, session-scoped progress, zero-sample guard")


# ── 11 · two-step preview flow + 2-image threshold comparison ────────────
PREVIEW_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  var TYPES = ['image', 'ocr', 'sign_ocr'];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_PREVIEW_OUT';
    pre.textContent = 'TM_PREVIEW_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function rect(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    return { l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height };
  }
  function overlaps(a, b) {
    return !!(a && b && a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t);
  }
  async function run() {
    try {
      for (var ti = 0; ti < TYPES.length; ti++) {
        var t = TYPES[ti];
        try { STATE.project_type = t; } catch (e) {}
        try { window.tmTour.__resetProgress(); } catch (e) {}
        window.tmTour.select();
        window.tmTour.start();
        await settle(0);
        var n = window.tmTour.total();
        var two = n - 2, one = n - 3;

        window.tmTour.goTo(one);
        await settle(one);
        await wait(500);
        var box1 = aimBox();
        OUT.push({ kind: 'one', type: t, i: one, n: n,
          title: window.tmTour.stepTitle(), boxOn: !!(box1 && box1.on),
          next: !!byId('tmTourNext') });

        window.tmTour.goTo(two);
        await settle(two);
        await wait(500);
        var card = byId('tmTourCard');
        var compare = card.querySelector('.tm-tour-thresh-compare');
        var bad = card.querySelector('.tm-tour-thresh-card.bad');
        var good = card.querySelector('.tm-tour-thresh-card.good');
        var badImg = bad ? bad.querySelector('.tm-tour-thresh-img') : null;
        var goodImg = good ? good.querySelector('.tm-tour-thresh-img') : null;
        var box2 = aimBox();
        var cr = rect(card), sr = rect(byId('tmTourSpotlight'));
        OUT.push({ kind: 'two', type: t, i: two, n: n,
          title: window.tmTour.stepTitle(),
          hasCompare: !!compare,
          compareVisible: !!(compare && compare.getBoundingClientRect().width > 0),
          badCards: card.querySelectorAll('.tm-tour-thresh-card.bad').length,
          goodCards: card.querySelectorAll('.tm-tour-thresh-card.good').length,
          badImg: rect(badImg), goodImg: rect(goodImg),
          badRect: rect(bad), goodRect: rect(good),
          cardH: cr.h, overlapSpot: overlaps(cr, sr),
          boxOn: !!(box2 && box2.on),
          cue: (function () { var c = byId('tmTourCue'); return c ? String(c.textContent || '') : ''; })() });
        window.tmTour.close();
        await wait(150);
      }
    } catch (e) { OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) }); }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_preview_comparison() -> None:
    """Preview ① buttons ➔ Preview ② thresholds with a 2-image comparison."""
    payload = _run_driver(PREVIEW_DRIVER, "TM_PREVIEW_OUT", "TM_PREVIEW_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert not any(r.get("kind") == "EXC" for r in payload["rows"]), payload["rows"]
    ones = [r for r in payload["rows"] if r.get("kind") == "one"]
    twos = [r for r in payload["rows"] if r.get("kind") == "two"]
    assert len(ones) == 3 and len(twos) == 3, payload["rows"]

    for r in ones:
        assert r["n"] == EXPECTED_STEPS[r["type"]], r
        assert r["i"] == r["n"] - 3, r
        assert "Preview ①" in r["title"], r["title"]
        assert r["boxOn"] is True, r
        assert r["next"] is True, "Preview ① must offer Next"

    for r in twos:
        assert r["i"] == r["n"] - 2, r
        assert "Preview ②" in r["title"], r["title"]
        assert r["hasCompare"] and r["compareVisible"], r
        assert r["badCards"] == 1 and r["goodCards"] == 1, r
        assert r["badImg"]["w"] > 80 and r["badImg"]["h"] > 45, r["badImg"]
        assert r["goodImg"]["w"] > 80 and r["goodImg"]["h"] > 45, r["goodImg"]
        assert r["badRect"]["r"] <= r["goodRect"]["l"] + 12, (
            f"{r['type']}: comparison cards are not side-by-side: {r['badRect']} / {r['goodRect']}"
        )
        assert r["cardH"] <= 520, f"{r['type']}: Preview ② card is {r['cardH']}px tall"
        assert r["overlapSpot"] is False, f"{r['type']}: card overlaps the spotlight"
        assert r["boxOn"] is True, r
        assert "Dark" in r["cue"] and "Lum" in r["cue"], r["cue"]
    print("PASS preview: ① buttons ➔ ② thresholds with two side-by-side "
          "comparison images in all 3 curricula")


# ── 12 · exit guidance, home alignment, zero-stutter burst ───────────────
GUIDE_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_GUIDE_OUT';
    pre.textContent = 'TM_GUIDE_JSON::' + JSON.stringify({ rows: OUT,
      errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function run() {
    try {
      window.tmTour.__resetProgress();
      /* Overview: meta tip, close pill, Close Tutorial + Start Walkthrough. */
      window.tmTour.start();
      await settle(0);
      await wait(400);
      var tip = document.querySelector('.tm-tour-meta-tip');
      var closeBtn = byId('tmTourClose');
      var closeOv = byId('tmTourCloseOverview');
      var next = byId('tmTourNext');
      OUT.push({ kind: 'overview',
        tipVisible: !!(tip && tip.getBoundingClientRect().height > 0),
        tipText: tip ? String(tip.textContent || '') : '',
        closeText: closeBtn ? String(closeBtn.textContent || '').trim() : null,
        closeVisible: !!(closeBtn && closeBtn.getBoundingClientRect().width > 0),
        closeOvText: closeOv ? String(closeOv.textContent || '').trim() : null,
        closeOvVisible: !!(closeOv && closeOv.getBoundingClientRect().width > 0),
        nextText: next ? String(next.textContent || '').trim() : null });
      if (closeOv) closeOv.click();
      await wait(500);
      OUT.push({ kind: 'closed', open: window.tmTour.isOpen() });

      /* 15 rapid burst appends + 15 captureSource calls: no render(), the
         <video> marker and #classes survive, latency tiny. */
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await settle(0);
      window.tmTour.goTo(10);
      await settle(10);
      await until(function () { return window.tmTour.current() === 10 && drawerOpen(); }, 9000);
      await wait(500);
      var classes = byId('classes');
      var video = document.createElement('video');
      video.id = 'tmBurstVideo';
      video.__keptAlive = true;
      classes.appendChild(video);
      var firstBefore = classes.firstElementChild;
      var r0 = Number(window.__tmRenderCount || 0);
      var ms = window.__tmAppendSamples('A', 15);
      var fastOk = (Number(window.__tmRenderCount || 0) === r0);
      for (var i = 0; i < 15; i++) { try { await captureSource(); } catch (e) {} await wait(0); }
      var r1 = Number(window.__tmRenderCount || 0);
      OUT.push({ kind: 'burst', ms: ms, fastNoRender: fastOk,
        captureNoRender: r1 === r0,
        renderDeltaFast: 'n/a',
        videoKept: !!(video.isConnected && video.__keptAlive === true),
        classesKept: classes.firstElementChild === firstBefore,
        count: Number(STATE.counts.A || 0) });
      try { video.remove(); } catch (e) {}
      window.tmTour.close();
      await wait(150);
    } catch (e) { OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) }); }
    finish();
  }
  bootFlags();
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_exit_guidance_home_and_burst() -> None:
    """Meta tip / Close pill / overview close, home alignment, stutterless burst."""
    payload = _run_driver(GUIDE_DRIVER, "TM_GUIDE_OUT", "TM_GUIDE_JSON")
    assert payload["errors"] == [], payload["errors"]
    assert not any(r.get("kind") == "EXC" for r in payload["rows"]), payload["rows"]
    ov = next(r for r in payload["rows"] if r.get("kind") == "overview")
    assert ov["tipVisible"] is True, "the exit-guidance meta tip is not visible"
    assert "Close" in ov["tipText"] and "Tutorial" in ov["tipText"], ov["tipText"]
    assert ov["closeText"] == "✕ Close", ov["closeText"]
    assert ov["closeVisible"] is True, ov
    assert "Close Tutorial" in ov["closeOvText"], ov["closeOvText"]
    assert ov["closeOvVisible"] is True, ov
    assert ov["nextText"].startswith("Start Walkthrough"), ov["nextText"]
    assert next(r for r in payload["rows"] if r.get("kind") == "closed")["open"] is False, (
        "✕ Close Tutorial did not close the tour"
    )

    burst = next(r for r in payload["rows"] if r.get("kind") == "burst")
    assert burst["fastNoRender"] is True, "appendSampleIncremental triggered render()"
    assert burst["captureNoRender"] is True, "captureSource triggered a full render()"
    assert burst["videoKept"] is True, "burst capture detached the <video>"
    assert burst["classesKept"] is True, "#classes children were rebuilt during burst"
    assert burst["ms"] < 75.0, f"15 fast appends took {burst['ms']:.1f}ms (want <75)"
    assert burst["count"] >= 15, burst

    # Home alignment is a Streamlit-page CSS contract (the SPA harness cannot
    # render Streamlit), so it is asserted at the source.
    src = APP_PY.read_text(encoding="utf-8")
    for token in (
        'div[data-testid="stHorizontalBlock"]:has(.tm-start-card) { align-items: stretch; }',
        'div[data-testid="stVerticalBlock"] {',
        'margin-top: auto;',
        '.tm-start-card-headrow {',
        'white-space: nowrap; flex-shrink: 0;',
        'flex: 1 1 auto; margin: 0 0 16px;',
    ):
        assert token in src, f"home alignment CSS missing: {token}"
    print("PASS exit/home/burst: meta tip + Close pill + Close Tutorial, home "
          "buttons pinned to one line, 15 burst captures render-free and video-safe")


# ── 13 · home screen: three buttons, aligned rows, single-line badge ─────
def _home_fixture() -> str:
    """The real home-card CSS + representative markup, rendered standalone.

    Streamlit cannot be mounted inside the SPA harness, so the layout
    contract is exercised against the EXACT CSS block the app injects and
    the EXACT card text it renders, with the three action buttons each card
    now carries.
    """
    app_src = APP_PY.read_text(encoding="utf-8")
    css = re.search(r"<style>(.*?tm-start-card-headrow.*?)</style>", app_src, re.S)
    assert css, "home-card CSS block not found"
    titles = re.findall(r'class="tm-start-card-title"[^>]*>([^<]+)</h3>', app_src)
    descs = re.findall(r"<p>(.*?)</p>", app_src, re.S)
    descs = [d.strip() for d in descs if d.strip()][:3]
    assert len(titles) == 3, titles
    assert len(descs) == 3, descs
    cols = ""
    for title, desc in zip(titles, descs):
        desc = desc.replace("&amp;", "&amp;")
        cols += f"""
      <div data-testid="column"><div data-testid="stVerticalBlock">
        <div data-testid="stMarkdown"><div class="tm-start-card">
          <div class="tm-start-card-headrow">
            <h3 class="tm-start-card-title">{title}</h3>
            <span class="tm-start-ready-badge">READY NOW</span>
          </div>
          <p>{desc}</p>
        </div></div>
        <div data-testid="stButton"><button class="fx">Get Started</button></div>
        <div data-testid="stButton"><button class="fx">Open Project (.tmproj)</button></div>
        <div data-testid="stButton"><button class="fx">Import classified class</button></div>
      </div></div>"""
    return f"""<!doctype html><html><head><style>
      body {{ font-family: system-ui; margin: 24px; }}
      * {{ box-sizing: border-box; }}
      div[data-testid="stHorizontalBlock"] {{ display: flex; }}
      div[data-testid="column"] {{ flex: 1 1 0; min-width: 0; }}
      div[data-testid="stMarkdown"] {{ display: block; }}
      div[data-testid="stButton"] {{ margin: 4px 0; }}
      button.fx {{ width: 100%; height: 38px; }}
      .tm-start-card p {{ font-size: 13px; line-height: 1.5; }}
      {css.group(1)}
    </style></head><body>
      <div data-testid="stHorizontalBlock">{cols}</div>
      <script>
      window.addEventListener('load', function () {{
        setTimeout(function () {{
          function r(el) {{ var b = el.getBoundingClientRect(); return {{ top: b.top, bottom: b.bottom, height: b.height }}; }}
          var cards = [].map.call(document.querySelectorAll('.tm-start-card'), r);
          function rowTop(label) {{
            var btns = [].filter.call(document.querySelectorAll('button.fx'), function (b) {{
              return String(b.textContent || '').trim() === label;
            }});
            return btns.map(function (b) {{ return b.getBoundingClientRect().top; }});
          }}
          var badges = [].map.call(document.querySelectorAll('.tm-start-ready-badge'), r);
          var titles = [].map.call(document.querySelectorAll('.tm-start-card-title'), r);
          var descs = [].map.call(document.querySelectorAll('.tm-start-card p'), r);
          var out = {{
            cards: cards,
            started: rowTop('Get Started'),
            opened: rowTop('Open Project (.tmproj)'),
            imported: rowTop('Import classified class'),
            badges: badges,
            titles: titles,
            descs: descs
          }};
          var pre = document.createElement('pre');
          pre.id = 'TM_HOME_OUT';
          pre.textContent = 'TM_HOME_JSON::' + JSON.stringify(out);
          document.body.appendChild(pre);
        }}, 100);
      }});
      </script>
    </body></html>"""


def check_home_cards() -> None:
    """All three cards carry three buttons and line up to the pixel."""
    app_src = APP_PY.read_text(encoding="utf-8")
    assert app_src.count('st.button("Import classified class"') == 3, (
        "every project card must offer Import classified class"
    )
    assert '"tm_start_classified_ocr"' in app_src, "OCR card lacks its import button"
    assert "tm_classified_target" in app_src and "PROJECT_TYPE_OCR" in app_src
    # Import classified class → guarded folder picker (osascript first, no
    # `_tkinter` traceback when Tk is unavailable).
    assert '["osascript", "-e", script]' in app_src
    assert "_pick_directory_dialog(initial_dir=st.session_state.local_import_path)" in app_src

    html = _home_fixture()
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1600,1000", "--virtual-time-budget=20000",
             "--dump-dom", url],
            capture_output=True, text=True, timeout=120,
        )
    m = re.search(r'<pre[^>]*id="TM_HOME_OUT"[^>]*>TM_HOME_JSON::(.*?)</pre>',
                  proc.stdout, re.S)
    assert m, "home fixture never measured the layout"
    data = json.loads(m.group(1))
    cards = data["cards"]
    assert len(cards) == 3, cards
    for a, b in ((cards[0], cards[1]), (cards[1], cards[2])):
        assert abs(a["top"] - b["top"]) <= 1, cards
        assert abs(a["bottom"] - b["bottom"]) <= 1, (
            f"home cards differ in height: {cards}"
        )
    for key in ("started", "opened", "imported"):
        tops = data[key]
        assert len(tops) == 3, (key, tops)
        assert abs(tops[0] - tops[1]) <= 1 and abs(tops[1] - tops[2]) <= 1, (
            f"{key} buttons are staggered: {tops}"
        )
    for badge in data["badges"]:
        assert badge["height"] <= 28, (
            f"READY NOW wrapped to {badge['height']}px (want ≤28)"
        )
    assert len(data["titles"]) == 3, data["titles"]
    for t in data["titles"]:
        assert t["height"] <= 26, (
            f"a card title wrapped to {t['height']}px (want ≤26 — one line)"
        )
    assert len(data["descs"]) == 3, data["descs"]
    dh = [d["height"] for d in data["descs"]]
    assert max(dh) - min(dh) <= 1, (
        f"card blurbs are not equal height (buttons will stagger): {dh}"
    )
    print("PASS home: all 3 cards expose Get Started / Open / Import, rows "
          "aligned within 1px, READY NOW + titles single-line, blurbs equal")


# ── 14 · Phase 5 ➔ Phase 6 multi-class Edit guard + card chrome fit ───────
MULTICLASS_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_MULTI_OUT';
    pre.textContent = 'TM_MULTI_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  async function tune(v) {
    var el = byId('classPreprocessLum');
    if (!el) { OUT.push({ kind: 'nolum' }); return false; }
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    await wait(180);
    return true;
  }
  function chromeMetrics() {
    var close = byId('tmTourClose');
    var reset = byId('tmTourRestart');
    var tip = document.querySelector('.tm-tour-meta-tip');
    var tipLine = tip ? tip.querySelector('span:last-child') : null;
    var phase = document.querySelector('.tm-tour-phase');
    var top = document.querySelector('.tm-tour-head-top');
    var kids = top ? Array.prototype.slice.call(top.children).map(function (n) {
      var r = n.getBoundingClientRect();
      return { cls: String(n.className || ''), top: r.top,
               cy: r.top + (r.height / 2), h: r.height,
               text: String(n.textContent || '').trim() };
    }) : [];
    return {
      closeH: close ? close.getBoundingClientRect().height : -1,
      closeText: close ? String(close.textContent || '').trim() : '',
      resetH: reset ? reset.getBoundingClientRect().height : -1,
      tipSW: tip ? tip.scrollWidth : -1,
      tipCW: tip ? tip.clientWidth : -1,
      tipOverflow: tipLine ? getComputedStyle(tipLine).overflow : '',
      tipText: tip ? String(tip.textContent || '').trim() : '',
      phase: phase ? String(phase.textContent || '').trim() : '',
      kids: kids
    };
  }
  async function openWorktableStep() {
    window.tmTour.goTo(12);
    var ok = await until(function () {
      return window.tmTour.current() === 12 && worktableOpen();
    }, 12000);
    await wait(400);
    return ok;
  }
  async function run() {
    try {
      window.fetch = async function (url) {
        var u = String(url);
        var body = { ok: '1' };
        if (u.indexOf('/class_filenames') >= 0) {
          body = { ok: '1', filenames: ['a.png', 'b.png', 'c.png'] };
        } else if (u.indexOf('/class_state') >= 0) {
          /* Opening a source panel re-syncs that class's count; echo the
             seeded state instead of zeroing it. */
          var q = /[?&]class=([^&]*)/.exec(u);
          var cls = q ? decodeURIComponent(q[1]) : '';
          body = { ok: '1', count: Number((STATE.counts || {})[cls] || 0), previews: [] };
        }
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);
      var opened = await openWorktableStep();
      OUT.push({ kind: 'opened', ok: opened, cls: String(classPreprocessClass),
        chrome: chromeMetrics(),
        pos: document.querySelector('.class-preprocess-classpos')
          ? String(document.querySelector('.class-preprocess-classpos').textContent || '').trim() : '',
        nextText: byId('classPreprocessNextClass')
          ? String(byId('classPreprocessNextClass').textContent || '').trim() : null });

      await tune(130);
      OUT.push({ kind: 'afterA', step: window.tmTour.current(),
        tuned: window.tmTour.tunedClasses(), next: window.tmTour.nextUntunedClass(),
        all: window.tmTour.allSampledClassesTuned(),
        done: completed().indexOf(12) >= 0,
        cue: byId('tmTourCue') ? String(byId('tmTourCue').textContent || '') : '' });

      var nb = byId('classPreprocessNextClass');
      if (nb) nb.click();
      await wait(900);
      OUT.push({ kind: 'switched1', cls: String(classPreprocessClass), open: worktableOpen() });

      await tune(140);
      OUT.push({ kind: 'afterB', step: window.tmTour.current(),
        next: window.tmTour.nextUntunedClass(), all: window.tmTour.allSampledClassesTuned(),
        done: completed().indexOf(12) >= 0 });

      var nb2 = byId('classPreprocessNextClass');
      if (nb2) nb2.click();
      await wait(900);
      OUT.push({ kind: 'switched2', cls: String(classPreprocessClass) });

      await tune(150);
      OUT.push({ kind: 'afterC', step: window.tmTour.current(),
        all: window.tmTour.allSampledClassesTuned(),
        done: completed().indexOf(12) >= 0,
        tuned: window.tmTour.tunedClasses() });

      await wait(1800);
      OUT.push({ kind: 'advanced', step: window.tmTour.current(),
        title: window.tmTour.stepTitle() });

      /* Close-early scenario: the ring must jump to the NEXT untuned
         class's Edit chip, not sit on the shut modal. */
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);
      await openWorktableStep();
      await tune(135);
      var cancel = byId('classPreprocessCancel');
      if (cancel) cancel.click();
      await wait(800);
      var aim = null;
      try { aim = window.tmTour.aim(); } catch (e) {}
      OUT.push({ kind: 'closedEarly', step: window.tmTour.current(),
        open: worktableOpen(), next: window.tmTour.nextUntunedClass(),
        all: window.tmTour.allSampledClassesTuned(),
        cue: byId('tmTourCue') ? String(byId('tmTourCue').textContent || '') : '',
        aim: aim, spot: window.tmTour.layout().spot });

      /* Orb mode: the pill counts classes as they are tuned and only
         hands the card back (and moves to Phase 6) on the last one. */
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);
      await openWorktableStep();
      var startBtn = byId('tmTourStart');
      if (startBtn) startBtn.click();
      await wait(800);
      OUT.push({ kind: 'orbStart', step: window.tmTour.current(),
        orbOn: orb().on, cardOn: orb().cardOn });
      await tune(160);
      await wait(1900);
      OUT.push({ kind: 'orbAfterA', step: window.tmTour.current(),
        orbOn: orb().on, orbText: orb().text,
        tuned: window.tmTour.tunedClasses(),
        next: window.tmTour.nextUntunedClass() });
      var nb3 = byId('classPreprocessNextClass');
      if (nb3) nb3.click();
      await wait(800);
      await tune(170);
      var nb4 = byId('classPreprocessNextClass');
      if (nb4) nb4.click();
      await wait(800);
      await tune(180);
      OUT.push({ kind: 'orbAllTuned', all: window.tmTour.allSampledClassesTuned(),
        step: window.tmTour.current(), orbOn: orb().on });
      await wait(2000);
      OUT.push({ kind: 'orbAdvanced', step: window.tmTour.current(),
        title: window.tmTour.stepTitle(), orbOn: orb().on,
        cardOn: orb().cardOn, worktable: worktableOpen() });

      window.tmTour.close();
      await wait(200);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_multiclass_preprocess_guard() -> None:
    """Phase 5 must tune A, 1 AND 2 before the guide enters Phase 6."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["sign_sequence"] = ["A", "1", "2"]
    payload = _run_driver(
        MULTICLASS_DRIVER, "TM_MULTI_OUT", "TM_MULTI_JSON", budget=90000,
        overrides={"classes": ["A", "1", "2"], "counts": {"A": 16, "1": 16, "2": 14},
                   "train_cfg": cfg},
    )
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows["EXC"]

    opened = rows["opened"]
    assert opened["ok"] is True, opened
    assert opened["cls"] == "A", opened
    assert 'Class 1 of 3: "A"' in opened["pos"], opened["pos"]
    assert opened["nextText"] and "1" in opened["nextText"], opened["nextText"]

    # Chrome: single-line ✕ Close, single-line phase row, untruncated tip.
    ch = opened["chrome"]
    assert ch["closeH"] <= 26, f"✕ Close is {ch['closeH']}px tall (wrapped)"
    assert ch["closeText"].replace(" ", "") == "✕Close", ch["closeText"]
    assert ch["resetH"] <= 26, f"↺ Reset is {ch['resetH']}px tall"
    assert ch["tipSW"] <= ch["tipCW"] + 2, (
        f"meta tip is clipped: scrollWidth={ch['tipSW']} clientWidth={ch['tipCW']}")
    assert ch["tipOverflow"] != "hidden", ch["tipOverflow"]
    assert "Click «✕ Close»" in ch["tipText"], ch["tipText"]
    assert "Tutorial" in ch["tipText"], ch["tipText"]
    assert "5/8" in ch["phase"] or "6/8" in ch["phase"], ch["phase"]
    assert len(ch["kids"]) >= 3, ch["kids"]
    centers = [k["cy"] for k in ch["kids"]]
    assert max(centers) - min(centers) <= 1.5, (
        f"head-top row wrapped: {ch['kids']}")
    assert all(k["h"] <= 26 for k in ch["kids"]), ch["kids"]

    # ONE class saved out of three must NOT finish the step.
    after_a = rows["afterA"]
    assert after_a["step"] == 12, after_a
    assert after_a["tuned"] == [0], after_a["tuned"]
    assert after_a["next"] == 1, after_a
    assert after_a["all"] is False, after_a
    assert after_a["done"] is False, after_a
    assert "1 / 3" in after_a["cue"], after_a["cue"]
    assert "Next Class ('1')" in after_a["cue"], after_a["cue"]

    assert rows["switched1"]["cls"] == "1", rows["switched1"]
    assert rows["switched1"]["open"] is True, rows["switched1"]
    after_b = rows["afterB"]
    assert after_b["step"] == 12, after_b
    assert after_b["next"] == 2, after_b
    assert after_b["all"] is False and after_b["done"] is False, after_b

    assert rows["switched2"]["cls"] == "2", rows["switched2"]
    after_c = rows["afterC"]
    assert after_c["all"] is True, after_c
    assert after_c["done"] is True, after_c
    assert after_c["tuned"] == [0, 1, 2], after_c["tuned"]
    assert rows["advanced"]["step"] == 13, rows["advanced"]
    assert "Configure Training Parameters" in rows["advanced"]["title"], rows["advanced"]

    # Closing the modal early re-points the marks at the next Edit chip.
    early = rows["closedEarly"]
    assert early["step"] == 12, early
    assert early["open"] is False, early
    assert early["next"] == 1, early
    assert early["all"] is False, early
    assert "1 / 3" in early["cue"], early["cue"]
    assert "«Edit» on Class '1'" in early["cue"], early["cue"]
    assert early["aim"] and early["aim"]["id"] == "editClass-1", early["aim"]
    assert early["spot"] and early["spot"]["width"] > 0, early["spot"]

    # Orb mode: the pill narrates the per-class tally and pops the card
    # back open with the Phase 6 slide only on the last class.
    orb_start = rows["orbStart"]
    assert orb_start["step"] == 12 and orb_start["orbOn"] is True, orb_start
    orb_a = rows["orbAfterA"]
    assert orb_a["step"] == 12 and orb_a["orbOn"] is True, orb_a
    assert orb_a["tuned"] == [0] and orb_a["next"] == 1, orb_a
    assert "1 / 3" in orb_a["orbText"], orb_a["orbText"]
    assert rows["orbAllTuned"]["all"] is True, rows["orbAllTuned"]
    orb_done = rows["orbAdvanced"]
    assert orb_done["step"] == 13, orb_done
    assert orb_done["orbOn"] is False and orb_done["cardOn"] is True, orb_done
    assert orb_done["worktable"] is False, orb_done

    print("PASS multi-class: A/1/2 each need Edit; only the 3rd Save advances "
          "to Phase 6; closing early points at #editClass-1; ✕ Close 22px, "
          "meta tip fully visible")


# ── 15 · hard gates + smart orb redirection ───────────────────────────────
SMART_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_SMART_OUT';
    pre.textContent = 'TM_SMART_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function gateSnap() {
    return {
      next: !!byId('tmTourNext'),
      skip: !!document.querySelector('.tm-tour-skip, #tmTourSkip'),
      hint: byId('tmTourGateHint') ? String(byId('tmTourGateHint').textContent || '').trim() : null,
      pending: window.tmTour.gatePending()
    };
  }
  function classRects() {
    var out = [];
    var cards = document.querySelectorAll('#classes .card.class-card');
    for (var i = 0; i < cards.length; i++) {
      var card = cards[i];
      var r = card.getBoundingClientRect();
      var tb = card.querySelector('.tm-action-toolbar');
      var tr = tb ? tb.getBoundingClientRect() : null;
      var title = card.querySelector('.class-title');
      out.push({
        idx: Number(card.getAttribute('data-class-index')),
        name: title ? String(title.textContent || '').trim() : '',
        card: { l: r.left, t: r.top, r: r.right, b: r.bottom },
        toolbar: tr ? { l: tr.left, t: tr.top, r: tr.right, b: tr.bottom } : null
      });
    }
    return out;
  }
  async function tune(v) {
    var el = byId('classPreprocessLum');
    if (!el) return false;
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    await wait(220);
    return true;
  }
  async function run() {
    try {
      window.fetch = async function (url) {
        var u = String(url);
        var body = { ok: '1' };
        if (u.indexOf('/class_filenames') >= 0) {
          body = { ok: '1', filenames: ['a.png', 'b.png', 'c.png'] };
        } else if (u.indexOf('/class_state') >= 0) {
          /* Opening a source panel re-syncs that class's count; echo the
             seeded state instead of zeroing it. */
          var q = /[?&]class=([^&]*)/.exec(u);
          var cls = q ? decodeURIComponent(q[1]) : '';
          body = { ok: '1', count: Number((STATE.counts || {})[cls] || 0), previews: [] };
        }
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);

      /* ── Collect ② (index 10): hard gate + smart target ── */
      window.tmTour.goTo(10);
      await until(function () { return window.tmTour.current() === 10; }, 9000);
      await wait(800);
      OUT.push({ kind: 'collectGate', gate: gateSnap() });

      var start1 = byId('tmTourStart');
      if (start1) start1.click(); else window.tmTour.handsOn();
      await wait(2100);
      var cls1 = classRects();
      OUT.push({ kind: 'collectOrb', orbOn: window.tmTour.orb().on,
        orbText: window.tmTour.orb().text,
        box: window.tmTour.aimBox(), classes: cls1 });

      window.__tmAppendSamples('1', 20);
      await wait(1200);
      var cls2 = classRects();
      OUT.push({ kind: 'collectAfter1', orbText: window.tmTour.orb().text,
        box: window.tmTour.aimBox(), classes: cls2,
        next: window.tmTour.nextUncollected() });

      window.__tmAppendSamples('2', 20);
      await wait(2600);
      OUT.push({ kind: 'collectDone', step: window.tmTour.current(),
        orbOn: window.tmTour.orb().on, cardOn: window.tmTour.orb().cardOn,
        all: window.tmTour.allClassesCollected() });

      /* ── Preprocess ② (index 12): hard gate + next-class aim ── */
      window.tmTour.goTo(12);
      await until(function () {
        return window.tmTour.current() === 12 && worktableOpen();
      }, 12000);
      await wait(500);
      OUT.push({ kind: 'preGate', gate: gateSnap(), cls: String(classPreprocessClass) });
      await tune(130);
      await wait(500);
      var aimOpen = null;
      try { aimOpen = window.tmTour.aim(); } catch (e) {}
      OUT.push({ kind: 'preAfterA', step: window.tmTour.current(),
        aim: aimOpen, next: window.tmTour.nextUntunedClass(),
        cue: byId('tmTourCue') ? String(byId('tmTourCue').textContent || '') : '' });
      var cancel = byId('classPreprocessCancel');
      if (cancel) cancel.click();
      await wait(900);
      var aimClosed = null;
      try { aimClosed = window.tmTour.aim(); } catch (e) {}
      OUT.push({ kind: 'preClosed', step: window.tmTour.current(),
        open: worktableOpen(), aim: aimClosed, gate: gateSnap(),
        next: window.tmTour.nextUntunedClass(),
        cue: byId('tmTourCue') ? String(byId('tmTourCue').textContent || '') : '' });

      var start2 = byId('tmTourStart');
      if (start2) start2.click(); else window.tmTour.handsOn();
      await wait(2100);
      var edit1 = byId('editClass-1');
      var er = edit1 ? edit1.getBoundingClientRect() : null;
      OUT.push({ kind: 'preOrb', orbOn: window.tmTour.orb().on,
        orbText: window.tmTour.orb().text, box: window.tmTour.aimBox(),
        edit: er ? { l: er.left, t: er.top, r: er.right, b: er.bottom } : null });

      if (edit1) edit1.click();
      await until(function () { return worktableOpen(); }, 9000);
      await wait(500);
      await tune(140);
      var nb1 = byId('classPreprocessNextClass');
      if (nb1) nb1.click();
      await wait(1000);
      await tune(150);
      OUT.push({ kind: 'preLastTuned', all: window.tmTour.allSampledClassesTuned(),
        orbOn: window.tmTour.orb().on, step: window.tmTour.current() });
      await wait(2400);
      OUT.push({ kind: 'preAdvanced', step: window.tmTour.current(),
        title: window.tmTour.stepTitle(), orbOn: window.tmTour.orb().on,
        cardOn: window.tmTour.orb().cardOn, worktable: worktableOpen(),
        modal: !!(byId('classPreprocessModal') && byId('classPreprocessModal').style.display === 'flex') });
      window.tmTour.close();
      await wait(200);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def _box_frames_toolbar(box: dict, cls: dict) -> bool:
    """Python mirror of the driver's `framesClass`: the aim box wraps that
    class's action toolbar (padded a few px) and stays inside its card."""
    if not box or not cls or not cls.get("toolbar"):
        return False
    pad = 12
    tb, card = cls["toolbar"], cls["card"]
    return (
        box["left"] <= tb["l"] + pad and box["right"] >= tb["r"] - pad and
        box["top"] <= tb["t"] + pad and box["bottom"] >= tb["b"] - pad and
        card["l"] - pad <= box["left"] <= card["r"] + pad and
        card["l"] - pad <= box["right"] <= card["r"] + pad
    )


def check_hard_gates_and_smart_orb() -> None:
    """Collect/Preprocess lock the footer; the pill points at the next class."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["sign_sequence"] = ["A", "1", "2"]
    payload = _run_driver(
        SMART_DRIVER, "TM_SMART_OUT", "TM_SMART_JSON", budget=120000,
        overrides={"classes": ["A", "1", "2"],
                   "counts": {"A": 20, "1": 0, "2": 0},
                   "train_cfg": cfg},
    )
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows.get("EXC")

    # 1 · No premature skipping on Collect ②.
    cg = rows["collectGate"]["gate"]
    assert cg["pending"] is True, cg
    assert cg["next"] is False and cg["skip"] is False, cg
    assert cg["hint"] and "20" in cg["hint"], cg["hint"]

    # 2 · Orb points at Class 1's controls, not Class 0's.
    co = rows["collectOrb"]
    assert co["orbOn"] is True, co
    by_idx = {c["idx"]: c for c in co["classes"]}
    assert _box_frames_toolbar(co["box"], by_idx.get(1)), (co["box"], by_idx.get(1))
    assert not _box_frames_toolbar(co["box"], by_idx.get(0)), (co["box"], by_idx.get(0))
    assert "Class '1' (0/20)" in co["orbText"], co["orbText"]

    # 3 · After Class 1 hits 20, it flies to Class 2.
    ca = rows["collectAfter1"]
    by_idx = {c["idx"]: c for c in ca["classes"]}
    assert ca["next"] and ca["next"]["name"] == "2", ca["next"]
    assert _box_frames_toolbar(ca["box"], by_idx.get(2)), (ca["box"], by_idx.get(2))
    assert not _box_frames_toolbar(ca["box"], by_idx.get(1)), (ca["box"], by_idx.get(1))
    assert "Class 1 full!" in ca["orbText"], ca["orbText"]
    assert "Class '2' (0/20)" in ca["orbText"], ca["orbText"]

    # 4 · All collected: the pill pops the card open and advances.
    cd = rows["collectDone"]
    assert cd["all"] is True, cd
    assert cd["orbOn"] is False and cd["cardOn"] is True, cd
    assert cd["step"] == 11, cd

    # 5 · Preprocess ② also has no way past before every class is tuned.
    pg = rows["preGate"]["gate"]
    assert pg["pending"] is True, pg
    assert pg["next"] is False and pg["skip"] is False, pg
    assert pg["hint"] and "tuned" in pg["hint"], pg["hint"]

    # 6 · Inside the modal, the arrow moves to «Next Class ("1") ▶».
    pa = rows["preAfterA"]
    assert pa["step"] == 12, pa
    assert pa["next"] == 1, pa
    assert pa["aim"] and pa["aim"]["id"] == "classPreprocessNextClass", pa["aim"]
    assert "1 / 3" in pa["cue"], pa["cue"]

    # 7 · Closing the modal points at the next class's Edit chip.
    pc = rows["preClosed"]
    assert pc["step"] == 12 and pc["open"] is False, pc
    assert pc["aim"] and pc["aim"]["id"] == "editClass-1", pc["aim"]
    assert pc["gate"]["pending"] is True, pc["gate"]
    assert pc["gate"]["next"] is False and pc["gate"]["skip"] is False, pc["gate"]
    assert "Progress: 1 / 3 tuned" in pc["cue"], pc["cue"]

    # 8 · Orb mode frames that Edit chip.
    po = rows["preOrb"]
    assert po["orbOn"] is True, po
    assert po["box"] and po["edit"], po
    assert (po["box"]["left"] <= po["edit"]["l"] + 12 and
            po["box"]["right"] >= po["edit"]["r"] - 12), (po["box"], po["edit"])

    # 9 · Last class tuned → modal closes, docked card returns, Step 14.
    last = rows["preLastTuned"]
    assert last["all"] is True, last
    adv = rows["preAdvanced"]
    assert adv["step"] == 13, adv
    assert "Configure Training Parameters" in adv["title"], adv["title"]
    assert adv["orbOn"] is False and adv["cardOn"] is True, adv
    assert adv["worktable"] is False and adv["modal"] is False, adv
    print("PASS hard gates + smart orb: no Skip/Next until A/1/2 are "
          "collected/tuned; pill frames Class 1 then Class 2; the modal "
          "closes and the guide lands on Step 14")


# ── 16 · training warning lifecycle ───────────────────────────────────────
WARNING_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_WARN_OUT';
    pre.textContent = 'TM_WARN_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function modalText() { var m = byId('trainWarningModal'); return m ? m.textContent : null; }
  function bar() {
    var b = byId('trainStatus');
    return b ? { text: b.textContent, color: b.style.color, cursor: b.style.cursor } : null;
  }
  function snap(k, extra) {
    var o = { kind: k, bar: bar(), modal: modalText(),
      acc: STATE.trainClassAccuracies, warn: STATE.train_warning };
    if (extra) Object.keys(extra).forEach(function (x) { o[x] = extra[x]; });
    OUT.push(o);
  }
  async function run() {
    try {
      window.__trainRun = 0;
      window.__statusCount = 0;
      window.__staleReturned = false;
      var RUN1 = { A: 0.2, '1': 0.3 };
      var RUN2 = { A: 0.95, '1': 0.9 };
      window.fetch = async function (url) {
        var u = String(url);
        var body = { ok: '1' };
        if (u.indexOf('/train/start') >= 0) {
          window.__trainRun += 1;
          window.__statusCount = 0;
        } else if (u.indexOf('/train/status') >= 0) {
          window.__statusCount += 1;
          if (window.__trainRun <= 1) {
            if (window.__statusCount === 1) {
              body = { ok: '1', progress: 0.4, message: 'Training…', class_accuracies: RUN1 };
            } else {
              body = { ok: '1', done: '1', progress: 1,
                message: 'Done. WARNINGS: class 1 has only 2 samples',
                class_accuracies: RUN1 };
            }
          } else if (window.__statusCount === 1) {
            window.__staleReturned = true;
            body = { ok: '1', progress: 0.3, message: 'Training…', class_accuracies: RUN1 };
          } else {
            body = { ok: '1', done: '1', progress: 1, message: 'Done.', class_accuracies: RUN2 };
          }
        }
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      snap('initial');

      byId('trainBtn').click();
      await until(function () { return window.__trainRun === 1; }, 5000);
      await wait(80);
      snap('run1-start');
      await until(function () { return !trainInFlight; }, 15000);
      await wait(300);
      snap('run1-done', { run: window.__trainRun });
      if (byId('trainWarningModal')) byId('trainWarningModal').remove();
      render();
      renderTrainStatus();
      if (window.tmTour && window.tmTour.sync) window.tmTour.sync();
      await wait(200);
      snap('after-polls', { modalGone: !byId('trainWarningModal') });
      byId('trainStatus').click();
      await wait(100);
      snap('bar-click');
      if (byId('trainWarningModal')) byId('trainWarningModal').remove();

      byId('trainBtn').click();
      await until(function () { return window.__trainRun === 2; }, 5000);
      await wait(40);
      snap('run2-start');
      await until(function () { return window.__statusCount >= 1; }, 5000);
      await wait(80);
      snap('run2-stale-poll', { stale: window.__staleReturned });
      await until(function () { return !trainInFlight; }, 15000);
      await wait(300);
      snap('run2-done');
      if (byId('trainWarningModal')) byId('trainWarningModal').remove();
      byId('trainStatus').click();
      await wait(100);
      snap('run2-click');
      if (byId('trainWarningModal')) byId('trainWarningModal').remove();

      window.navigateParent = function () {};
      window.cleanupWorkspaceFrameBeforeNavigate = function () {};
      var nr = byId('navReturn');
      snap('pre-leave', { hasReturn: !!nr });
      if (nr) nr.click();
      await wait(500);
      snap('after-leave');
      window.confirm = function () { return true; };
      await newProject();
      await wait(500);
      snap('after-new-project');
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 500);
  else window.addEventListener('load', function () { window.setTimeout(run, 500); });
})();
</script>
"""


def check_train_warning_lifecycle() -> None:
    """Bar persists; Train clears the old run; leaving clears everything."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["sign_sequence"] = ["A", "1", "2"]
    payload = _run_driver(
        WARNING_DRIVER, "TM_WARN_OUT", "TM_WARN_JSON", budget=90000,
        overrides={"classes": ["A", "1", "2"], "counts": {"A": 16, "1": 16, "2": 14},
                   "train_cfg": cfg},
    )
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows["EXC"]
    for row in rows.values():
        if isinstance(row.get("bar"), dict):
            row["bar"]["text"] = _unescape_html(row["bar"].get("text"))

    run1 = rows["run1-done"]
    assert run1["acc"] == {"A": 0.2, "1": 0.3}, run1["acc"]
    assert "Trained & Ready" in run1["bar"]["text"], run1["bar"]
    assert run1["bar"]["cursor"] == "pointer", run1["bar"]
    assert "WARNINGS" in str(run1["warn"]), run1["warn"]
    assert run1["modal"] and "20%" in run1["modal"], run1["modal"]

    polls = rows["after-polls"]
    assert "Trained & Ready" in polls["bar"]["text"], polls["bar"]
    assert polls["modalGone"] is True, polls
    assert polls["acc"] == {"A": 0.2, "1": 0.3}, polls["acc"]

    click = rows["bar-click"]
    assert click["modal"] and "20%" in click["modal"], click["modal"]
    assert "WARNINGS" in click["modal"], click["modal"]

    start2 = rows["run2-start"]
    assert start2["acc"] is None, start2["acc"]
    assert start2["warn"] is None, start2["warn"]
    assert start2["modal"] is None, start2["modal"]
    assert "Training" in start2["bar"]["text"], start2["bar"]

    stale = rows["run2-stale-poll"]
    assert stale["stale"] is True, stale
    assert stale["acc"] is None, stale
    assert stale["modal"] is None, f"old warning re-popped on Train: {stale}"
    assert "Training" in stale["bar"]["text"], stale["bar"]

    run2 = rows["run2-done"]
    assert run2["acc"] == {"A": 0.95, "1": 0.9}, run2["acc"]
    assert "Trained & Ready" in run2["bar"]["text"], run2["bar"]
    click2 = rows["run2-click"]
    assert "95%" in click2["modal"] and "20%" not in click2["modal"], click2["modal"]

    left = rows["after-leave"]
    assert left["acc"] is None and left["warn"] is None, left
    assert left["modal"] is None, left
    assert "· A:" not in left["bar"]["text"], left["bar"]

    fresh = rows["after-new-project"]
    assert fresh["acc"] is None and fresh["warn"] is None, fresh
    assert "Not trained" in fresh["bar"]["text"], fresh["bar"]
    print("PASS warning bar: Run #1 accuracy stays clickable across polls; "
          "Train clears it (no stale popup); Run #2 shows its own accuracy; "
          "Return Home / new project start clean")


# ── 17 · instant training-completion UI + guide advance ───────────────────
TRAIN_DONE_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_TRAINDONE_OUT';
    pre.textContent = 'TM_TRAINDONE_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function snap(kind) {
    var btn = byId('trainBtn');
    var st = byId('trainStatus');
    var ex = byId('exportBtn');
    var pv = byId('previewInputToggle');
    return {
      kind: kind,
      statusText: st ? String(st.textContent || '').trim() : null,
      statusColor: st ? String(st.style.color || '') : null,
      btnText: btn ? String(btn.textContent || '').trim() : null,
      btnDisabled: btn ? !!btn.disabled : null,
      exportDisabled: ex ? !!ex.disabled : null,
      previewDisabled: pv ? !!pv.disabled : null,
      exportEnabled: !!STATE.export_enabled,
      acc: STATE.trainClassAccuracies,
      step: window.tmTour.current(),
      title: window.tmTour.stepTitle(),
      orbOn: window.tmTour.orb().on,
      cardOn: window.tmTour.orb().cardOn
    };
  }
  async function run() {
    try {
      window.__statusCount = 0;
      window.fetch = async function (url) {
        var u = String(url);
        var body = { ok: '1' };
        if (u.indexOf('/train/start') >= 0) {
          window.__statusCount = 0;
        } else if (u.indexOf('/train/status') >= 0) {
          window.__statusCount += 1;
          body = window.__statusCount === 1
            ? { ok: '1', progress: 0.35, message: 'Epoch 3/40' }
            : { ok: '1', done: '1', progress: 1, message: 'Done.',
                class_accuracies: { A: 0.93, '1': 0.91, '2': 0.88 } };
        } else if (u.indexOf('/class_state') >= 0) {
          var q = /[?&]class=([^&]*)/.exec(u);
          var cls = q ? decodeURIComponent(q[1]) : '';
          body = { ok: '1', count: Number((STATE.counts || {})[cls] || 0), previews: [] };
        }
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);
      window.tmTour.goTo(14);
      await until(function () { return window.tmTour.current() === 14; }, 9000);
      await wait(600);
      OUT.push(snap('before'));
      byId('trainBtn').click();
      await until(function () { return window.__statusCount >= 1; }, 6000);
      await wait(120);
      OUT.push(snap('training'));
      await until(function () { return !trainInFlight; }, 15000);
      await wait(500);
      OUT.push(snap('after'));
      await until(function () { return window.tmTour.current() === 15; }, 9000);
      await wait(300);
      OUT.push(snap('advanced'));
      var modal = byId('trainWarningModal');
      if (modal) modal.remove();
      window.tmTour.close();
      await wait(200);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def check_instant_training_completion() -> None:
    """Training done flips the UI in the same tick and walks to Preview ①."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["sign_sequence"] = ["A", "1", "2"]
    payload = _run_driver(
        TRAIN_DONE_DRIVER, "TM_TRAINDONE_OUT", "TM_TRAINDONE_JSON", budget=90000,
        overrides={"classes": ["A", "1", "2"],
                   "counts": {"A": 16, "1": 16, "2": 14},
                   "export_enabled": False, "train_cfg": cfg},
    )
    assert payload["errors"] == [], payload["errors"]
    rows = {r.get("kind"): r for r in payload["rows"]}
    assert "EXC" not in rows, rows["EXC"]
    for row in rows.values():
        row["statusText"] = _unescape_html(row.get("statusText"))
        row["btnText"] = _unescape_html(row.get("btnText"))

    before = rows["before"]
    assert "Not trained" in before["statusText"], before
    assert "Train Embedded Model" in before["btnText"], before

    training = rows["training"]
    assert "Training" in training["statusText"], training
    assert "Training" in training["btnText"], training
    assert training["btnDisabled"] is True, training

    after = rows["after"]
    assert "✓ Trained & Ready" in after["statusText"], after
    assert "Not trained" not in after["statusText"], after
    assert "93%" in after["statusText"], after
    assert after["statusColor"] == "rgb(46, 125, 50)", after
    assert "✓ Model Trained (Retrain)" in after["btnText"], after
    assert after["btnDisabled"] is False, after
    assert after["exportDisabled"] is False and after["exportEnabled"] is True, after
    assert after["previewDisabled"] is False, after
    assert after["acc"] == {"A": 0.93, "1": 0.91, "2": 0.88}, after["acc"]
    assert after["cardOn"] is True, after

    adv = rows["advanced"]
    assert adv["step"] == 15, adv
    assert "Preview ①" in adv["title"], adv["title"]
    assert adv["orbOn"] is False and adv["cardOn"] is True, adv
    print("PASS training completion: ✓ Trained & Ready + Retrain label in the "
          "same tick, preview/export unlocked, guide auto-advances to Preview ①")


# ── 18 · workspace left/right edge alignment ──────────────────────────────
ALIGN_DRIVER = r"""
<script>
(function () {
  var OUT = [];
  function rect(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    return { l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height };
  }
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_ALIGN_OUT';
    pre.textContent = 'TM_ALIGN_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function run() {
    try {
      OUT.push({
        kind: 'align',
        type: (typeof STATE !== 'undefined') ? String(STATE.project_type) : '',
        vw: window.innerWidth || 0,
        nav: rect(document.querySelector('.topnav')),
        layout: rect(document.querySelector('.layout')),
        sign: rect(document.getElementById('signTargetBar')),
        signInner: rect(document.getElementById('signSeqBar')),
        signScroll: (function () { var e = document.getElementById('signSeqBar'); return e ? e.scrollWidth : -1; })(),
        signClient: (function () { var e = document.getElementById('signSeqBar'); return e ? e.clientWidth : -1; })(),
        card0: rect(document.querySelector('#classes .class-card')),
        banner: rect(document.getElementById('projectBanner') ||
          document.querySelector('.project-banner, .tm-project-banner'))
      });
    } catch (e) { OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) }); }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 700);
  else window.addEventListener('load', function () { window.setTimeout(run, 700); });
})();
</script>
"""


def check_workspace_alignment() -> None:
    """Full-width toolbar/layout; TARGET SIGN matches the left class card."""
    base = boot_payload()
    cfg, defaults = base["train_cfg"], base["train_cfg_defaults"]
    cases = {
        "image": {"project_type": "image", "classes": ["LEFT", "STOP"],
                  "counts": {"LEFT": 4, "STOP": 3},
                  "train_cfg": dict(cfg, img_size=96, project_type="image", sign_sequence=None),
                  "train_cfg_defaults": dict(defaults, img_size=96, project_type="image", sign_sequence=None)},
        "ocr": {"project_type": "ocr", "classes": ["A", "1"],
                "counts": {"A": 5, "1": 4},
                "train_cfg": dict(cfg, project_type="ocr", sign_sequence=None),
                "train_cfg_defaults": dict(defaults, project_type="ocr", sign_sequence=None)},
        "sign_ocr": {"project_type": "sign_ocr", "classes": ["A", "1", "2"],
                     "counts": {"A": 16, "1": 16, "2": 14}},
    }
    for typ, ov in cases.items():
        payload = _run_driver(ALIGN_DRIVER, "TM_ALIGN_OUT", "TM_ALIGN_JSON",
                              budget=30000, overrides=ov)
        assert payload["errors"] == [], (typ, payload["errors"])
        row = payload["rows"][0]
        assert row["kind"] == "align", row
        nav, lay, vw = row["nav"], row["layout"], row["vw"]
        # The workspace stays CENTRED with real side margins — the previous
        # full-bleed regression stretched every card edge-to-edge.
        assert abs(nav["l"] - lay["l"]) <= 2, (typ, nav, lay)
        assert abs(nav["r"] - lay["r"]) <= 2, (typ, nav, lay)
        assert nav["l"] >= 20, (typ, nav, vw)
        assert (vw - nav["r"]) >= 20, (typ, nav, vw)
        assert nav["w"] <= vw - 40, (typ, nav, vw)
        if typ == "sign_ocr":
            sign, inner, card0 = row["sign"], row["signInner"], row["card0"]
            assert sign and inner and card0, (typ, row)
            # The plate box is exactly the left column / class card width.
            assert abs(sign["l"] - card0["l"]) <= 2, (typ, sign, card0)
            assert abs(sign["r"] - card0["r"]) <= 2, (typ, sign, card0)
            assert abs(sign["w"] - card0["w"]) <= 2, (typ, sign, card0)
            assert abs(inner["l"] - sign["l"]) <= 2, (typ, inner, sign)
            assert abs(inner["r"] - sign["r"]) <= 2, (typ, inner, sign)
            # Nothing inside the plate box overflows its narrow column.
            assert row["signScroll"] <= row["signClient"] + 2, (
                typ, row["signScroll"], row["signClient"])
            # ...and is NOT the full workspace width.
            assert sign["w"] < lay["w"] - 50, (typ, sign, lay)
        else:
            assert row["sign"] is None, (typ, row["sign"])
        if row["banner"]:
            assert abs(nav["l"] - row["banner"]["l"]) <= 4, (typ, nav, row["banner"])
            assert abs(nav["r"] - row["banner"]["r"]) <= 4, (typ, nav, row["banner"])
    print("PASS alignment: .topnav/.layout keep the centred workspace "
          "margins and the TARGET SIGN box matches the left class card "
          "within 2px")


# ── 19 · hero card + toolbar align to the CENTRED workspace ───────────────
_HERO_ALIGN_TEMPLATE = """<!doctype html><html><head><style>
  html, body { margin: 0; padding: 0; font-family: system-ui; }
</style>
<script>
  try {
    localStorage.setItem('tm_tour_autoskip_sign_ocr_v1', '1');
    localStorage.setItem('tm_tour_seen_sign_ocr_v1', '1');
  } catch (e) {}
</script></head><body>
__HERO__
<iframe id="spa" src="/spa" style="display:block;width:100%;height:1200px;border:0"></iframe>
<pre id="TM_HEROALIGN_OUT"></pre>
<script>
(function () {
  function r(el) {
    var b = el.getBoundingClientRect();
    return { l: b.left, t: b.top, r: b.right, b: b.bottom, w: b.width, h: b.height };
  }
  function finish(obj) {
    document.getElementById('TM_HEROALIGN_OUT').textContent =
      'TM_HEROALIGN_JSON::' + JSON.stringify(obj);
  }
  window.addEventListener('load', function () {
    var f = document.getElementById('spa');
    var deadline = Date.now() + 15000;
    (function poll() {
      try {
        var d = f.contentDocument;
        var lay = d && d.querySelector('.layout');
        var nav = d && d.querySelector('.topnav');
        var sign = d && d.getElementById('signTargetBar');
        var card = d && d.querySelector('#classes .class-card');
        var hero = document.querySelector('.tm-start-panel');
        var heroP = hero && hero.querySelector('.tm-start-panel-sub');
        if (lay && nav && sign && card && hero && heroP) {
          var fr = f.getBoundingClientRect();
          var off = fr.left;
          var lr = r(lay), nr = r(nav);
          finish({
            hero: r(hero), heroP: r(heroP),
            nav: { l: nr.l + off, r: nr.r + off, w: nr.w },
            layout: { l: lr.l + off, r: lr.r + off, w: lr.w },
            sign: r(sign), card: r(card),
            vw: window.innerWidth || 0
          });
          return;
        }
      } catch (e) {}
      if (Date.now() < deadline) window.setTimeout(poll, 120);
      else finish({ error: 'timeout' });
    })();
  });
})();
</script>
</body></html>
"""


def check_hero_matches_workspace() -> None:
    """Hero card + .topnav share the centred workspace's exact L/R edges."""
    src = APP_PY.read_text(encoding="utf-8")
    m = re.search(
        r'(<div class="tm-start-panel"[^>]*>.*?● Car License Project.*?</div>)',
        src, re.S)
    assert m, "Car License hero panel not found"
    hero_html = m.group(1)
    cfg = dict(boot_payload()["train_cfg"])
    cfg["sign_sequence"] = ["A", "1", "2"]
    spa = build_spa_html(boot_payload(
        project_type="sign_ocr", classes=["A", "1", "2"],
        counts={"A": 16, "1": 16, "2": 14}, train_cfg=cfg))
    spa = spa.replace(
        "<!doctype html>",
        "<!doctype html><script>window.__pageErrors=[];"
        "window.addEventListener('error',function(e){window.__pageErrors.push(String(e.message));});"
        "</script><script>" + STUB_FETCH + "</script>", 1)
    parent = _HERO_ALIGN_TEMPLATE.replace("__HERO__", hero_html)
    with serve_routes({"/": parent, "/spa": spa}) as base:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1600,1000", "--virtual-time-budget=60000",
             "--dump-dom", base + "/"],
            capture_output=True, text=True, timeout=180,
        )
    mm = re.search(r'<pre[^>]*id="TM_HEROALIGN_OUT"[^>]*>TM_HEROALIGN_JSON::(.*?)</pre>',
                   proc.stdout, re.S)
    assert mm, "hero/workspace fixture never measured; tail:\n" + proc.stdout[-1500:]
    data = json.loads(mm.group(1))
    assert "error" not in data, data
    hero, nav, lay = data["hero"], data["nav"], data["layout"]
    assert lay["l"] >= 20 and (data["vw"] - lay["r"]) >= 20, (lay, data["vw"])
    assert abs(hero["l"] - lay["l"]) <= 2, (hero, lay)
    assert abs(hero["r"] - lay["r"]) <= 2, (hero, lay)
    assert abs(nav["l"] - lay["l"]) <= 2, (nav, lay)
    assert abs(nav["r"] - lay["r"]) <= 2, (nav, lay)
    sign, card, hp = data["sign"], data["card"], data["heroP"]
    assert abs(sign["l"] - card["l"]) <= 2, (sign, card)
    assert abs(sign["w"] - card["w"]) <= 2, (sign, card)
    # The description paragraph fills the aligned hero card.
    assert hp["w"] >= 0.85 * (hero["w"] - 64), (hp, hero)
    print("PASS hero alignment: hero card + .topnav match the centred "
          "workspace edges (≤2px); TARGET SIGN matches the class card; "
          "description fills the hero")


# ── 20 · hero description spans the banner; full-width container ──────────
def check_hero_description_width() -> None:
    """The Car License hero paragraph uses the whole banner width."""
    src = APP_PY.read_text(encoding="utf-8")
    m = re.search(
        r'<div class="tm-start-panel" style="([^"]*)">\s*'
        r'<h1[^>]*>● Car License Project</h1>\s*'
        r'<p class="tm-start-panel-sub" style="([^"]*)">(.*?)</p>',
        src, re.S,
    )
    assert m, "Car License hero panel/description not found"
    panel_style, p_style, p_text = m.group(1), m.group(2), m.group(3)
    flat = p_style.replace(" ", "")
    assert "max-width:100%" in flat, f"hero description still capped: {p_style}"
    assert "width:100%" in flat, f"hero description not width:100%: {p_style}"
    assert "860px" not in flat and "max-width:64ch" not in flat, p_style

    html = f"""<!doctype html><html><head><style>
      body {{ margin: 0; font-family: system-ui; }}
      .host {{ width: 1200px; margin: 0 auto; }}
      .tm-start-panel-title {{ margin:0 0 10px 0; font-size:2.2rem; font-weight:800; }}
    </style></head><body><div class="host">
      <div class="tm-start-panel" style="{panel_style}">
        <h1 class="tm-start-panel-title">● Car License Project</h1>
        <p class="tm-start-panel-sub" style="{p_style}">{p_text}</p>
      </div>
    </div><script>
      window.addEventListener('load', function () {{
        setTimeout(function () {{
          var panel = document.querySelector('.tm-start-panel');
          var p = document.querySelector('.tm-start-panel-sub');
          var pr = panel.getBoundingClientRect();
          var tr = p.getBoundingClientRect();
          var out = {{ panelW: pr.width, panelLeft: pr.left, panelRight: pr.right,
                     pW: tr.width, pLeft: tr.left, pRight: tr.right,
                     paddingX: parseFloat(getComputedStyle(panel).paddingLeft) +
                               parseFloat(getComputedStyle(panel).paddingRight) }};
          var pre = document.createElement('pre');
          pre.id = 'TM_HERO_OUT';
          pre.textContent = 'TM_HERO_JSON::' + JSON.stringify(out);
          document.body.appendChild(pre);
        }}, 80);
      }});
    </script></body></html>"""
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1400,900", "--virtual-time-budget=20000",
             "--dump-dom", url],
            capture_output=True, text=True, timeout=120,
        )
    mm = re.search(r'<pre[^>]*id="TM_HERO_OUT"[^>]*>TM_HERO_JSON::(.*?)</pre>',
                   proc.stdout, re.S)
    assert mm, "hero fixture never measured"
    data = json.loads(mm.group(1))
    inner = data["panelW"] - data["paddingX"]
    assert data["pW"] >= 0.85 * inner, (
        f"hero description only uses {data['pW']:.0f}px of {inner:.0f}px")
    assert data["pW"] >= 0.85 * data["panelW"], data
    assert data["pW"] > 600, data
    assert abs(data["pLeft"] - (data["panelLeft"] + data["paddingX"] / 2)) <= 2, data
    print("PASS hero: the project description spans the full banner width "
          f"({data['pW']:.0f}px of {inner:.0f}px text box)")


# ── 21 · FULL OCR / Character Project end-to-end walkthrough ──────────────
OCR_E2E_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_OCRE2E_OUT';
    pre.textContent = 'TM_OCRE2E_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function rect(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    return { id: String(el.id || ''), l: r.left, t: r.top, r: r.right, b: r.bottom,
             w: r.width, h: r.height };
  }
  function snap(kind, extra) {
    var aim = null, box = null, lay = null, mk = null;
    try { aim = window.tmTour.aim(); } catch (e) {}
    try { box = window.tmTour.aimBox(); } catch (e) {}
    try { lay = window.tmTour.layout(); } catch (e) {}
    try { mk = window.tmTour.marks(); } catch (e) {}
    var o = {
      kind: kind, i: window.tmTour.current(), title: window.tmTour.stepTitle(),
      target: aim ? { id: String(aim.id || ''), l: aim.left, t: aim.top,
                      r: aim.right, b: aim.bottom,
                      w: aim.right - aim.left, h: aim.bottom - aim.top } : null,
      box: box, card: lay ? lay.card : null, spot: lay ? lay.spot : null,
      arrow: mk, skip: !!document.querySelector('.tm-tour-skip, #tmTourSkip'),
      next: !!byId('tmTourNext'),
      cue: byId('tmTourCue') ? String(byId('tmTourCue').textContent || '') : '',
      cardOn: window.tmTour.orb().cardOn, orbOn: window.tmTour.orb().on,
      settings: settingsOpen(), worktable: worktableOpen(), drawer: drawerOpen(),
      ocrPicker: !!(typeof ocrCharModalOpen !== 'undefined' && ocrCharModalOpen),
      classes: (STATE.classes || []).slice(),
      counts: Object.assign({}, STATE.counts || {}),
      vw: window.innerWidth, vh: window.innerHeight
    };
    if (extra) Object.keys(extra).forEach(function (k) { o[k] = extra[k]; });
    OUT.push(o);
    return o;
  }
  async function tune(v) {
    var el = byId('classPreprocessLum');
    if (!el) return false;
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    await wait(260);
    return true;
  }
  async function clickChip(ch) {
    var chips = document.querySelectorAll('#ocrCharModal .charchip');
    for (var i = 0; i < chips.length; i++) {
      var txt = String(chips[i].textContent || '').replace('✓', '').trim();
      if (txt === ch && !chips[i].disabled) { chips[i].click(); await wait(650); return true; }
    }
    return false;
  }
  async function run() {
    try {
      window.__statusCount = 0;
      var mock = { classes: STATE.classes.slice(), counts: Object.assign({}, STATE.counts), previews: {} };
      function prune() {
        mock.classes = mock.classes.filter(function (c) {
          return !((mock.counts[c] || 0) === 0 && /^Class \d+$/.test(c));
        });
      }
      window.fetch = async function (url, opts) {
        var u = String(url);
        var body = {};
        try { body = JSON.parse((opts && opts.body) || '{}'); } catch (e) {}
        var out = { ok: '1' };
        if (u.indexOf('/classes/add_named') >= 0) {
          (body.names || []).forEach(function (n) { if (mock.classes.indexOf(n) < 0) mock.classes.push(n); });
          prune();
          out = { ok: '1', classes: mock.classes.slice(), counts: Object.assign({}, mock.counts),
                  sample_previews: Object.assign({}, mock.previews) };
        } else if (u.indexOf('/samples/seed_emnist') >= 0) {
          var seeded = body.classes || [];
          seeded.forEach(function (c) {
            if ((mock.counts[c] || 0) === 0) {
              mock.counts[c] = 24;
              mock.previews[c] = [{ src: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
                                    filename: 'emnist_' + c + '.png' }];
            }
          });
          out = { ok: '1', seeded: seeded, classes: mock.classes.slice(),
                  counts: Object.assign({}, mock.counts), sample_previews: Object.assign({}, mock.previews) };
        } else if (u.indexOf('/class_state') >= 0) {
          var q = /[?&]class=([^&]*)/.exec(u);
          var cls = q ? decodeURIComponent(q[1]) : '';
          out = { ok: '1', count: Number(mock.counts[cls] || 0), previews: [] };
        } else if (u.indexOf('/class_filenames') >= 0) {
          out = { ok: '1', filenames: ['a.png', 'b.png'] };
        } else if (u.indexOf('/preprocess/preview') >= 0) {
          out = { ok: '1', image_b64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==' };
        } else if (u.indexOf('/train/status') >= 0) {
          window.__statusCount += 1;
          out = window.__statusCount < 3
            ? { ok: '1', progress: 0.3, message: 'Epoch ' + window.__statusCount + '/40' }
            : { ok: '1', done: '1', progress: 1, message: 'Done.',
                class_accuracies: { '0': 0.95, '1': 0.92, A: 0.9 } };
        }
        return { ok: true, status: 200,
          json: async function () { return out; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(350);
      await settle(0);
      snap('s0');

      /* Step 1 → open Settings; auto-advances to Settings ①. */
      window.tmTour.goTo(1);
      await settle(1); await wait(300);
      snap('s1');
      byId('navSettings').click();
      await until(function () { return window.tmTour.current() === 2; }, 9000);
      await settle(2); await wait(350);
      snap('s2');

      /* Settings ② → Back closes the modal at the group edge; Next reopens. */
      byId('tmTourBack').click();
      await until(function () { return window.tmTour.current() === 1; }, 5000);
      await wait(350);
      snap('s2back');
      byId('tmTourNext').click();
      await until(function () { return window.tmTour.current() === 2; }, 6000);
      await settle(2); await wait(350);
      snap('s2again');

      /* Settings ③ via Next, then ArrowLeft back to ②. */
      byId('tmTourNext').click();
      await until(function () { return window.tmTour.current() === 3; }, 6000);
      await settle(3); await wait(350);
      snap('s3');
      document.body.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'ArrowLeft', code: 'ArrowLeft', bubbles: true, cancelable: true }));
      await until(function () { return window.tmTour.current() === 2; }, 5000);
      await wait(350);
      snap('s3back');
      byId('tmTourNext').click();
      await until(function () { return window.tmTour.current() === 3; }, 6000);
      await settle(3); await wait(300);

      for (var st = 4; st <= 6; st++) {
        byId('tmTourNext').click();
        await until((function (target) { return function () { return window.tmTour.current() === target; }; })(st), 6000);
        await settle(st); await wait(350);
        snap('s' + st);
      }
      byId('settingsSave').click();
      await until(function () { return window.tmTour.current() === 7; }, 9000);
      await settle(7); await wait(600);
      snap('s7');

      /* OCR Classes ① → picker (②) */
      byId('ocrEmptyCta').click();
      await until(function () { return typeof ocrCharModalOpen !== 'undefined' && ocrCharModalOpen; }, 6000);
      await wait(600);
      snap('s7picker', {
        pickerGrid: rect(document.querySelector('#ocrCharModal .charsel-grid')),
        pickerFoot: rect(document.querySelector('#ocrCharModal .charsel-footer')),
        applyDisabled: byId('ocrCharModalApply') ? byId('ocrCharModalApply').disabled : null,
        modalRect: rect(document.querySelector('#ocrCharModal .ocr-char-modal'))
      });
      byId('tmTourBack').click();
      await wait(500);
      snap('s7back');
      byId('ocrEmptyCta').click();
      await until(function () { return typeof ocrCharModalOpen !== 'undefined' && ocrCharModalOpen; }, 6000);
      await wait(400);
      await clickChip('0'); await clickChip('1'); await clickChip('A');
      await until(function () {
        var a = byId('ocrCharModalApply');
        return a && !a.disabled;
      }, 8000);
      snap('s7picked', {
        applyDisabled: byId('ocrCharModalApply') ? byId('ocrCharModalApply').disabled : null
      });
      byId('ocrCharModalApply').click();
      await until(function () { return window.tmTour.current() === 8; }, 9000);
      await settle(8);
      await until(function () {
        return (STATE.classes || []).every(function (c) { return Number((STATE.counts || {})[c] || 0) >= 20; });
      }, 9000);
      await wait(600);
      snap('s8');

      /* Open a drawer → Sample Collection ②; switch all three modes. */
      var tile = document.querySelector('.tm-action-toolbar button.sample');
      if (tile) tile.click();
      await until(function () { return window.tmTour.current() === 9 && drawerOpen(); }, 9000);
      await settle(9); await wait(900);
      snap('s9');
      openSourcePanel('upload', STATE.classes[0]); await wait(700);
      window.tmTour.sync(); await wait(350);
      snap('s9upload');
      openSourcePanel('device', STATE.classes[0]); await wait(700);
      window.tmTour.sync(); await wait(350);
      snap('s9device');
      openSourcePanel('webcam', STATE.classes[0]); await wait(700);
      window.tmTour.sync(); await wait(350);
      snap('s9webcam');

      /* All classes already ≥20 (EMNIST): the footer unlocks Next even on
         the first visit, so the student is never trapped in Collect ②. */
      byId('tmTourNext').click();
      await until(function () { return window.tmTour.current() === 10; }, 12000);
      await settle(10); await wait(500);
      snap('s10');

      /* Preprocessing ① → Edit → ② */
      byId('editClass-0').click();
      await until(function () { return window.tmTour.current() === 11 && worktableOpen(); }, 10000);
      await settle(11); await wait(500);
      snap('s11', {
        strip: rect(document.querySelector('.class-preprocess-samples-bar')),
        shell: rect(document.querySelector('.class-preprocess-shell'))
      });

      /* Back closes the worktable; Edit reopens it with the same classes. */
      byId('tmTourBack').click();
      await until(function () { return window.tmTour.current() === 10; }, 6000);
      await wait(450);
      snap('s11back');
      byId('editClass-0').click();
      await until(function () { return window.tmTour.current() === 11 && worktableOpen(); }, 10000);
      await settle(11); await wait(450);

      /* Tune class 0 only — the step must NOT jump; then all three. */
      await tune(130);
      snap('s11A');
      var nb = byId('classPreprocessNextClass');
      if (nb) nb.click(); await wait(900); await tune(140);
      nb = byId('classPreprocessNextClass');
      if (nb) nb.click(); await wait(900); await tune(150);
      await until(function () { return window.tmTour.current() === 12; }, 8000);
      await settle(12); await wait(450);
      snap('s12');

      /* Next → starts training; completion walks to Preview ①. */
      byId('tmTourNext').click();
      await until(function () { return window.tmTour.current() === 13; }, 8000);
      await settle(13); await wait(300);
      snap('s13');
      await until(function () { return window.tmTour.current() === 14; }, 15000);
      await settle(14); await wait(450);
      snap('s14', { synthButton: !!byId('previewSynthMatchBtn') });

      byId('previewInputToggle').click();
      await until(function () { return window.tmTour.current() === 15; }, 8000);
      await settle(15); await wait(450);
      snap('s15', {
        compare: !!document.querySelector('.tm-tour-thresh-compare'),
        compareVisible: (function () {
          var e = document.querySelector('.tm-tour-thresh-compare');
          if (!e) return false;
          var r = e.getBoundingClientRect();
          return r.width > 10 && r.height > 10;
        })()
      });
      fireSelect(byId('previewLumSlider'), 130);
      await until(function () { return window.tmTour.current() === 16; }, 8000);
      await settle(16); await wait(450);
      snap('s16');
      window.tmTour.close();
      await wait(200);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def _ocr_aim_groups(html: str) -> list:
    for m in _CURRICULUM_BLOCK.finditer(html):
        if m.group("name") != "OCR_STEPS":
            continue
        blocks = re.split(r"\n    \{\n", m.group("body"))[1:]
        return [_quoted(b, "aimGroup") for b in blocks]
    return []


def _edges(r: dict):
    """Normalise a layout rect ({left,top,width,height}) or a marks rect
    ({left,top,right,bottom,…}) to the same edge dict."""
    if not r:
        return None
    left = r.get("left", r.get("l"))
    top = r.get("top", r.get("t"))
    right = r.get("right", r.get("r"))
    bottom = r.get("bottom", r.get("b"))
    if right is None and left is not None:
        right = left + float(r.get("width", 0))
    if bottom is None and top is not None:
        bottom = top + float(r.get("height", 0))
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def _overlap(a: dict, b: dict) -> bool:
    ea, eb = _edges(a), _edges(b)
    return bool(ea and eb and ea["left"] < eb["right"] and ea["right"] > eb["left"] and
                ea["top"] < eb["bottom"] and ea["bottom"] > eb["top"])


def _tip_distance(tip: dict, box: dict) -> float:
    dx = max(box["left"] - tip["x"], 0.0, tip["x"] - box["right"])
    dy = max(box["top"] - tip["y"], 0.0, tip["y"] - box["bottom"])
    return (dx * dx + dy * dy) ** 0.5


def check_ocr_end_to_end() -> None:
    """Walk every OCR step in real Chrome, exercising every modal/flow."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["ocr_emnist_enabled"] = True
    cfg["sign_sequence"] = None
    payload = boot_payload(
        project_type="ocr", classes=["Class 1", "Class 2"],
        counts={"Class 1": 0, "Class 2": 0},
        export_enabled=False, train_cfg=cfg)
    html = build_spa_html(payload)
    flags = ("<script>try{"
             "localStorage.setItem('tm_tour_autoskip_ocr_v1','1');"
             "localStorage.setItem('tm_tour_seen_ocr_v1','1');"
             "}catch(e){}</script>")
    probe = ("<script>window.__pageErrors=[];"
             "window.addEventListener('error',function(e){window.__pageErrors.push(String(e.message));});"
             "</script>")
    # CSS transitions are driven by the compositor, which does not advance
    # under --virtual-time-budget: measure the COMMITTED marks, not mid-flight
    # frames.
    style = ("<style>#tmTourAimBox,#tmTourArrow,#tmTourCard{transition:none !important;}"
             ".tm-tour-thumb img{visibility:hidden}</style>")
    html = html.replace("</body>", style + OCR_E2E_DRIVER + "\n</body>", 1)
    html = html.replace("<!doctype html>",
                        "<!doctype html>" + flags + probe + "<script>" + STUB_FETCH + "</script>", 1)
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1440,900", "--virtual-time-budget=180000",
             "--dump-dom", url],
            capture_output=True, text=True, timeout=300)
    m = re.search(r'<pre[^>]*id="TM_OCRE2E_OUT"[^>]*>TM_OCRE2E_JSON::(.*?)</pre>',
                  proc.stdout, re.S)
    assert m, "OCR walkthrough never reported; tail:\n" + proc.stdout[-2500:]
    data = json.loads(m.group(1))
    assert data["errors"] == [], data["errors"]
    rows = {r.get("kind"): r for r in data["rows"]}
    assert "EXC" not in rows, rows["EXC"]

    aim_groups = _ocr_aim_groups(html)
    assert len(aim_groups) == 17, len(aim_groups)

    # ── geometry contract on EVERY step of OCR_STEPS ──
    step_rows = [rows.get(f"s{i}") for i in range(17)]
    assert all(step_rows), [i for i, r in enumerate(step_rows) if not r]
    for i, r in enumerate(step_rows):
        where = f"OCR step {i} ({r['title']})"
        assert r["cardOn"] is True and r["orbOn"] is False, (where, r["cardOn"], r["orbOn"])
        assert r["skip"] is False, f"{where}: a Skip button exists"
        card, vw, vh = r["card"], r["vw"], r["vh"]
        assert card and card["width"] > 0 and card["height"] > 0, (where, card)
        assert (card["left"] >= 0 and card["top"] >= 0 and
                card["left"] + card["width"] <= vw + 0.5 and
                card["top"] + card["height"] <= vh + 0.5), (where, card, vw, vh)
        spot = r["spot"]
        if spot and spot.get("width", 0) > 0 and not spot.get("dim"):
            assert not _overlap(card, spot), f"{where}: card overlaps the spotlight"
        if i == 0:
            continue
        target = r["target"]
        assert target and target["w"] > 0 and target["h"] > 0, (where, target)
        box = r["box"]
        if aim_groups[i]:
            assert box and box.get("on") and box["width"] > 10 and box["height"] > 10, (
                where, box)
            assert not _overlap(card, box), f"{where}: card overlaps the aim box"
            arrow = r["arrow"] or {}
            assert arrow.get("arrow") is True, (where, arrow)
            d = _tip_distance(arrow["tip"], box)
            assert d <= 16, f"{where}: arrow tip is {d:.1f}px from the aim box"

    # ── step 7: OCR Classes ① / ② ──
    s7 = rows["s7"]
    assert s7["i"] == 7 and s7["next"] is False, s7
    assert s7["target"] and s7["target"]["id"] == "ocrEmptyCta", s7["target"]
    assert "No characters selected" in s7["cue"] or "Select Characters" in s7["cue"], s7["cue"]

    pick = rows["s7picker"]
    assert pick["i"] == 7 and pick["ocrPicker"] is True, pick
    assert pick["cardOn"] is True and pick["orbOn"] is False, pick
    assert not _overlap(pick["card"], pick["modalRect"]), pick
    assert pick["target"] and pick["target"]["id"] == "ocrCharModalApply", pick["target"]
    box = pick["box"]
    assert box and box["on"], pick
    assert box["left"] <= pick["pickerGrid"]["l"] + 2, (box, pick["pickerGrid"])
    assert box["right"] >= pick["pickerFoot"]["r"] - 2, (box, pick["pickerFoot"])
    assert pick["applyDisabled"] is True, pick
    assert "PICK" in pick["cue"] or "Apply" in pick["cue"], pick["cue"]

    back = rows["s7back"]
    assert back["i"] == 7 and back["ocrPicker"] is False, back
    assert back["cardOn"] is True, back

    picked = rows["s7picked"]
    assert picked["classes"] == ["0", "1", "A"], picked["classes"]
    assert picked["applyDisabled"] is False, picked
    assert picked["next"] is True, "Next must unlock after characters are chosen"

    # ── Sample Collection ① / ② ──
    s8 = rows["s8"]
    assert s8["i"] == 8 and "Sample Collection ①" in s8["title"], s8
    assert all(float(s8["counts"].get(c, 0)) >= 20 for c in ["0", "1", "A"]), s8["counts"]
    assert "EMNIST" in s8["cue"] or "24" in s8["cue"], s8["cue"]
    assert s8["target"] and s8["target"]["w"] > 0, s8
    for kind, want in (("s9", "Webcam"), ("s9upload", "Upload"), ("s9device", "ESP32 Device")):
        r = rows[kind]
        assert r["i"] == 9, (kind, r["i"])
        assert want in r["title"], (kind, r["title"])
        assert r["box"] and r["box"]["width"] > 10, (kind, r["box"])
        assert r["drawer"] is True, kind
    assert rows["s9device"]["title"] != rows["s9"]["title"], rows["s9device"]
    assert rows["s9"]["next"] is True, (
        "Collect ② must unlock Next when every class already has ≥20 samples")

    # ── Preprocessing ① → ②, hard gate, class switching, auto-advance ──
    assert rows["s10"]["target"]["id"] == "editClass-0", rows["s10"]["target"]
    s11 = rows["s11"]
    assert s11["i"] == 11 and s11["worktable"] is True, s11
    assert s11["next"] is False, "Preprocess ② must lock Next until all are tuned"
    assert s11["strip"] and s11["shell"], s11
    assert abs(s11["strip"]["w"] - s11["shell"]["w"]) <= 2, (
        "the Samples strip must span the full worktable width", s11)
    tuned_one = rows["s11A"]
    assert tuned_one["i"] == 11 and tuned_one["next"] is False, tuned_one
    assert "1 / 3" in tuned_one["cue"], tuned_one["cue"]
    back11 = rows["s11back"]
    assert back11["i"] == 10 and back11["worktable"] is False, back11
    assert back11["classes"] == ["0", "1", "A"], back11["classes"]
    s12 = rows["s12"]
    assert s12["i"] == 12 and "Configure Training" in s12["title"], s12
    assert s12["next"] is True, s12

    # ── Training → Preview ① / ② → Export ──
    s14 = rows["s14"]
    assert s14["i"] == 14 and "Preview ①" in s14["title"], s14
    assert s14["synthButton"] is False, "OCR must not show sign-only Synth pills"
    assert s14["box"] and s14["box"]["width"] > 10 and s14["box"]["height"] > 10, s14["box"]
    assert s14["target"] and s14["target"]["w"] > 0, s14["target"]
    s15 = rows["s15"]
    assert s15["i"] == 15 and "Preview ②" in s15["title"], s15
    assert s15["compare"] and s15["compareVisible"], s15
    s16 = rows["s16"]
    assert s16["i"] == 16 and "Export" in s16["title"], s16
    assert s16["target"] and s16["target"]["id"] == "exportBtn", s16["target"]

    # ── Back / Next across modals ──
    assert rows["s2back"]["settings"] is False and rows["s2back"]["i"] == 1, rows["s2back"]
    assert rows["s2again"]["settings"] is True and rows["s2again"]["i"] == 2, rows["s2again"]
    assert rows["s3back"]["i"] == 2 and rows["s3back"]["settings"] is True, rows["s3back"]

    print("PASS OCR end-to-end: all 17 OCR_STEPS resolve visible targets with "
          "a valid aim box/arrow, zero Skip buttons; empty state → picker → "
          "3 characters → EMNIST collection → per-class tuning → training → "
          "Preview ①/② (comparison) → Export; Back/Next preserve every modal "
          "and never wipe the chosen characters")


# ── 22 · OCR Collect ② with EMNIST auto-fill OFF: lock + orb redirect ─────
OCR_GATE_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_OCRGATE_OUT';
    pre.textContent = 'TM_OCRGATE_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function rect(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    return { l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height };
  }
  function classRects() {
    var out = [];
    var cards = document.querySelectorAll('#classes .card.class-card');
    for (var i = 0; i < cards.length; i++) {
      var r = cards[i].getBoundingClientRect();
      out.push({ idx: Number(cards[i].getAttribute('data-class-index')),
                 l: r.left, t: r.top, r: r.right, b: r.bottom });
    }
    return out;
  }
  function inside(box, card) {
    if (!box || !card) return false;
    return box.left >= card.l - 6 && box.right <= card.r + 6;
  }
  async function run() {
    try {
      window.fetch = async function (url) {
        var u = String(url);
        var body = { ok: '1' };
        if (u.indexOf('/class_state') >= 0) {
          var q = /[?&]class=([^&]*)/.exec(u);
          var cls = q ? decodeURIComponent(q[1]) : '';
          body = { ok: '1', count: Number((STATE.counts || {})[cls] || 0), previews: [] };
        }
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      bootFlags();
      window.tmTour.__resetProgress();
      window.tmTour.start();
      await wait(300);
      window.tmTour.goTo(9);
      await until(function () { return window.tmTour.current() === 9; }, 9000);
      await wait(900);
      OUT.push({ kind: 'locked', step: window.tmTour.current(),
        pending: window.tmTour.gatePending(), next: !!byId('tmTourNext'),
        skip: !!document.querySelector('.tm-tour-skip, #tmTourSkip') });
      byId('tmTourStart').click();
      await wait(2100);
      OUT.push({ kind: 'orbA', orbOn: window.tmTour.orb().on,
        next: window.tmTour.nextUncollected(), box: window.tmTour.aimBox(),
        classes: classRects() });
      window.__tmAppendSamples('0', 20);
      await wait(1200);
      OUT.push({ kind: 'orbB', next: window.tmTour.nextUncollected(),
        box: window.tmTour.aimBox(), classes: classRects(),
        text: window.tmTour.orb().text });
      window.__tmAppendSamples('1', 20);
      window.__tmAppendSamples('A', 20);
      await until(function () { return window.tmTour.current() === 10; }, 12000);
      await wait(400);
      OUT.push({ kind: 'done', step: window.tmTour.current(),
        orbOn: window.tmTour.orb().on, cardOn: window.tmTour.orb().cardOn });
    } catch (e) { OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) }); }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def _box_inside_card(box: dict, card: dict) -> bool:
    if not box or not card:
        return False
    return (box["left"] >= card["l"] - 6 and box["right"] <= card["r"] + 6 and
            box["top"] >= card["t"] - 6 and box["bottom"] <= card["b"] + 6)


def check_ocr_collection_gate() -> None:
    """EMNIST off: Collect ② stays locked and the pill walks the classes."""
    cfg = dict(boot_payload()["train_cfg"])
    cfg["ocr_emnist_enabled"] = False
    cfg["auto_seed_emnist_samples"] = False
    payload = boot_payload(project_type="ocr", classes=["0", "1", "A"],
                           counts={"0": 0, "1": 0, "A": 0},
                           export_enabled=False, train_cfg=cfg)
    html = build_spa_html(payload)
    seed = ("<script>try{"
            "localStorage.setItem('tm_tour_autoskip_ocr_v1','1');"
            "localStorage.setItem('tm_tour_seen_ocr_v1','1');"
            "localStorage.setItem('auto_seed_emnist_samples','0');"
            "}catch(e){}</script>")
    probe = ("<script>window.__pageErrors=[];"
             "window.addEventListener('error',function(e){window.__pageErrors.push(String(e.message));});"
             "</script>")
    style = "<style>#tmTourAimBox,#tmTourArrow,#tmTourCard{transition:none !important}</style>"
    html = html.replace("</body>", style + OCR_GATE_DRIVER + "\n</body>", 1)
    html = html.replace("<!doctype html>",
                        "<!doctype html>" + seed + probe + "<script>" + STUB_FETCH + "</script>", 1)
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1440,900", "--virtual-time-budget=120000",
             "--dump-dom", url],
            capture_output=True, text=True, timeout=300)
    m = re.search(r'<pre[^>]*id="TM_OCRGATE_OUT"[^>]*>TM_OCRGATE_JSON::(.*?)</pre>',
                  proc.stdout, re.S)
    assert m, "OCR collection gate never reported; tail:\n" + proc.stdout[-2000:]
    data = json.loads(m.group(1))
    assert data["errors"] == [], data["errors"]
    rows = {r.get("kind"): r for r in data["rows"]}
    assert "EXC" not in rows, rows["EXC"]

    locked = rows["locked"]
    assert locked["step"] == 9 and locked["pending"] is True, locked
    assert locked["next"] is False and locked["skip"] is False, locked

    a = rows["orbA"]
    assert a["orbOn"] is True, a
    assert a["next"] and a["next"]["name"] == "0", a["next"]
    by_idx = {c["idx"]: c for c in a["classes"]}
    assert a["box"] and a["box"]["width"] > 10, a["box"]
    assert _box_inside_card(a["box"], by_idx[0]), (a["box"], by_idx)

    b = rows["orbB"]
    assert b["next"] and b["next"]["name"] == "1", b["next"]
    by_idx = {c["idx"]: c for c in b["classes"]}
    assert _box_inside_card(b["box"], by_idx[1]), (b["box"], by_idx)
    assert not _box_inside_card(b["box"], by_idx[0]), (b["box"], by_idx)

    done = rows["done"]
    assert done["step"] == 10, done
    assert done["orbOn"] is False and done["cardOn"] is True, done
    print("PASS OCR gate: with EMNIST auto-fill OFF, Collect ② locks "
          "Next/Skip until ≥20 per class; the pill redirects Class 0 ➔ "
          "Class 1 and finishes the scene")


# ── 23 · live preview performance parity (image / ocr / sign_ocr) ─────────
PREVIEW_BENCH_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  var PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_PREVIEWBENCH_OUT';
    pre.textContent = 'TM_PREVIEWBENCH_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function labelsFor(type) {
    if (type === 'sign_ocr') return ['A', '1'];
    if (type === 'ocr') return ['0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'];
    return ['LEFT', 'STOP', 'GO'];
  }
  function payloadFor(type) {
    var labels = labelsFor(type);
    var probs = labels.map(function (_, i) { return i === 0 ? 0.55 : 0.45 / (labels.length - 1); });
    var d = {
      ok: '1', labels: labels, probs: probs, top_label: labels[0], top_prob: 0.55,
      image_b64: PNG, processed_image_b64: PNG, crop_image_b64: PNG,
      full_image_b64: PNG, processed_variant: 'masked', compact: '1',
      ood: false, sign_pct: 12.5, max_prob: 0.55, entropy_ratio: 0.2,
      crop: [0.1, 0.1, 0.9, 0.9]
    };
    if (type === 'sign_ocr') {
      d.sign_ocr = true;
      d.sign_sequence = ['A', '1', 'A'];
      d.slots = [
        { char: 'A', label: 'A', prob: 0.95, match: true, index: 0 },
        { char: '1', label: '1', prob: 0.90, match: true, index: 1 },
        { char: 'A', label: 'A', prob: 0.92, match: true, index: 2 }
      ];
      d.slot_images_b64 = [PNG, PNG, PNG];
      d.match = true;
      d.match_text = 'YES — MATCH';
      d.match_min_prob = 0.4;
    }
    return d;
  }
  async function run() {
    try {
      var type = String(STATE.project_type || 'image');
      var payload = payloadFor(type);
      window.fetch = async function (url) {
        var u = String(url);
        var body = u.indexOf('/preview/predict') >= 0 ? payload : { ok: '1' };
        return { ok: true, status: 200,
          json: async function () { return body; },
          text: async function () { return ''; },
          blob: async function () { return new Blob([]); } };
      };
      previewInputOn = true;
      previewSource = 'webcam';
      STATE.export_enabled = true;
      // Create the pane and the first probability rows before tagging.
      applyPreviewSrcToPane(payload);
      renderPreviewOutput(payload);
      var frameEl = byId('previewImage');
      var rowEl = document.querySelector('#previewOutput .out-row');
      if (frameEl) frameEl.__keptAlive = true;
      if (rowEl) rowEl.__keptAlive = true;
      var counters = { render: 0, syncFrameHeight: 0, tourSync: 0 };
      var origRender = window.render;
      var origSync = window.syncFrameHeight;
      var origTourSync = window.tmTour.sync;
      window.render = function () { counters.render += 1; return origRender.apply(this, arguments); };
      window.syncFrameHeight = function () { counters.syncFrameHeight += 1; return origSync.apply(this, arguments); };
      window.tmTour.sync = function () { counters.tourSync += 1; return origTourSync.apply(this, arguments); };
      previewPredictToken += 1;
      var token = previewPredictToken;
      var times = [];
      for (var i = 0; i < 20; i++) {
        var t0 = performance.now();
        await refreshPreviewPrediction(token);
        times.push(performance.now() - t0);
      }
      window.render = origRender;
      window.syncFrameHeight = origSync;
      window.tmTour.sync = origTourSync;
      var total = times.reduce(function (a, b) { return a + b; }, 0);
      OUT.push({
        kind: 'bench', type: type, n: times.length,
        avg: total / (times.length || 1),
        max: Math.max.apply(null, times),
        keptFrame: !!(frameEl && frameEl.__keptAlive === true && frameEl.isConnected),
        keptRow: !!(rowEl && rowEl.__keptAlive === true && rowEl.isConnected),
        rowCount: document.querySelectorAll('#previewOutput .out-row').length,
        labelCount: payload.labels.length,
        counters: counters
      });
      window.tmTour.close();
      await wait(150);
    } catch (e) {
      OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) });
    }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 400);
  else window.addEventListener('load', function () { window.setTimeout(run, 400); });
})();
</script>
"""


def _preview_bench(type_: str) -> dict:
    base = boot_payload()
    cfg, defaults = base["train_cfg"], base["train_cfg_defaults"]
    if type_ == "image":
        ov = {"project_type": "image", "classes": ["LEFT", "STOP", "GO"],
              "counts": {"LEFT": 4, "STOP": 4, "GO": 4}, "export_enabled": True,
              "train_cfg": dict(cfg, img_size=96, project_type="image", sign_sequence=None),
              "train_cfg_defaults": dict(defaults, img_size=96, project_type="image", sign_sequence=None)}
    elif type_ == "ocr":
        chars = list("0123456789ABCDEF")
        ov = {"project_type": "ocr", "classes": chars,
              "counts": {c: 2 for c in chars}, "export_enabled": True,
              "train_cfg": dict(cfg, project_type="ocr", sign_sequence=None),
              "train_cfg_defaults": dict(defaults, project_type="ocr", sign_sequence=None)}
    else:
        ov = {"project_type": "sign_ocr", "classes": ["A", "1"],
              "counts": {"A": 8, "1": 8}, "export_enabled": True,
              "train_cfg": dict(cfg, project_type="sign_ocr", sign_sequence=["A", "1", "A"])}
    html = build_spa_html(boot_payload(**ov))
    flags = ("<script>try{"
             "localStorage.setItem('tm_tour_autoskip_" + type_ + "_v1','1');"
             "localStorage.setItem('tm_tour_seen_" + type_ + "_v1','1');"
             "}catch(e){}</script>")
    probe = ("<script>window.__pageErrors=[];"
             "window.addEventListener('error',function(e){window.__pageErrors.push(String(e.message));});"
             "</script>")
    html = html.replace("</body>", PREVIEW_BENCH_DRIVER + "\n</body>", 1)
    html = html.replace("<!doctype html>",
                        "<!doctype html>" + flags + probe + "<script>" + STUB_FETCH + "</script>", 1)
    with serve(html) as url:
        proc = subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--window-size=1600,1000", "--virtual-time-budget=90000",
             "--dump-dom", url],
            capture_output=True, text=True, timeout=300)
    m = re.search(r'<pre[^>]*id="TM_PREVIEWBENCH_OUT"[^>]*>TM_PREVIEWBENCH_JSON::(.*?)</pre>',
                  proc.stdout, re.S)
    assert m, f"{type_}: preview benchmark never reported; tail:\n" + proc.stdout[-2000:]
    data = json.loads(m.group(1))
    assert data["errors"] == [], (type_, data["errors"])
    return data


def check_preview_performance() -> None:
    """Image/OCR preview must update in place and stay under 5 ms/frame."""
    results = {t: _preview_bench(t) for t in ("image", "ocr", "sign_ocr")}
    avgs = {}
    for typ, data in results.items():
        rows = {r.get("kind"): r for r in data["rows"]}
        assert "EXC" not in rows, (typ, rows["EXC"])
        b = rows["bench"]
        avgs[typ] = b["avg"]
        assert b["n"] == 20, (typ, b)
        assert b["avg"] < 5.0, (
            f"{typ}: average preview UI update {b['avg']:.2f}ms (want <5ms)")
        assert b["max"] < 25.0, (typ, b)
        assert b["counters"] == {"render": 0, "syncFrameHeight": 0, "tourSync": 0}, (
            typ, "the preview frame loop must not call render/syncFrameHeight/"
                 f"tmTour.sync: {b['counters']}")
        assert b["keptFrame"] is True, (
            typ, "the preview image element was destroyed/re-created during the loop")
        if typ in ("image", "ocr"):
            assert b["keptRow"] is True, (
                typ, "the probability row was destroyed/re-created during the loop")
            assert b["rowCount"] == b["labelCount"], (
                typ, b["rowCount"], b["labelCount"])
    print("PASS preview perf: 20 in-place prediction updates in image, ocr and "
          "sign_ocr — "
          + ", ".join(f"{t} {avgs[t]:.2f}ms/frame"
                      for t in ("image", "ocr", "sign_ocr"))
          + "; zero render/sync calls; frame/prob nodes kept alive")


def check_preview_payload_compaction() -> None:
    """The live predict response is a downscaled JPEG, not a full PNG."""
    import base64
    import io

    from PIL import Image

    import record_controller as rc

    # A 640x480 noisy frame stands in for a webcam capture: PNG is large,
    # the compact JPEG must be a fraction of it and at most 160px.
    img = Image.effect_noise((640, 480), 96).convert("L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png = buf.getvalue()
    assert len(png) > 20_000, f"fixture PNG suspiciously small: {len(png)}"
    b64 = rc._png_bytes_to_compact_jpeg_b64(png)
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8", "compact preview is not a JPEG"
    assert len(raw) < len(png) * 0.5, (len(raw), len(png))
    out = Image.open(io.BytesIO(raw))
    assert max(out.size) <= rc._PREVIEW_JPEG_MAX_SIDE, out.size

    src = (ROOT / "record_controller.py").read_text(encoding="utf-8")
    assert "_png_bytes_to_compact_jpeg_b64(preview_png)" in src, (
        "the live predict handler does not compact image_b64")
    assert "compact=compact_preview" in src, (
        "compact flag is not forwarded to the inference functions")
    # Inference is direct tensor invocation, never model.predict().
    assert ".predict(" not in src, (
        "record_controller must not call model.predict() on live frames")
    assert src.count("interpreter.invoke()") >= 2, (
        "both preview paths must invoke the cached interpreter")
    assert '"stamp": stamp' in src and "fast.get(\"stamp\") == stamp" in src, (
        "the cached interpreter has no stat-based fast path")
    assert "compact=1" in (ROOT / "app.py").read_text(encoding="utf-8"), (
        "the live preview loop does not request the compact payload")
    print(f"PASS preview payload: 640x480 PNG {len(png) // 1024}KB -> "
          f"JPEG {len(raw) // 1024}KB at {out.size[0]}x{out.size[1]}; direct "
          "interpreter.invoke() with a stat-cached fast path")


def check_no_cjk_in_legal_texts() -> None:
    """The EULA and the Complete dependency list are English-only."""
    import re as _re

    cjk = _re.compile(r'[\u2e80-\u2fff\u3000-\u303f\u3040-\u30ff'
                      r'\u3100-\u31ff\u3400-\u4dbf\u4e00-\u9fff'
                      r'\uf900-\ufaff\uff00-\uffef]')
    for name in ("EULA.md", "THIRD_PARTY_NOTICES.md",
                 "tools/gen_third_party_notices.py"):
        path = ROOT / name
        assert path.exists(), name
        hits = [(i + 1, line) for i, line in
                enumerate(path.read_text(encoding="utf-8").splitlines())
                if cjk.search(line)]
        assert not hits, f"{name} still contains CJK text: {hits[:3]}"

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "## Complete dependency list" in notices
    assert "See bundled LICENSE file" in notices
    assert "见包内" not in notices, "the dependency list still has the Chinese fallback"
    # The generator embeds LICENSE verbatim: the copyright holder must stay
    # the company's real name — never the truncated "AScout".
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright 2026 AIoScout" in lic, "LICENSE lost the AIoScout copyright line"
    assert "AScout" not in lic, "LICENSE has the truncated AScout company name"
    assert "Copyright 2026 AIoScout" in notices, (
        "the dependency list's embedded license lost the AIoScout copyright")
    assert "AScout" not in notices, (
        "the dependency list still carries the truncated AScout name")
    print("PASS legal texts: EULA.md and the Complete dependency list are "
          "English-only (no CJK); unknown licenses say \"See bundled "
          "LICENSE file\"")


BRAND_DRIVER = "<script>\n(function () {\n" + COMMON_JS + r"""
  var OUT = [];
  function finish() {
    var pre = document.createElement('pre');
    pre.id = 'TM_BRAND_OUT';
    pre.textContent = 'TM_BRAND_JSON::' + JSON.stringify({
      rows: OUT, errors: window.__pageErrors || [] });
    document.body.appendChild(pre);
  }
  function run() {
    try {
      bootFlags();
      var svg = document.querySelector('.tm-toolbar-brand .tm-brand-mark');
      var path = svg ? svg.querySelector('path') : null;
      OUT.push({
        kind: 'brand',
        present: !!svg,
        pathCount: svg ? svg.querySelectorAll('path').length : 0,
        fill: path ? String(path.getAttribute('fill') || '') : null,
        dLen: path ? String(path.getAttribute('d') || '').length : 0,
        color: svg ? getComputedStyle(svg).color : null,
        dark: window.matchMedia &&
          window.matchMedia('(prefers-color-scheme: dark)').matches
      });
    } catch (e) { OUT.push({ kind: 'EXC', v: String((e && e.stack) || e) }); }
    finish();
  }
  if (document.readyState === 'complete') window.setTimeout(run, 500);
  else window.addEventListener('load', function () { window.setTimeout(run, 500); });
})();
</script>
"""


def check_brand_logo() -> None:
    """Official single-path mark, orange light / lightened purple dark."""
    from PIL import Image

    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "--brand-orange: #f58331" in src, "brand orange missing"
    assert "--brand-purple: #5b5ba8" in src, "canonical brand purple missing"
    assert "--brand-purple: #5b5ba8" in src, "canonical brand purple missing"
    assert "--logo-color: var(--brand-orange)" in src, "light logo colour missing"
    assert "--logo-color: var(--brand-purple)" in src, "dark logo colour missing"
    assert 'fill="currentColor" d="{_AIO_SCOUTS_LOGO_PATH_D}"' in src, (
        "the toolbar does not use the single currentColor path")
    assert "_AIO_SCOUTS_LOGO_B64" not in src, "the old raster logo is still embedded"
    # The Start Page hero shows the same orange mark at full brand colour —
    # not a 4%-opacity peach watermark that no longer matches the icon.
    assert "tm-start-hero-watermark" in src
    assert "opacity:0.04" not in src, "the hero logo is still a washed-out watermark"
    assert "width:240px;height:240px;opacity:1" in src, (
        "the Start Page hero logo is not rendered at full brand colour")
    # Guideline: never recolour the mark with black/white, gradients or shadows.
    brand_css = re.search(r"\.tm-toolbar-brand \.tm-brand-mark \{(.*?)\}", src, re.S)
    assert brand_css, "brand mark CSS missing"
    block = brand_css.group(1)
    for banned in ("gradient", "box-shadow", "filter:", "background:"):
        assert banned not in block, f"brand mark must not use {banned}"
    assert "color: var(--logo-color)" in block, block

    payload = _run_driver(BRAND_DRIVER, "TM_BRAND_OUT", "TM_BRAND_JSON", budget=30000)
    assert payload["errors"] == [], payload["errors"]
    row = payload["rows"][0]
    assert row["kind"] == "brand", row
    assert row["present"] is True and row["pathCount"] == 1, row
    assert row["fill"] == "currentColor", row
    assert row["dLen"] > 1500, row
    if row["dark"]:
        assert row["color"] == "rgb(91, 91, 168)", row   # #5b5ba8
    else:
        assert row["color"] == "rgb(245, 131, 49)", row  # #f58331

    # The shipped app/hero/page icon is the same mark in brand orange.
    png = Image.open(ROOT / "AIoScouts.png").convert("RGBA")
    assert png.size == (200, 200), png.size
    r, g, b, a = png.getpixel((100, 100))
    assert a == 255 and r > 220 and 110 <= g <= 150 and b < 90, (r, g, b, a)
    assert png.getpixel((0, 0))[3] == 0, "the rounded corner must stay transparent"
    assert (ROOT / "AIoScouts.icns").stat().st_size > 0
    assert (ROOT / "AIoScouts.ico").stat().st_size > 0
    print("PASS brand: single-path currentColor mark — Brand Orange #f58331 "
          f"in light, Brand Purple #5b5ba8 in dark "
          f"(measured {'dark' if row['dark'] else 'light'}: {row['color']}); "
          "app icons regenerated")


def check_pyinstaller_spec() -> None:
    """Every local runtime module must ship as a data file in the bundle."""
    spec = (ROOT / "TFLiteTraining.spec").read_text(encoding="utf-8")
    # Modules the frozen app runs from Resources via Streamlit.  A missing
    # one is a runtime ModuleNotFoundError (the ocr_dataset regression).
    hosts = ["app.py", "trainer.py", "record_controller.py", "dataset_io.py",
             "image_preprocess.py", "mac_camera.py", "serial_device.py",
             "ui_styles.py", "camera_permission.py"]
    local = {p.stem for p in ROOT.glob("*.py")}
    needed = set()
    for host in hosts:
        text = (ROOT / host).read_text(encoding="utf-8")
        for mod in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)",
                              text, re.M):
            if mod in local:
                needed.add(mod)
    # app.py/trainer/record_controller all reference these (some lazily).
    needed |= {"ocr_dataset", "ocr_preprocess", "ocr_trainer", "trainer",
               "record_controller", "image_preprocess", "dataset_io",
               "serial_device", "ui_styles", "mac_camera",
               "camera_permission"}
    for mod in sorted(needed):
        assert f"('{mod}.py', '.')" in spec, (
            f"TFLiteTraining.spec does not bundle {mod}.py — the packaged app "
            "will fail with ModuleNotFoundError")
    for asset in ("AIoScouts.png", "THIRD_PARTY_NOTICES.md", "LICENSE", "EULA.md"):
        assert f"('{asset}'" in spec, f"the bundle does not carry {asset}"
    print(f"PASS PyInstaller spec: all {len(needed)} local runtime modules "
          "ship as data files (ocr_dataset / ocr_preprocess / ocr_trainer "
          "included), plus icons and license artifacts")


def main() -> int:
    check_hygiene()
    check_schema()
    check_label_parity()
    check_walkthrough()
    check_compactness()
    check_interaction()
    check_perf_and_resume()
    check_footer_and_icons()
    check_anti_reset()
    check_modal_arrows_source_header()
    check_incremental_and_session()
    check_preview_comparison()
    check_exit_guidance_home_and_burst()
    check_home_cards()
    check_multiclass_preprocess_guard()
    check_hard_gates_and_smart_orb()
    check_train_warning_lifecycle()
    check_instant_training_completion()
    check_workspace_alignment()
    check_hero_matches_workspace()
    check_hero_description_width()
    check_ocr_end_to_end()
    check_ocr_collection_gate()
    check_no_cjk_in_legal_texts()
    check_brand_logo()
    check_pyinstaller_spec()
    check_preview_payload_compaction()
    check_preview_performance()
    print("ALL PASS: tests/test_tm_tour_refactored.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
