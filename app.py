"""
AssemblyDex AI — Precision Micro-Assembly Humanoid · Live Digital-Twin Console
=============================================================================
Single-file Streamlit application. Simulation only. CPU only. Fully offline.

Pipeline:
  RGB-D + tactile input -> Component recognition -> Assembly planner ->
  Dexterous manipulation controller -> Quality verification -> Production dashboard

Run:
  pip install -r requirements.txt
  streamlit run app.py
"""
from __future__ import annotations

import copy
import csv
import hashlib
import html
import io
import json
import logging
import math
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import streamlit as st

APP_VERSION = "1.3.0-sim"
RUN_ID = uuid.uuid4().hex[:8]

# ----------------------------------------------------------------------------
# Palette — derived from the subject: clean-room robotics HUD
# ----------------------------------------------------------------------------
C = {
    "bg": "#070C14", "surface": "#0D1522", "panel": "#0E1930", "line": "#1B3A57",
    "grid": "#14213A", "cyan": "#22D3EE", "teal": "#0E7490", "blue": "#60A5FA",
    "ok": "#34D399", "warn": "#F5A524", "bad": "#F43F5E", "mag": "#E879F9",
    "steel": "#9FB4CC", "hi": "#E6EDF7", "dim": "#8FA3BD", "mut": "#6E8199",
    "pcb": "#0C2B26", "copper": "#B45309",
}
KIND_COL = {"ok": C["ok"], "review": C["warn"], "fail": C["bad"],
            "info": C["blue"], "dim": C["mut"], "mut": C["mag"]}

STAGE_NAMES = ["RGB-D + Tactile Input", "Component Recognition", "Assembly Planner",
               "Dexterous Manipulation", "Quality Verification", "Production Dashboard"]
STAGE_SHORT = ["RGB-D + TACTILE", "RECOGNITION", "PLANNER", "DEX CONTROL", "VERIFICATION", "DASHBOARD"]
STAGE_CAP = ["sensor fusion", "grasp selection", "connector insertion",
             "tactile feedback", "defect detection", "failure recovery"]

PART_SPECS = [
    {"pid": "MCU-88", "kind": "chip",  "name": "MCU chip",      "socket": 0, "grip": 3.2, "mass": 2.1},
    {"pid": "J-PIN4", "kind": "conn",  "name": "Pin connector", "socket": 1, "grip": 2.6, "mass": 1.4},
    {"pid": "M1.6",   "kind": "screw", "name": "M1.6 screw",    "socket": 2, "grip": 2.2, "mass": 0.4},
    {"pid": "G12T",   "kind": "gear",  "name": "12T gear",      "socket": 3, "grip": 3.6, "mass": 3.0},
    {"pid": "H-CLIP", "kind": "clip",  "name": "Housing clip",  "socket": 4, "grip": 4.1, "mass": 1.9},
]
FEED = [(205.0, 170.0 + 75.0 * i) for i in range(5)]
SOCK = [(695.0, 195.0), (815.0, 195.0), (695.0, 315.0), (815.0, 315.0), (755.0, 420.0)]
BASE = (500.0, 545.0)
L1, L2 = 255.0, 235.0
VMAX = 430.0                       # px/s workspace velocity limit (supervisor)
NOISE_IDX = {"Low": 0, "Medium": 1, "High": 2}
DIFFS = ["Nominal", "Tight tolerance", "Adversarial"]
FAULTS = ["Demo script", "None", "Occluded part", "1 mm misalignment", "Dropped component"]
FAULT_PART = {"Occluded part": 2, "1 mm misalignment": 1, "Dropped component": 3}
GATES = {"success_min": 0.85, "fp_max": 0.05, "err_mean_max": 0.30, "cycle_max": 25.0}
LAT_BUDGET_MS = 2000.0
ROLE_RANK = {"Viewer": 0, "Analyst": 1, "Approver": 2, "Admin": 3}
ACTION_RANK = {"export": 1, "stress": 1, "reset": 2, "reseed": 2,
               "release_estop": 2, "pin": 2, "tamper": 3}
PH_STAGE = {"PERCEIVE": 0, "RESCAN": 0, "PLAN": 1, "GRASP": 3, "APPROACH": 2,
            "TRANSIT": 2, "INSERT": 3, "RETRACT": 3, "VERIFY": 4, "COMPLETE": 5, "IDLE": 5}
MOTION = {"APPROACH", "TRANSIT", "INSERT", "RETRACT"}

# ----------------------------------------------------------------------------
# Small pure helpers
# ----------------------------------------------------------------------------
def clamp(x: float, a: float, b: float) -> float:
    return max(a, min(b, x))

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def ease(p: float) -> float:
    return p * p * (3.0 - 2.0 * p)

def dist(a: tuple, b: tuple) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])

def move_dur(a: tuple, b: tuple) -> float:
    return clamp(dist(a, b) / VMAX, 0.35, 2.4)

def hover(p: tuple) -> tuple:
    return (p[0], p[1] - 26.0)

def fmt_clock(t: float) -> str:
    m, s = divmod(max(0.0, t), 60.0)
    return f"{int(m):02d}:{s:04.1f}"

def f2(x: float) -> str:
    return f"{x:.2f}"

def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def ik(bx: float, by: float, tx: float, ty: float) -> tuple:
    """Two-link planar IK, elbow-up solution. Reach is clamped (joint envelope)."""
    dx, dy = tx - bx, ty - by
    d = clamp(math.hypot(dx, dy), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    a = math.atan2(dy, dx)
    cosv = clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0)
    off = math.acos(cosv)
    e1 = (bx + L1 * math.cos(a - off), by + L1 * math.sin(a - off))
    e2 = (bx + L1 * math.cos(a + off), by + L1 * math.sin(a + off))
    return e1 if e1[1] < e2[1] else e2

def hex_rgb(h: str) -> tuple:
    return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))

def taxel_color(v: float) -> str:
    stops = [(0.0, "#0A2230"), (0.35, "#0E7490"), (0.60, "#22D3EE"),
             (0.80, "#F5A524"), (1.00, "#F43F5E")]
    v = clamp(v, 0.0, 1.0)
    for i in range(len(stops) - 1):
        v0, c0 = stops[i]
        v1, c1 = stops[i + 1]
        if v <= v1:
            t = (v - v0) / max(1e-6, v1 - v0)
            r0, g0, b0 = hex_rgb(c0)
            r1, g1, b1 = hex_rgb(c1)
            return f"rgb({int(lerp(r0, r1, t))},{int(lerp(g0, g1, t))},{int(lerp(b0, b1, t))})"
    return stops[-1][1]

def esc(s: Any) -> str:
    return html.escape(str(s))

# ----------------------------------------------------------------------------
# Structured logging (JSON lines -> logs/app.log, readable console)
# ----------------------------------------------------------------------------
def init_logging() -> logging.Logger:
    lg = logging.getLogger("assemblydex")
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    con = logging.StreamHandler()
    con.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    lg.addHandler(con)
    try:
        os.makedirs("logs", exist_ok=True)
        fh = logging.FileHandler("logs/app.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(message)s"))
        lg.addHandler(fh)
    except OSError:
        lg.warning(json.dumps({"run_id": RUN_ID, "kind": "LOG_FALLBACK",
                               "msg": "file logging unavailable; console only"}))
    return lg

LOG = init_logging()

def log_event(kind: str, msg: str, **ctx: Any) -> None:
    LOG.info(json.dumps({"ts": utcnow(), "run_id": RUN_ID, "kind": kind,
                         "msg": msg, **ctx}, default=str))

# ----------------------------------------------------------------------------
# SVG chart builders (bespoke, offline, downloadable)
# ----------------------------------------------------------------------------
def spark_svg(vals: list, w: int = 150, h: int = 40, color: str = "#22D3EE",
              fill: bool = True, cursor: int | None = None,
              ref: float | None = None, ymin: float | None = None,
              ymax: float | None = None) -> str:
    if not vals:
        vals = [0.0, 0.0]
    lo = ymin if ymin is not None else min(vals)
    hi = ymax if ymax is not None else max(vals)
    if ref is not None:
        lo, hi = min(lo, ref), max(hi, ref)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    n = len(vals)
    pts = []
    for i, v in enumerate(vals):
        x = 4 + (w - 8) * (i / max(1, n - 1))
        y = h - 5 - (h - 10) * ((v - lo) / (hi - lo))
        pts.append((x, y))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"M{pts[0][0]:.1f},{h - 3} L" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f" L{pts[-1][0]:.1f},{h - 3} Z"
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='100%' style='display:block'>"]
    if fill:
        out.append(f"<path d='{area}' fill='{color}' opacity='0.12'/>")
    if ref is not None:
        ry = h - 5 - (h - 10) * ((ref - lo) / (hi - lo))
        out.append(f"<line x1='4' y1='{ry:.1f}' x2='{w - 4}' y2='{ry:.1f}' stroke='{C['bad']}' stroke-width='1' stroke-dasharray='4 3' opacity='0.7'/>")
    out.append(f"<polyline points='{poly}' fill='none' stroke='{color}' stroke-width='1.8' stroke-linejoin='round'/>")
    if cursor is not None and 0 <= cursor < n:
        cx, cy = pts[cursor]
        out.append(f"<line x1='{cx:.1f}' y1='3' x2='{cx:.1f}' y2='{h - 3}' stroke='{C['hi']}' stroke-width='1' opacity='0.55'/>")
        out.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='3.2' fill='{C['hi']}' stroke='{color}' stroke-width='1.5'/>")
    out.append("</svg>")
    return "".join(out)

def gauge_svg(v: float, color: str, w: int = 120) -> str:
    v = clamp(v, 0.0, 1.0)
    h = int(w * 0.62)
    r = w * 0.40
    cx, cy = w / 2, h * 0.86
    d = f"M {cx - r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx + r:.1f} {cy:.1f}"
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='100%' style='display:block'>"
            f"<path d='{d}' fill='none' stroke='{C['grid']}' stroke-width='9' stroke-linecap='round'/>"
            f"<path d='{d}' fill='none' stroke='{color}' stroke-width='9' stroke-linecap='round' pathLength='100' stroke-dasharray='{v * 100:.1f} 100'/>"
            f"<text x='{cx:.0f}' y='{cy - 6:.0f}' text-anchor='middle' font-family='Consolas,monospace' font-size='{w * 0.17:.0f}' fill='{C['hi']}' font-weight='700'>{v * 100:.1f}%</text>"
            f"</svg>")

def chip(text: str, kind: str = "info") -> str:
    return f"<span class='chip {kind}'>{esc(text)}</span>"

def table_html(headers: list, rows: list) -> str:
    th = "".join(f"<th>{esc(x)}</th>" for x in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class='tbl-wrap'><table class='tbl'><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>"

# ----------------------------------------------------------------------------
# Config + RBAC
# ----------------------------------------------------------------------------
@dataclass
class SimCfg:
    seed: int = 7
    speed: float = 1.0
    noise: str = "Medium"
    difficulty: str = "Nominal"
    tol: float = 0.35
    force_limit: float = 6.0
    retries: int = 2
    randomize: bool = True
    oracle: bool = False
    fault: str = "Demo script"
    overlays: dict = field(default_factory=lambda: {"det": True, "path": True, "tac": True, "force": True, "trail": True})

def role() -> str:
    return st.session_state.get("role_in", "Approver")

def permit(action: str) -> bool:
    return ROLE_RANK.get(role(), 0) >= ACTION_RANK.get(action, 3)

def guard(action: str, label: str) -> bool:
    if permit(action):
        return True
    flash(f"Permission denied: '{label}' requires {next(k for k, v in ROLE_RANK.items() if v == ACTION_RANK[action])} role or higher.", "🔒")
    log_event("RBAC_DENY", label, role=role())
    return False

def flash(msg: str, icon: str = "ℹ️") -> None:
    st.session_state.setdefault("flash", []).append((msg, icon))

def render_flash() -> None:
    for msg, icon in st.session_state.pop("flash", []):
        st.toast(msg, icon=icon)

# ----------------------------------------------------------------------------
# Simulation engine — FSM + force control + safety supervisor + audit chain
# ----------------------------------------------------------------------------
class Engine:
    """Deterministic, seeded micro-assembly cell. Fixed 120 Hz control substeps."""

    def __init__(self, cfg: SimCfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.t = 0.0
        self.frame = 0
        self.running = True
        self.estop = False
        self.episode_idx = 0
        self.hist_n = 0
        self.ep_id = "EP-0001"
        self.ep_t0 = 0.0
        self.part_idx = 0
        self.grip = [430.0, 470.0]
        self.grip_from = self.grip[:]
        self.grip_to = self.grip[:]
        self.open = 1.0
        self.held = None
        self.ph = "IDLE"
        self.ph_t = 0.0
        self.dur = 1.0
        self.queue: list = []
        self.reseat = False
        self.regrasp = False
        self.slip_armed = False
        self.compl_done = False
        self.retries_left = cfg.retries
        self.parts: list = []
        self.path: list = []
        self.p_conf = 0.95
        self.occluded = False
        self.fault_kind = "None"
        self.fault_part = -1
        self.fault_consumed = False
        self.force = 0.0
        self.force_hist: deque = deque(maxlen=180)
        self.trail: deque = deque(maxlen=26)
        self.flash_fx = None
        self.callout = None
        self.light_hue = 205.0
        self.friction = 1.0
        self.events: deque = deque(maxlen=90)
        self.audit: list = []
        self.episodes: list = []
        self.placements: list = []
        self.archive: dict = {}
        self._ep_steps: list = []
        self._ep_meta: dict = {}
        self._last_arch = 0.0
        self.err_hist: deque = deque(maxlen=60)
        self.cycle_hist: deque = deque(maxlen=40)
        self.safety_count = 0
        self.recovery_count = 0
        self.drops_ticks = 0
        self.tick_ms = 0.0
        self.fps = 10.0
        self.build_s = 0.0
        self.stress_last = None
        self.auto_pattern = None
        self.stages = [{"status": "idle", "conf": 0.0, "lat": 0.0, "ev": [], "label": "SIMULATED"} for _ in range(6)]
        self._last_verify_ok = True

    # -- audit hash chain ----------------------------------------------------
    def _ev(self, typ: str, detail: str) -> None:
        seq = len(self.audit)
        prev = self.audit[-1]["hash"] if self.audit else "GENESIS"
        tr = round(self.t, 3)
        h = sha(f"{prev}|{seq}|{tr:.3f}|{self.ep_id}|{typ}|{detail}")
        self.audit.append({"seq": seq, "t": tr, "ep": self.ep_id, "type": typ,
                           "detail": detail, "prev": prev, "hash": h})
        self.events.append({"t": self.t, "type": typ, "detail": detail})
        if typ in ("E_STOP", "FORCE_LIMIT", "DROP", "DEFECT", "EPISODE_DONE", "TIMEOUT"):
            log_event(typ, detail, ep=self.ep_id)

    # -- episode lifecycle ---------------------------------------------------
    def _start_episode(self) -> None:
        if self.auto_pattern is not None:
            self.auto_pattern(self.cfg, self.episode_idx)
        self.ep_id = f"EP-{self.episode_idx + 1:04d}"
        self.ep_t0 = self.t
        self.part_idx = 0
        self.retries_left = self.cfg.retries
        self.held = None
        self.open = 1.0
        self.queue = []
        self.reseat = False
        self.regrasp = False
        self.fault_consumed = False
        mode = self.cfg.fault
        if mode == "Demo script":
            live_i = max(0, self.episode_idx - self.hist_n)
            mode = ["1 mm misalignment", "None", "Occluded part", "Dropped component"][live_i % 4]
        self.fault_kind = mode
        self.fault_part = FAULT_PART.get(mode, -1)
        jit = 3.0 if self.cfg.randomize else 0.0
        self.parts = []
        for i, spec in enumerate(PART_SPECS):
            px = FEED[i][0] + float(self.rng.uniform(-jit, jit))
            py = FEED[i][1] + float(self.rng.uniform(-jit, jit))
            self.parts.append({"spec": spec, "loc": "feeder", "pos": (px, py),
                               "raw": None, "final": None, "ok": None,
                               "recovered": False, "missed": False, "cause": ""})
        if self.cfg.randomize:
            self.light_hue = float(self.rng.uniform(180, 320))
            self.friction = float(self.rng.uniform(0.85, 1.15))
        else:
            self.light_hue, self.friction = 205.0, 1.0
        self._ep_steps = []
        self._ep_meta = {"noise": self.cfg.noise, "difficulty": self.cfg.difficulty,
                         "oracle": self.cfg.oracle, "fault": mode, "seed": self.cfg.seed}
        self._ev("EPISODE_START", f"{self.ep_id} · 5 parts · fault={mode}")
        self._enter("PERCEIVE")

    def soft_reset(self) -> None:
        self.estop = False
        self.running = True
        self.flash_fx = None
        self.callout = None
        self._start_episode()
        self._ev("RESET", "cell reset by operator (history kept)")

    # -- phase machine -------------------------------------------------------
    def _enter(self, name: str) -> None:
        self.ph = name
        self.ph_t = 0.0
        part = self.parts[self.part_idx] if self.part_idx < len(self.parts) else None
        if name == "PERCEIVE" and part:
            self.occluded = (self.fault_kind == "Occluded part" and self.part_idx == self.fault_part and not self.fault_consumed)
            if not self.occluded and self.cfg.randomize and float(self.rng.random()) < 0.05:
                self.occluded = True
            ni = NOISE_IDX[self.cfg.noise]
            self.p_conf = 1.0 if self.cfg.oracle else clamp(0.97 - 0.06 * ni - (0.52 if self.occluded else 0.0), 0.05, 1.0)
            self.dur = 0.55
            if self.occluded:
                self._ev("OCCLUSION", f"{part['spec']['pid']} partially occluded · conf {self.p_conf:.2f}")
        elif name == "RESCAN":
            self.dur = 0.7
        elif name == "PLAN" and part:
            self.dur = 0.35
            self.path = [tuple(self.grip), hover(part["pos"]), part["pos"]]
        elif name == "APPROACH" and part:
            self.grip_from = self.grip[:]
            self.grip_to = list(part["pos"])
            self.dur = move_dur(self.grip, part["pos"])
            self.open = 1.0
            self.path = [tuple(self.grip), part["pos"]]
        elif name == "GRASP":
            self.dur = 0.5
        elif name == "TRANSIT" and part:
            tgt = hover(SOCK[part["spec"]["socket"]])
            self.grip_from = self.grip[:]
            self.grip_to = list(tgt)
            self.dur = move_dur(self.grip, tgt)
            self.path = [tuple(self.grip), tgt, SOCK[part["spec"]["socket"]]]
        elif name == "INSERT" and part:
            sock = SOCK[part["spec"]["socket"]]
            self.grip_from = self.grip[:]
            self.grip_to = list(sock)
            self.dur = 0.9
            self.compl_done = False
            self.regrasp = False
        elif name == "RETRACT" and part:
            tgt = hover(SOCK[part["spec"]["socket"]])
            self.grip_from = self.grip[:]
            self.grip_to = list(tgt)
            self.dur = 0.45
        elif name == "VERIFY":
            self.dur = 0.5
            self.queue = []
        elif name == "COMPLETE":
            self.dur = 1.1
            self._finalize_episode()

    def _sample_raw(self, part: dict) -> float:
        if self.reseat and part["raw"] is not None:
            ni = NOISE_IDX[self.cfg.noise]
            return float(part["raw"] * (0.28 + 0.10 * ni) * math.exp(float(self.rng.normal(0, 0.25))))
        if self.fault_kind == "1 mm misalignment" and self.part_idx == self.fault_part and not self.fault_consumed:
            self.fault_consumed = True
            return float(1.0 + self.rng.normal(0, 0.04))
        if self.cfg.difficulty == "Adversarial" and not self.cfg.oracle and float(self.rng.random()) < 0.04:
            return float(2.5 + self.rng.normal(0, 0.1))
        sigma = {"Nominal": 0.11, "Tight tolerance": 0.17, "Adversarial": 0.26}[self.cfg.difficulty]
        sigma *= 1.0 + 0.55 * NOISE_IDX[self.cfg.noise]
        if self.cfg.randomize:
            sigma *= 1.15
        if self.cfg.oracle:
            sigma *= 0.35
        return float(sigma * math.exp(float(self.rng.normal(0, 0.45))))

    def _record(self, part: dict, dropped: bool = False, missed: bool = False) -> None:
        raw = float(part["raw"]) if part["raw"] is not None else 2.0
        meas = raw if self.cfg.oracle else float(raw + self.rng.normal(0, 0.025))
        ok = bool(part["ok"])
        self.placements.append({
            "ep": self.ep_id, "part": part["spec"]["pid"], "raw_mm": round(raw, 4),
            "final_mm": round(raw, 4), "meas_mm": round(meas, 4), "tol": self.cfg.tol,
            "ok": ok, "recovered": part["recovered"], "dropped": dropped, "missed": missed,
            "noise": self._ep_meta["noise"], "difficulty": self._ep_meta["difficulty"],
            "oracle": self._ep_meta["oracle"], "cause": part["cause"],
        })
        if len(self.placements) > 4000:
            self.placements = self.placements[-4000:]
        self.err_hist.append(raw)

    def _classify(self, part: dict) -> tuple:
        raw = part["raw"] or 0.0
        if self.fault_kind == "1 mm misalignment" and part["spec"]["pid"] == "J-PIN4" and raw > 0.8:
            return "misalignment", "re-align & re-seat"
        if raw >= 1.5:
            return "wrong object", "swap component"
        if self.compl_done:
            return "jam / force", "back-off & spiral retry"
        return "misseat", "re-seat"

    def _next_part(self) -> None:
        self.open = 0.7
        self.part_idx += 1
        if self.part_idx < 5:
            self._enter("PERCEIVE")
        else:
            self._enter("COMPLETE")

    def _do_drop(self) -> None:
        part = self.parts[self.part_idx]
        fx = clamp(self.grip[0] + float(self.rng.uniform(-25, 25)), 80, 920)
        fy = clamp(self.grip[1] + 60 + float(self.rng.uniform(0, 40)), 100, 560)
        part["loc"] = "dropped"
        part["pos"] = (fx, fy)
        part["cause"] = "slip/drop"
        self.held = None
        self.slip_armed = False
        self.open = 1.0
        self.force = 0.0
        self._ev("DROP", f"{part['spec']['pid']} slipped from gripper (μ={self.friction:.2f})")
        self.retries_left -= 1
        self.recovery_count += 1
        if self.retries_left < 0:
            part["ok"] = False
            self._record(part, dropped=True)
            self._next_part()
            return
        part["recovered"] = True
        self.regrasp = True
        self._ev("RECOVER", f"re-grasp from floor · retry budget {self.retries_left}")
        self._enter("APPROACH")

    def _phase_done(self) -> None:
        part = self.parts[self.part_idx] if self.part_idx < len(self.parts) else None
        p = self.ph
        if p == "PERCEIVE":
            self._enter("RESCAN" if self.occluded else "PLAN")
        elif p == "RESCAN":
            if NOISE_IDX[self.cfg.noise] == 2 and not self.cfg.oracle and float(self.rng.random()) < 0.18:
                part["missed"] = True
                part["ok"] = False
                part["cause"] = "perception miss"
                self._ev("PERCEPT_MISS", f"{part['spec']['pid']} unresolved after re-scan · skipped")
                self._record(part, missed=True)
                self._next_part()
            else:
                self.occluded = False
                self.fault_consumed = True
                self.p_conf = clamp(0.92 - 0.05 * NOISE_IDX[self.cfg.noise], 0.1, 1.0)
                self._ev("RESCAN_OK", f"active perception resolved occlusion · conf {self.p_conf:.2f}")
                self._enter("PLAN")
        elif p == "PLAN":
            self._enter("APPROACH")
        elif p == "APPROACH":
            self._enter("GRASP")
        elif p == "GRASP":
            self.held = part
            part["loc"] = "held"
            ni = NOISE_IDX[self.cfg.noise]
            p_slip = 0.02 + 0.05 * (ni == 2) + 0.06 * (self.cfg.difficulty == "Adversarial") + (0.03 if self.friction < 0.92 else 0.0)
            forced = self.fault_kind == "Dropped component" and self.part_idx == self.fault_part and not self.fault_consumed
            if forced:
                self.fault_consumed = True
            self.slip_armed = forced or (not self.cfg.oracle and float(self.rng.random()) < p_slip)
            self._ev("GRASP", f"{part['spec']['pid']} · parallel-jaw {part['spec']['grip']:.1f} N")
            self._enter("TRANSIT")
        elif p == "TRANSIT":
            self._enter("INSERT")
        elif p == "INSERT":
            part["loc"] = "placed"
            part["pos"] = SOCK[part["spec"]["socket"]]
            part["raw"] = self._sample_raw(part)
            self.reseat = False
            self._enter("VERIFY")
        elif p == "VERIFY":
            raw = part["raw"]
            meas = raw if self.cfg.oracle else float(raw + self.rng.normal(0, 0.025))
            flagged = meas > self.cfg.tol
            part["final"] = raw
            part["ok"] = not flagged
            self._last_verify_ok = not flagged
            sx, sy = part["pos"]
            if not flagged:
                self.flash_fx = {"x": sx, "y": sy, "col": C["ok"], "age": 0.0}
                self.callout = {"x": sx, "y": sy, "text": f"Δ {raw:.2f} mm ✓", "col": C["ok"], "ttl": 1.6}
                tag = " (recovered)" if part["recovered"] else ""
                self._ev("VERIFY_OK", f"{part['spec']['pid']} seated · Δ {raw:.2f} mm ≤ {self.cfg.tol:.2f}{tag}")
                self._record(part)
                self._next_part()
            else:
                cause, action = self._classify(part)
                part["cause"] = cause
                self.flash_fx = {"x": sx, "y": sy, "col": C["bad"], "age": 0.0}
                self.callout = {"x": sx, "y": sy, "text": f"Δ {raw:.2f} mm ✕", "col": C["bad"], "ttl": 1.8}
                self._ev("DEFECT", f"{part['spec']['pid']} · {cause} · Δ {raw:.2f} mm > tol {self.cfg.tol:.2f}")
                if self.retries_left > 0:
                    self.retries_left -= 1
                    self.recovery_count += 1
                    part["recovered"] = True
                    self.reseat = True
                    self.queue = ["INSERT", "VERIFY"]
                    self._ev("RECOVER", f"{action} · retry budget {self.retries_left}")
                    self._enter("RETRACT")
                else:
                    self._record(part)
                    self._next_part()
        elif p == "RETRACT":
            self._enter(self.queue.pop(0) if self.queue else "VERIFY")
        elif p == "COMPLETE":
            self.episode_idx += 1
            self._start_episode()

    def _finalize_episode(self) -> None:
        okc = sum(1 for p in self.parts if p["ok"])
        errs = [p["final"] for p in self.parts if p["final"] is not None]
        outcome = "SUCCESS" if okc == 5 else ("PARTIAL" if okc > 0 else "FAILED")
        cyc = self.t - self.ep_t0
        ep = {"id": self.ep_id, "ts": utcnow(), "outcome": outcome, "parts_ok": okc,
              "cycle_s": round(cyc, 2), "err_mean": round(float(np.mean(errs)), 3) if errs else 0.0,
              "err_max": round(max(errs), 3) if errs else 0.0,
              "recoveries": sum(1 for p in self.parts if p["recovered"]),
              **self._ep_meta}
        self.episodes.append(ep)
        self.cycle_hist.append(cyc)
        self.archive[self.ep_id] = self._ep_steps[:400]
        if len(self.archive) > 30:
            for k in list(self.archive.keys())[:-30]:
                self.archive.pop(k, None)
        self._ev("EPISODE_DONE", f"{self.ep_id} {outcome} · {okc}/5 · {cyc:.1f}s")

    # -- fixed-rate substep --------------------------------------------------
    def _sub(self, h: float) -> None:
        self.t += h
        self.frame += 1
        self.ph_t += h
        p = clamp(self.ph_t / max(1e-6, self.dur), 0.0, 1.0)
        e = ease(p)
        part = self.parts[self.part_idx] if self.part_idx < len(self.parts) else None
        if self.ph in MOTION:
            self.grip[0] = lerp(self.grip_from[0], self.grip_to[0], e)
            self.grip[1] = lerp(self.grip_from[1], self.grip_to[1], e)
        if self.ph == "GRASP" and part:
            self.open = 1.0 - 0.88 * e
            self.force = part["spec"]["grip"] * e
        elif self.ph == "INSERT" and part:
            self.open = 0.12
            f_raw = (1.1 + 5.6 * p ** 1.6) * (part["spec"]["mass"] / 2.2) ** 0.3
            f_raw += 0.35 * math.sin(self.t * 37) + 0.2 * math.sin(self.t * 91)
            if f_raw > self.cfg.force_limit:
                self.force = self.cfg.force_limit
                if not self.compl_done:
                    self.compl_done = True
                    self.dur += 0.3
                    self.safety_count += 1
                    self._ev("FORCE_LIMIT", f"Fz {f_raw:.1f} N > limit {self.cfg.force_limit:.1f} N · admittance back-off")
            else:
                self.force = max(0.0, f_raw)
        elif self.ph == "TRANSIT":
            self.force = 2.0 if self.held else 0.0
            if self.slip_armed and p >= 0.45:
                self._do_drop()
                return
        elif self.ph in ("APPROACH", "RETRACT"):
            self.force = 2.0 if self.held else 0.0
        else:
            self.force *= 0.9
        # Safety supervisor — every tick, veto power
        if self.force > self.cfg.force_limit * 1.15:
            self.force = self.cfg.force_limit * 1.15
        self.grip[0] = clamp(self.grip[0], 60, 940)
        self.grip[1] = clamp(self.grip[1], 80, 585)
        if self.ph_t > self.dur + 4.0 and part:
            self._ev("TIMEOUT", f"watchdog: {self.ph} exceeded budget · part aborted")
            part["ok"] = False
            part["cause"] = "timeout"
            self._record(part)
            self._next_part()
            return
        if p >= 1.0:
            self._phase_done()

    def step(self, dt: float, fast: bool = False) -> None:
        if self.estop or not self.running:
            return
        hz = 60.0 if fast else 120.0
        n = max(1, int(dt * hz))
        h = dt / n
        for _ in range(n):
            if self.estop:
                break
            self._sub(h)
        if self.flash_fx:
            self.flash_fx["age"] += dt
            if self.flash_fx["age"] > 1.2:
                self.flash_fx = None
        if self.callout:
            self.callout["ttl"] -= dt
            if self.callout["ttl"] <= 0:
                self.callout = None
        if not fast:
            self.force_hist.append(self.force)
            self.trail.append(tuple(self.grip))
            self._tick_stages()
        if self.t - self._last_arch >= 0.12:
            self._last_arch = self.t
            snap = self.snapshot()
            snap["t_rel"] = round(self.t - self.ep_t0, 3)
            self._ep_steps.append(snap)

    # -- stage telemetry (measured latencies) --------------------------------
    def _tick_stages(self) -> None:
        ni = NOISE_IDX[self.cfg.noise]
        part = self.parts[self.part_idx] if self.part_idx < len(self.parts) else None
        pid = part["spec"]["pid"] if part else "—"
        builders = [
            lambda: ("review" if self.occluded else "ok", self.p_conf,
                     [f"RGB-D 640×480@30 (sim) · depth σ {0.4 + 0.4 * ni:.1f} mm",
                      f"taxel 2×8 array · 120 Hz · lighting {int(380 + self.light_hue)} lx",
                      f"frame {self.frame:06d} · conf {self.p_conf:.2f}"], "SIMULATED"),
            lambda: ("ok", clamp(0.93 - 0.04 * ni, 0.1, 1.0),
                     [f"detections: {sum(1 for p in self.parts if p['loc'] == 'feeder')} in feeder · focus {pid}",
                      f"grasp: parallel-jaw · θ {int(12 + 4 * ni)}° · antipodal ✓",
                      f"score {clamp(0.93 - 0.04 * ni, 0, 1):.2f} · rule R2 largest flat face"], "SIMULATED"),
            lambda: ("ok", 0.97,
                     [f"path: {len(self.path)} waypoints · {sum(dist(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)):.0f} px",
                      "insertion: spiral search r 0.4 mm · pitch 0.1 mm",
                      f"clearance check PASS · v ≤ {VMAX:.0f} px/s"], "SIMULATED"),
            lambda: ("review" if self.compl_done else "ok", 0.95,
                     [f"Fz {self.force:.2f} N / limit {self.cfg.force_limit:.1f} N",
                      f"admittance k 0.8 · μ {self.friction:.2f} · slip margin {max(0.0, 0.62 - 0.1 * ni):.2f}",
                      "taxel tip rows loaded · grip closed" if self.held else "fingers open · taxel idle"], "SIMULATED"),
            lambda: (("ok" if self._last_verify_ok else "fail") if self.ph == "VERIFY" else "idle",
                     0.96 if self.ph == "VERIFY" else 0.0,
                     [f"Δpos {part['raw']:.2f} mm vs tol {self.cfg.tol:.2f}" if part and part["raw"] is not None else "awaiting insertion",
                      f"measurement σ {0.0 if self.cfg.oracle else 0.025:.3f} mm · pins 4/4",
                      f"classifier: {part['cause'] or 'nominal'}" if part else "classifier idle"],
                     "VERIFIED (SIM GT)" if self.cfg.oracle else "ESTIMATED"),
            lambda: ("ok", self._succ(),
                     [f"{self.ep_id} in progress · part {min(self.part_idx + 1, 5)}/5",
                      f"recovery budget {max(0, self.retries_left)}/{self.cfg.retries} · recoveries {self.recovery_count}",
                      f"KPI push: success {self._succ() * 100:.1f}% (n={len(self.placements)})"], "SIMULATED"),
        ]
        for i, b in enumerate(builders):
            t0 = time.perf_counter()
            status, conf, ev, label = b()
            ms = (time.perf_counter() - t0) * 1000.0
            s = self.stages[i]
            s["status"], s["conf"], s["ev"], s["label"] = status, float(conf), ev, label
            s["lat"] = 0.7 * s["lat"] + 0.3 * ms

    def _succ(self) -> float:
        return float(np.mean([p["ok"] for p in self.placements])) if self.placements else 0.0

    # -- snapshot for renderer / replay --------------------------------------
    def snapshot(self) -> dict:
        gx, gy = self.grip
        ex, ey = ik(BASE[0], BASE[1], gx, gy)
        wa = math.atan2(gy - ey, gx - ex)
        part = self.parts[self.part_idx] if self.part_idx < len(self.parts) else None
        ni = NOISE_IDX[self.cfg.noise]
        dets = []
        for p in self.parts:
            if p["loc"] in ("feeder", "dropped"):
                occ = self.occluded and p is part
                conf = 1.0 if self.cfg.oracle else clamp(0.97 - 0.05 * ni - (0.5 if occ else 0.0), 0.05, 1.0)
                dets.append({"pid": p["spec"]["pid"], "x": p["pos"][0], "y": p["pos"][1], "conf": conf, "occ": occ})
        grip_n = part["spec"]["grip"] if (part and self.held) else 0.0
        tac = []
        for f in range(2):
            for r in range(4):
                prof = [0.5, 0.8, 1.0, 0.9][r]
                v = (grip_n / max(1.0, self.cfg.force_limit)) * prof * (1 + 0.15 * math.sin(self.t * 13 + f * 2 + r))
                if self.ph == "INSERT" and r == 3:
                    v += 0.35
                tac.append(clamp(v if self.held else 0.02, 0.0, 1.0))
        rec = None
        if self.reseat or self.ph == "RETRACT":
            rec = "reseat"
        elif self.regrasp or (part and part["loc"] == "dropped"):
            rec = "regrasp"
        return {"t": self.t, "frame": self.frame, "ph": self.ph, "ep": self.ep_id,
                "ep_idx": self.episode_idx, "part_idx": self.part_idx,
                "retries": max(0, self.retries_left), "grip": (gx, gy), "elbow": (ex, ey),
                "wa": wa, "open": self.open, "held": self.held["spec"]["pid"] if self.held else None,
                "parts": [{"pid": p["spec"]["pid"], "kind": p["spec"]["kind"], "loc": p["loc"],
                           "pos": p["pos"], "ok": p["ok"], "rec": p["recovered"]} for p in self.parts],
                "dets": dets, "path": self.path if self.ph in ("PLAN", "APPROACH", "TRANSIT") else [],
                "force": self.force, "limit": self.cfg.force_limit, "tac": tac,
                "trail": list(self.trail), "flash": self.flash_fx, "callout": self.callout,
                "hue": self.light_hue, "estop": self.estop, "running": self.running,
                "recover": rec, "focus": part["spec"]["pid"] if part else "—",
                "socket": part["spec"]["socket"] if part else 0, "conf": self.p_conf}

    def fast_forward(self, n_eps: int) -> float:
        t0 = time.perf_counter()
        target = len(self.episodes) + n_eps
        guard_n = 0
        while len(self.episodes) < target and guard_n < 250000:
            self.step(0.06, fast=True)
            guard_n += 1
        return time.perf_counter() - t0

# ----------------------------------------------------------------------------
# Engine bootstrap — seeded history through the SAME code path, then live
# ----------------------------------------------------------------------------
def history_pattern(cfg: SimCfg, i: int) -> None:
    cfg.noise = ["Low", "Medium", "High"][i % 3]
    cfg.difficulty = "Adversarial" if i % 7 == 6 else ("Tight tolerance" if i % 5 == 4 else "Nominal")
    cfg.oracle = (i % 6 == 0)
    cfg.fault = ["None", "1 mm misalignment", "Occluded part", "Dropped component"][i % 4]
    cfg.randomize = True
    cfg.tol, cfg.force_limit, cfg.retries = 0.35, 6.0, 2

def build_engine(seed: int) -> Engine:
    t0 = time.perf_counter()
    eng = Engine(SimCfg(seed=seed))
    eng.auto_pattern = history_pattern
    eng._start_episode()
    eng.fast_forward(22)
    eng.auto_pattern = None
    eng.hist_n = len(eng.episodes)
    eng.cfg = SimCfg(seed=seed)
    eng.soft_reset()
    eng.build_s = time.perf_counter() - t0
    eng._tick_stages()
    log_event("BOOT", f"seeded {eng.hist_n} episodes in {eng.build_s:.2f}s", seed=seed)
    return eng

def get_engine() -> Engine:
    if "eng" not in st.session_state:
        with st.spinner("Spinning up digital twin · seeding 22 synthetic episodes…"):
            st.session_state.eng = build_engine(7)
    return st.session_state.eng

def read_cfg() -> SimCfg:
    s = st.session_state
    return SimCfg(seed=int(s.get("seed_in", 7)), speed=float(s.get("speed_in", 1.0)),
                  noise=s.get("noise_in", "Medium"), difficulty=s.get("diff_in", "Nominal"),
                  tol=float(s.get("tol_in", 0.35)), force_limit=float(s.get("force_in", 6.0)),
                  retries=int(s.get("retry_in", 2)), randomize=bool(s.get("rand_in", True)),
                  oracle=bool(s.get("oracle_in", False)), fault=s.get("fault_in", "Demo script"),
                  overlays={"det": bool(s.get("ov_det", True)), "path": bool(s.get("ov_path", True)),
                            "tac": bool(s.get("ov_tac", True)), "force": bool(s.get("ov_force", True)),
                            "trail": bool(s.get("ov_trail", True))})

# ----------------------------------------------------------------------------
# Scene renderer — top-down digital twin, pure function of a snapshot
# ----------------------------------------------------------------------------
def glyph(kind: str, x: float, y: float, ang: float = 0.0, scale: float = 1.0) -> str:
    g = f"<g transform='translate({x:.1f},{y:.1f}) rotate({ang:.1f}) scale({scale:.2f})'>"
    if kind == "chip":
        pins = "".join(f"<line x1='{-13 + i * 6.5}' y1='-11' x2='{-13 + i * 6.5}' y2='-8' stroke='#7C8AA0' stroke-width='1.6'/><line x1='{-13 + i * 6.5}' y1='8' x2='{-13 + i * 6.5}' y2='11' stroke='#7C8AA0' stroke-width='1.6'/>" for i in range(5))
        return g + pins + "<rect x='-13' y='-8' width='26' height='16' rx='2' fill='#141E33' stroke='#3B4C6B' stroke-width='1.2'/><circle cx='-8' cy='-3' r='1.6' fill='#22D3EE'/><text x='1' y='3' text-anchor='middle' font-size='5.5' fill='#8FA3BD' font-family='Consolas,monospace'>MCU</text></g>"
    if kind == "conn":
        pins = "".join(f"<circle cx='{-8 + i * 5.4}' cy='0' r='1.5' fill='#F5C36B'/>" for i in range(4))
        return g + f"<rect x='-12' y='-5' width='24' height='10' rx='2' fill='#8A5A17' stroke='#C88A2E' stroke-width='1.2'/>{pins}</g>"
    if kind == "screw":
        return g + "<circle r='7' fill='#2A3850' stroke='#9FB4CC' stroke-width='1.4'/><line x1='-4' y1='0' x2='4' y2='0' stroke='#9FB4CC' stroke-width='1.6'/><line x1='0' y1='-4' x2='0' y2='4' stroke='#9FB4CC' stroke-width='1.6'/></g>"
    if kind == "gear":
        teeth = "".join(f"<rect x='-2' y='-11.5' width='4' height='5' rx='1' fill='#5B7191' transform='rotate({i * 45})'/>" for i in range(8))
        return g + teeth + "<circle r='8.5' fill='#33445F' stroke='#9FB4CC' stroke-width='1.3'/><circle r='3' fill='#0B1220' stroke='#22D3EE' stroke-width='1'/></g>"
    return g + "<path d='M -9 -6 L -9 5 Q -9 8 -6 8 L 6 8 Q 9 8 9 5 L 9 -6' fill='none' stroke='#9FB4CC' stroke-width='3' stroke-linecap='round'/></g>"

def render_scene(s: dict, ov: dict) -> str:
    t = s["t"]
    P = []
    P.append("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1000 620' width='100%' style='display:block'>")
    P.append(f"""<defs>
<pattern id='grid' width='40' height='40' patternUnits='userSpaceOnUse'><path d='M40 0H0V40' fill='none' stroke='{C["grid"]}' stroke-width='1'/></pattern>
<radialGradient id='bgG' cx='42%' cy='30%' r='90%'><stop offset='0%' stop-color='#0D1A2C'/><stop offset='100%' stop-color='#070C14'/></radialGradient>
<linearGradient id='armG' x1='0' y1='0' x2='1' y2='1'><stop offset='0%' stop-color='#B9C9DE'/><stop offset='100%' stop-color='#6E8199'/></linearGradient>
<linearGradient id='frusG' x1='0' y1='0' x2='0' y2='1'><stop offset='0%' stop-color='{C["cyan"]}' stop-opacity='0.16'/><stop offset='100%' stop-color='{C["cyan"]}' stop-opacity='0.02'/></linearGradient>
<linearGradient id='forceG' x1='0' y1='1' x2='0' y2='0'><stop offset='0%' stop-color='{C["teal"]}'/><stop offset='60%' stop-color='{C["cyan"]}'/><stop offset='85%' stop-color='{C["warn"]}'/><stop offset='100%' stop-color='{C["bad"]}'/></linearGradient>
<clipPath id='clip'><rect x='0' y='0' width='1000' height='620' rx='12'/></clipPath>
<filter id='glow' x='-60%' y='-60%' width='220%' height='220%'><feGaussianBlur stdDeviation='2.6' result='b'/><feMerge><feMergeNode in='b'/><feMergeNode in='SourceGraphic'/></feMerge></filter>
</defs>""")
    P.append(f"<rect width='1000' height='620' rx='12' fill='url(#bgG)'/>")
    P.append("<rect width='1000' height='620' rx='12' fill='url(#grid)' opacity='0.7'/>")
    P.append(f"<g clip-path='url(#clip)'><circle cx='{BASE[0]}' cy='{BASE[1]}' r='{L1 + L2:.0f}' fill='none' stroke='{C['cyan']}' stroke-width='1' stroke-dasharray='3 7' opacity='0.12'/></g>")
    P.append(f"<rect width='1000' height='620' rx='12' fill='hsl({int(s['hue'])},80%,60%)' opacity='0.03'/>")
    # scanline
    if s["running"] and not s["estop"]:
        sy = 90 + (t * 55) % 440
        P.append(f"<rect x='60' y='{sy:.1f}' width='880' height='2' fill='{C['cyan']}' opacity='0.10'/>")
    # camera + frustum
    focus = next((p for p in s["parts"] if p["pid"] == s["focus"]), s["parts"][0])
    fx, fy = focus["pos"]
    P.append(f"<path d='M500 66 L{fx - 40:.0f} {fy - 28:.0f} L{fx + 40:.0f} {fy + 28:.0f} Z' fill='url(#frusG)'/>")
    P.append(f"<line x1='500' y1='66' x2='{fx:.0f}' y2='{fy:.0f}' stroke='{C['cyan']}' stroke-width='1' stroke-dasharray='2 5' opacity='0.18'/>")
    P.append(f"<rect x='486' y='48' width='28' height='16' rx='3' fill='#141E33' stroke='{C['cyan']}' stroke-width='1.2'/><circle cx='500' cy='56' r='4.5' fill='#0B1220' stroke='{C['cyan']}' stroke-width='1.4'/><circle cx='500' cy='56' r='1.6' fill='{C['cyan']}'/>")
    # feeder tray
    P.append(f"<rect x='150' y='128' width='112' height='390' rx='10' fill='#0C1626' stroke='{C['line']}' stroke-width='1.4'/>")
    P.append(f"<text x='206' y='120' text-anchor='middle' font-size='10' letter-spacing='3' fill='{C['mut']}' font-family='Consolas,monospace'>FEEDER A</text>")
    for i, spec in enumerate(PART_SPECS):
        fy2 = FEED[i][1]
        P.append(f"<rect x='172' y='{fy2 - 21:.0f}' width='68' height='42' rx='6' fill='#0A1322' stroke='#1E3350' stroke-width='1' stroke-dasharray='3 3'/>")
        P.append(f"<text x='206' y='{fy2 + 32:.0f}' text-anchor='middle' font-size='8' fill='{C['mut']}' font-family='Consolas,monospace'>{spec['pid']}</text>")
    # PCB
    P.append(f"<rect x='620' y='140' width='285' height='330' rx='10' fill='{C['pcb']}' stroke='#1C5A4C' stroke-width='1.6'/>")
    P.append(f"<text x='762' y='132' text-anchor='middle' font-size='10' letter-spacing='3' fill='{C['mut']}' font-family='Consolas,monospace'>TARGET PCB</text>")
    P.append(f"<text x='762' y='160' text-anchor='middle' font-size='8.5' fill='#6EE7B7' opacity='0.65' font-family='Consolas,monospace'>ADX TESTBOARD · REV C · SIM</text>")
    traces = [(695, 215, 695, 295), (815, 215, 815, 295), (715, 195, 795, 195), (715, 315, 795, 315), (695, 335, 745, 405), (815, 335, 768, 405)]
    for x1, y1, x2, y2 in traces:
        P.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{C['copper']}' stroke-width='1.5' opacity='0.35'/>")
        P.append(f"<circle cx='{x2}' cy='{y2}' r='2.4' fill='{C['copper']}' opacity='0.5'/>")
    for i, (sx, sy2) in enumerate(SOCK):
        P.append(f"<rect x='{sx - 17:.0f}' y='{sy2 - 15:.0f}' width='34' height='30' rx='5' fill='none' stroke='#2E7A66' stroke-width='1.3' stroke-dasharray='4 3'/>")
        P.append(f"<text x='{sx:.0f}' y='{sy2 - 20:.0f}' text-anchor='middle' font-size='8' fill='#5EEAD4' opacity='0.7' font-family='Consolas,monospace'>S{i + 1}</text>")
    # parts
    for p in s["parts"]:
        if p["loc"] == "feeder":
            P.append(glyph(p["kind"], p["pos"][0], p["pos"][1]))
        elif p["loc"] == "dropped":
            P.append(glyph(p["kind"], p["pos"][0], p["pos"][1], ang=37))
            P.append(f"<circle cx='{p['pos'][0]:.0f}' cy='{p['pos'][1]:.0f}' r='15' fill='none' stroke='{C['warn']}' stroke-width='1.4' stroke-dasharray='3 3'/>")
        elif p["loc"] == "placed":
            P.append(glyph(p["kind"], p["pos"][0], p["pos"][1]))
            col = C["ok"] if p["ok"] else (C["bad"] if p["ok"] is False else C["warn"])
            dash = "" if p["ok"] is not None else "stroke-dasharray='3 3'"
            P.append(f"<circle cx='{p['pos'][0]:.0f}' cy='{p['pos'][1]:.0f}' r='16' fill='none' stroke='{col}' stroke-width='1.6' {dash} opacity='0.9'/>")
    # planned path
    if ov.get("path") and s["path"]:
        pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in s["path"])
        off = -(t * 40) % 24
        P.append(f"<polyline points='{pts}' fill='none' stroke='{C['blue']}' stroke-width='1.6' stroke-dasharray='6 6' stroke-dashoffset='{off:.1f}' opacity='0.75'/>")
        for x, y in s["path"][1:]:
            P.append(f"<path d='M{x:.0f} {y - 5:.0f} L{x + 5:.0f} {y:.0f} L{x:.0f} {y + 5:.0f} L{x - 5:.0f} {y:.0f} Z' fill='none' stroke='{C['blue']}' stroke-width='1.3' opacity='0.85'/>")
    # trail
    if ov.get("trail") and len(s["trail"]) > 2:
        pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in s["trail"])
        P.append(f"<polyline points='{pts}' fill='none' stroke='{C['cyan']}' stroke-width='2' opacity='0.22' stroke-linecap='round'/>")
    # arm
    gx, gy = s["grip"]
    ex, ey = s["elbow"]
    wa = s["wa"]
    dx, dy = math.cos(wa), math.sin(wa)
    nx, ny = -dy, dx
    P.append(f"<line x1='{BASE[0]}' y1='{BASE[1] + 6}' x2='{ex:.1f}' y2='{ey + 6:.1f}' stroke='#000' stroke-width='18' stroke-linecap='round' opacity='0.30'/>")
    P.append(f"<line x1='{ex:.1f}' y1='{ey + 6:.1f}' x2='{gx:.1f}' y2='{gy + 6:.1f}' stroke='#000' stroke-width='13' stroke-linecap='round' opacity='0.28'/>")
    P.append(f"<circle cx='{BASE[0]}' cy='{BASE[1]}' r='23' fill='#1E293B' stroke='{C['steel']}' stroke-width='2'/>")
    for a in range(4):
        bx = BASE[0] + 14 * math.cos(a * math.pi / 2 + 0.4)
        by = BASE[1] + 14 * math.sin(a * math.pi / 2 + 0.4)
        P.append(f"<circle cx='{bx:.1f}' cy='{by:.1f}' r='2.2' fill='#0B1220' stroke='{C['mut']}' stroke-width='1'/>")
    P.append(f"<line x1='{BASE[0]}' y1='{BASE[1]}' x2='{ex:.1f}' y2='{ey:.1f}' stroke='url(#armG)' stroke-width='16' stroke-linecap='round'/>")
    P.append(f"<line x1='{BASE[0]}' y1='{BASE[1]}' x2='{ex:.1f}' y2='{ey:.1f}' stroke='{C['cyan']}' stroke-width='2.5' stroke-linecap='round' opacity='0.35'/>")
    P.append(f"<line x1='{ex:.1f}' y1='{ey:.1f}' x2='{gx:.1f}' y2='{gy:.1f}' stroke='url(#armG)' stroke-width='11' stroke-linecap='round'/>")
    P.append(f"<circle cx='{ex:.1f}' cy='{ey:.1f}' r='9' fill='#0B1220' stroke='{C['cyan']}' stroke-width='2' filter='url(#glow)'/>")
    P.append(f"<circle cx='{ex:.1f}' cy='{ey:.1f}' r='2.5' fill='{C['cyan']}'/>")
    P.append(f"<circle cx='{gx:.1f}' cy='{gy:.1f}' r='6' fill='#0B1220' stroke='{C['steel']}' stroke-width='1.8'/>")
    gap = 5 + 9 * s["open"]
    for sgn in (-1, 1):
        x1, y1 = gx - dx * 2 + nx * gap * sgn, gy - dy * 2 + ny * gap * sgn
        x2, y2 = gx + dx * 12 + nx * gap * sgn, gy + dy * 12 + ny * gap * sgn
        P.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{C['steel']}' stroke-width='4.5' stroke-linecap='round'/>")
        P.append(f"<circle cx='{x2:.1f}' cy='{y2:.1f}' r='2' fill='{C['mag']}' opacity='0.9'/>")
    if s["held"]:
        kind = next(p["kind"] for p in s["parts"] if p["pid"] == s["held"])
        P.append(glyph(kind, gx + dx * 8, gy + dy * 8, ang=math.degrees(wa), scale=0.9))
    # force vector
    if ov.get("force") and s["ph"] == "INSERT" and s["force"] > 0.2:
        fl = 8 + s["force"] * 4
        col = C["bad"] if s["force"] > s["limit"] * 0.92 else C["warn"]
        P.append(f"<line x1='{gx:.1f}' y1='{gy - 14:.1f}' x2='{gx:.1f}' y2='{gy - 14 - fl:.1f}' stroke='{col}' stroke-width='2.5'/>")
        P.append(f"<path d='M{gx - 4:.1f} {gy - 18 - fl:.1f} L{gx:.1f} {gy - 12 - fl:.1f} L{gx + 4:.1f} {gy - 18 - fl:.1f}' fill='none' stroke='{col}' stroke-width='2.5'/>")
        P.append(f"<text x='{gx + 8:.1f}' y='{gy - 16 - fl:.1f}' font-size='10' fill='{col}' font-family='Consolas,monospace'>{s['force']:.1f} N</text>")
    # detections
    if ov.get("det"):
        for d in s["dets"]:
            col = C["warn"] if d["occ"] else C["cyan"]
            x, y = d["x"], d["y"]
            dash = "stroke-dasharray='4 3'" if d["occ"] else ""
            for cx2, cy2, dx2, dy2 in [(x - 24, y - 20, 1, 1), (x + 24, y - 20, -1, 1), (x - 24, y + 20, 1, -1), (x + 24, y + 20, -1, -1)]:
                P.append(f"<path d='M{cx2 + 8 * dx2:.0f} {cy2:.0f} L{cx2:.0f} {cy2:.0f} L{cx2:.0f} {cy2 + 8 * dy2:.0f}' fill='none' stroke='{col}' stroke-width='1.6' {dash} opacity='0.9'/>")
            lbl = f"{d['pid']} {d['conf']:.2f}" + (" · OCC" if d["occ"] else "")
            P.append(f"<rect x='{x - 30:.0f}' y='{y - 34:.0f}' width='{len(lbl) * 5.6 + 8:.0f}' height='12' rx='3' fill='#0B1322' opacity='0.9'/>")
            P.append(f"<text x='{x - 26:.0f}' y='{y - 25:.0f}' font-size='8.5' fill='{col}' font-family='Consolas,monospace'>{lbl}</text>")
    # verify flash + callout
    if s["flash"]:
        f = s["flash"]
        r = 14 + f["age"] * 26
        op = max(0.0, 1 - f["age"] / 1.2) * 0.8
        P.append(f"<circle cx='{f['x']:.0f}' cy='{f['y']:.0f}' r='{r:.1f}' fill='none' stroke='{f['col']}' stroke-width='2.5' opacity='{op:.2f}'/>")
    if s["callout"]:
        c = s["callout"]
        P.append(f"<line x1='{c['x'] + 14:.0f}' y1='{c['y'] - 14:.0f}' x2='{c['x'] + 34:.0f}' y2='{c['y'] - 34:.0f}' stroke='{c['col']}' stroke-width='1.2' opacity='0.8'/>")
        P.append(f"<text x='{c['x'] + 37:.0f}' y='{c['y'] - 37:.0f}' font-size='11' font-weight='700' fill='{c['col']}' font-family='Consolas,monospace'>{c['text']}</text>")
    # tactile inset
    if ov.get("tac"):
        P.append(f"<rect x='18' y='468' width='140' height='134' rx='9' fill='#0B1322' stroke='{C['line']}' stroke-width='1.2' opacity='0.96'/>")
        P.append(f"<text x='30' y='486' font-size='8.5' letter-spacing='2' fill='{C['mut']}' font-family='Consolas,monospace'>TACTILE · N</text>")
        for f in range(2):
            P.append(f"<text x='{44 + f * 62}' y='500' font-size='8' fill='{C['dim']}' font-family='Consolas,monospace'>{'L' if f == 0 else 'R'}</text>")
            for r in range(4):
                for cc in range(2):
                    v = s["tac"][f * 4 + r] * (1.0 if cc == 0 else 0.85)
                    x = 32 + f * 62 + cc * 17
                    y = 506 + r * 17
                    P.append(f"<rect x='{x}' y='{y}' width='14' height='14' rx='3' fill='{taxel_color(v)}' stroke='#122036' stroke-width='1'/>")
        P.append(f"<text x='30' y='592' font-size='7.5' fill='{C['mut']}' font-family='Consolas,monospace'>0.0 ─ taxel load ─ 1.0</text>")
    # force gauge inset
    if ov.get("force"):
        P.append(f"<rect x='906' y='452' width='78' height='150' rx='9' fill='#0B1322' stroke='{C['line']}' stroke-width='1.2' opacity='0.96'/>")
        P.append(f"<text x='945' y='470' text-anchor='middle' font-size='8.5' letter-spacing='2' fill='{C['mut']}' font-family='Consolas,monospace'>Fz</text>")
        bh = 96.0
        frac = clamp(s["force"] / 12.0, 0.0, 1.0)
        P.append(f"<rect x='930' y='{482 + bh * (1 - frac):.1f}' width='18' height='{bh * frac:.1f}' rx='3' fill='url(#forceG)'/>")
        P.append(f"<rect x='930' y='482' width='18' height='{bh:.0f}' rx='3' fill='none' stroke='#1E3350' stroke-width='1.2'/>")
        ly = 482 + bh * (1 - clamp(s["limit"] / 12.0, 0, 1))
        P.append(f"<line x1='926' y1='{ly:.1f}' x2='952' y2='{ly:.1f}' stroke='{C['bad']}' stroke-width='1.6' stroke-dasharray='3 2'/>")
        P.append(f"<text x='956' y='{ly + 3:.1f}' font-size='7.5' fill='{C['bad']}' font-family='Consolas,monospace'>{s['limit']:.0f}N</text>")
        P.append(f"<text x='945' y='594' text-anchor='middle' font-size='11' font-weight='700' fill='{C['hi']}' font-family='Consolas,monospace'>{s['force']:.2f} N</text>")
    # banner
    if s["estop"]:
        btext, bcol = "SAFE STOP — E-STOP ENGAGED", C["bad"]
    elif s["recover"] == "reseat":
        btext, bcol = f"RECOVERY · RE-SEAT {s['focus']} (retry {s['retries']} left)", C["warn"]
    elif s["recover"] == "regrasp":
        btext, bcol = f"RECOVERY · RE-GRASP {s['focus']}", C["warn"]
    elif s["ph"] == "RESCAN":
        btext, bcol = "ACTIVE RE-SCAN · OCCLUSION", C["warn"]
    elif s["ph"] == "COMPLETE":
        btext, bcol = "EPISODE COMPLETE · LOGGING KPIs", C["ok"]
    else:
        btext, bcol = f"{s['ph']} · {s['focus']} → S{s['socket'] + 1}", C["cyan"]
    bw = len(btext) * 7.2 + 26
    P.append(f"<rect x='{500 - bw / 2:.0f}' y='84' width='{bw:.0f}' height='24' rx='12' fill='#0B1322' stroke='{bcol}' stroke-width='1.3' opacity='0.95'/>")
    P.append(f"<text x='500' y='100' text-anchor='middle' font-size='11' font-weight='700' letter-spacing='1' fill='{bcol}' font-family='Consolas,monospace'>{btext}</text>")
    # HUD
    P.append(f"<text x='22' y='30' font-size='9' fill='{C['mut']}' font-family='Consolas,monospace'>CAM-01 · RGB-D 640×480 · SIM</text>")
    live = "⏹ E-STOP" if s["estop"] else ("● LIVE" if s["running"] else "⏸ PAUSED")
    lcol = C["bad"] if s["estop"] else (C["ok"] if s["running"] else C["warn"])
    lop = 0.55 + 0.45 * math.sin(t * 4) if s["running"] and not s["estop"] else 1.0
    P.append(f"<text x='978' y='30' text-anchor='end' font-size='10' font-weight='700' fill='{lcol}' opacity='{lop:.2f}' font-family='Consolas,monospace'>{live}</text>")
    P.append(f"<text x='978' y='46' text-anchor='end' font-size='9' fill='{C['mut']}' font-family='Consolas,monospace'>t {fmt_clock(t)} · frame {s['frame']:06d}</text>")
    P.append(f"<text x='500' y='604' text-anchor='middle' font-size='8.5' letter-spacing='2' fill='{C['mut']}' font-family='Consolas,monospace'>SCARA-DEX ARM · 2-LINK PLANAR · SIMPLIFIED CPU PHYSICS</text>")
    for cx2, cy2, dx2, dy2 in [(10, 10, 1, 1), (990, 10, -1, 1), (10, 610, 1, -1), (990, 610, -1, -1)]:
        P.append(f"<path d='M{cx2 + 14 * dx2} {cy2} L{cx2} {cy2} L{cx2} {cy2 + 14 * dy2}' fill='none' stroke='{C['cyan']}' stroke-width='1.6' opacity='0.5'/>")
    if s["estop"]:
        P.append("<rect width='1000' height='620' rx='12' fill='#F43F5E' opacity='0.07'/>")
        P.append(f"<rect x='4' y='4' width='992' height='612' rx='10' fill='none' stroke='{C['bad']}' stroke-width='3'/>")
        P.append(f"<text x='500' y='330' text-anchor='middle' font-size='34' font-weight='800' letter-spacing='6' fill='{C['bad']}' opacity='0.85' font-family='Consolas,monospace' transform='rotate(-14 500 330)'>SAFE STOP</text>")
    P.append("</svg>")
    return "".join(P)

# ----------------------------------------------------------------------------
# Analytics (real computations on logged data)
# ----------------------------------------------------------------------------
def kpis(eng: Engine) -> dict:
    pl = eng.placements
    n = len(pl)
    succ = float(np.mean([p["ok"] for p in pl])) if n else 0.0
    oks = [p["final_mm"] for p in pl if p["ok"]]
    err = float(np.mean(oks)) if oks else 0.0
    cyc = float(np.mean([e["cycle_s"] for e in eng.episodes])) if eng.episodes else 0.0
    actual_ok = [p for p in pl if p["raw_mm"] <= p["tol"]]
    fp = sum(1 for p in actual_ok if p["meas_mm"] > p["tol"]) / max(1, len(actual_ok))
    return {"n": n, "succ": succ, "err": err, "cycle": cyc, "fp": float(fp),
            "safety": eng.safety_count, "recov": eng.recovery_count,
            "phr": (3600.0 / cyc * 5.0) if cyc > 0 else 0.0}

def boot_ci(vals: list, iters: int = 400) -> tuple:
    if not vals:
        return (0.0, 0.0)
    a = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(123)
    means = rng.choice(a, size=(iters, len(a)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))

def gate_rows(k: dict) -> list:
    return [
        {"name": "Insertion success", "val": k["succ"], "thr": f"≥ {GATES['success_min']:.2f}", "ok": k["succ"] >= GATES["success_min"], "fmt": f"{k['succ'] * 100:.1f}%"},
        {"name": "False-positive rate", "val": k["fp"], "thr": f"≤ {GATES['fp_max']:.2f}", "ok": k["fp"] <= GATES["fp_max"], "fmt": f"{k['fp'] * 100:.2f}%"},
        {"name": "Mean placement error", "val": k["err"], "thr": f"≤ {GATES['err_mean_max']:.2f} mm", "ok": k["err"] <= GATES["err_mean_max"], "fmt": f"{k['err']:.3f} mm"},
        {"name": "Mean cycle time", "val": k["cycle"], "thr": f"≤ {GATES['cycle_max']:.0f} s", "ok": k["cycle"] <= GATES["cycle_max"], "fmt": f"{k['cycle']:.1f} s"},
    ]

def ablation_rows(eng: Engine) -> list:
    pl = eng.placements
    orc = [p for p in pl if p["oracle"]]
    nsy = [p for p in pl if not p["oracle"]]
    def sr(x): return float(np.mean([p["ok"] for p in x])) if x else 0.0
    def er(x):
        v = [p["final_mm"] for p in x if p["ok"]]
        return float(np.mean(v)) if v else 0.0
    nr_ok = [(not p["missed"]) and (not p["dropped"]) and (p["raw_mm"] <= p["tol"]) for p in nsy]
    nr = float(np.mean(nr_ok)) if nr_ok else 0.0
    tol = eng.cfg.tol
    rnd = clamp(tol / 1.0, 0.0, 1.0)
    rows = [
        ("Oracle perception (ground truth)", len(orc), sr(orc), er(orc)),
        ("Noisy perception · no recovery", len(nsy), nr, None),
        ("Noisy perception + recovery (live)", len(nsy), sr(nsy), er(nsy)),
        ("Uniform-random placer (analytic)", None, rnd, None),
    ]
    return [{"name": n, "n": cnt, "succ": s, "err": e, "lift": s - rnd} for n, cnt, s, e in rows]

def worst_rows(eng: Engine) -> list:
    pl = sorted(eng.placements, key=lambda p: p["final_mm"], reverse=True)[:8]
    fixes = {"perception miss": ("data / perception", "add multi-view re-scan; raise depth exposure"),
             "slip/drop": ("model / control", "raise grip force margin; friction-aware grasp"),
             "wrong object": ("data / recognition", "tighten class threshold; add shape check"),
             "misalignment": ("rule / planner", "spiral search radius 0.4→0.6 mm"),
             "jam / force": ("threshold / force", "lower admittance gain; slower insertion"),
             "misseat": ("threshold / tolerance", "re-seat policy already applied; verify coplanarity"),
             "timeout": ("rule / watchdog", "extend budget or split phase")}
    out = []
    for p in pl:
        cat, fix = fixes.get(p["cause"], ("threshold / tolerance", "review tolerance vs process capability"))
        out.append({"ep": p["ep"], "part": p["part"], "raw": p["raw_mm"], "final": p["final_mm"],
                    "ok": p["ok"], "cause": p["cause"] or "nominal", "cat": cat, "fix": fix})
    return out

def verify_chain(entries: list) -> tuple:
    prev = "GENESIS"
    for e in entries:
        h = sha(f"{prev}|{e['seq']}|{e['t']:.3f}|{e['ep']}|{e['type']}|{e['detail']}")
        if h != e["hash"] or e["prev"] != prev:
            return (False, e["seq"], prev)
        prev = e["hash"]
    return (True, -1, prev)

# ----------------------------------------------------------------------------
# Export builders
# ----------------------------------------------------------------------------
def episodes_csv(eng: Engine) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "ts", "outcome", "parts_ok", "cycle_s", "err_mean_mm", "err_max_mm",
                "recoveries", "noise", "difficulty", "oracle", "fault", "seed"])
    for e in eng.episodes:
        w.writerow([e["id"], e["ts"], e["outcome"], e["parts_ok"], e["cycle_s"], e["err_mean"],
                    e["err_max"], e["recoveries"], e["noise"], e["difficulty"], e["oracle"], e["fault"], e["seed"]])
    return buf.getvalue()

def metrics_payload(eng: Engine) -> dict:
    k = kpis(eng)
    lo, hi = boot_ci([p["ok"] for p in eng.placements])
    return {"meta": {"app": "AssemblyDex AI", "version": APP_VERSION, "mode": "SIMULATION ONLY",
                     "generated": utcnow(), "run_id": RUN_ID},
            "config": asdict(eng.cfg),
            "kpis": {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in k.items()},
            "success_ci95": [round(lo, 4), round(hi, 4)],
            "gates": [{"name": g["name"], "value": round(g["val"], 4), "pass": g["ok"]} for g in gate_rows(k)],
            "ablation": [{"name": r["name"], "n": r["n"], "success": round(r["succ"], 4)} for r in ablation_rows(eng)],
            "episodes": eng.episodes[-60:],
            "audit": {"length": len(eng.audit), "head": eng.audit[-1]["hash"] if eng.audit else "GENESIS"}}

def metrics_md(eng: Engine) -> str:
    k = kpis(eng)
    lo, hi = boot_ci([p["ok"] for p in eng.placements])
    lines = [f"# AssemblyDex AI — Evaluation Report ({APP_VERSION})",
             f"Generated {utcnow()} · run {RUN_ID} · **SIMULATION ONLY**", "",
             "## Gates", "| Metric | Value | Threshold | Result |", "|---|---|---|---|"]
    for g in gate_rows(k):
        lines.append(f"| {g['name']} | {g['fmt']} | {g['thr']} | {'PASS' if g['ok'] else 'FAIL'} |")
    lines += ["", f"Insertion success 95% bootstrap CI: **[{lo * 100:.1f}%, {hi * 100:.1f}%]** (n={k['n']})", "",
              "## Ablations", "| Variant | n | Success | Lift vs random |", "|---|---|---|---|"]
    for r in ablation_rows(eng):
        lines.append(f"| {r['name']} | {r['n'] or '—'} | {r['succ'] * 100:.1f}% | {r['lift'] * 100:+.1f} pp |")
    lines += ["", "## Limitations", "Simplified planar physics; synthetic sensors; no hardware I/O; see Guide tab."]
    return "\n".join(lines)

def report_html(eng: Engine) -> str:
    k = kpis(eng)
    gates = "".join(f"<tr><td>{esc(g['name'])}</td><td>{esc(g['fmt'])}</td><td>{esc(g['thr'])}</td><td style='color:{'#0a7d4f' if g['ok'] else '#c02646'};font-weight:700'>{'PASS' if g['ok'] else 'FAIL'}</td></tr>" for g in gate_rows(k))
    eps = "".join(f"<tr><td>{e['id']}</td><td>{e['outcome']}</td><td>{e['parts_ok']}/5</td><td>{e['cycle_s']} s</td><td>{e['err_mean']} mm</td><td>{e['recoveries']}</td><td>{esc(e['noise'])}</td></tr>" for e in eng.episodes[-25:])
    abl = "".join(f"<tr><td>{esc(r['name'])}</td><td>{r['n'] or '—'}</td><td>{r['succ'] * 100:.1f}%</td><td>{r['lift'] * 100:+.1f} pp</td></tr>" for r in ablation_rows(eng))
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>AssemblyDex AI Report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;color:#111;max-width:900px;margin:32px auto;padding:0 16px}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:28px;border-bottom:2px solid #0E7490;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #cbd5e1;padding:6px 9px;text-align:left}}
th{{background:#eef6f9}}.tag{{display:inline-block;background:#0E7490;color:#fff;padding:2px 10px;border-radius:10px;font-size:11px;letter-spacing:1px}}
@media print{{body{{margin:8mm}}}}</style></head><body>
<span class='tag'>SIMULATION ONLY</span> <span class='tag'>v{APP_VERSION}</span>
<h1>AssemblyDex AI — Precision Micro-Assembly Humanoid · Production Report</h1>
<p>Generated {utcnow()} · run {RUN_ID} · all data synthetic, seeded (seed {eng.cfg.seed}). No hardware was commanded.</p>
<h2>Acceptance gates</h2><table><tr><th>Metric</th><th>Value</th><th>Threshold</th><th>Result</th></tr>{gates}</table>
<h2>Ablations</h2><table><tr><th>Variant</th><th>n</th><th>Success</th><th>Lift vs random</th></tr>{abl}</table>
<h2>Recent episodes</h2><table><tr><th>EP</th><th>Outcome</th><th>Parts</th><th>Cycle</th><th>Mean err</th><th>Recoveries</th><th>Noise</th></tr>{eps}</table>
<h2>What this system will not do</h2>
<ul><li>Drive real hardware — simulation only, HAL reserved for later integration.</li>
<li>Use personal, proprietary or real production data.</li><li>Make network calls or require API keys.</li>
<li>Exceed joint / velocity / force limits — supervisor vetoes every tick.</li></ul>
<p style='color:#64748b;font-size:12px'>Audit chain: {len(eng.audit)} entries · head {eng.audit[-1]['hash'][:16] if eng.audit else 'GENESIS'}…</p>
</body></html>"""

# ----------------------------------------------------------------------------
# CSS — the console's own visual language (incl. custom scrollbars)
# ----------------------------------------------------------------------------
CSS = """
<style>
:root{color-scheme:dark}
html,body{background:#070C14}
body::before{content:"";position:fixed;inset:-12%;z-index:-2;pointer-events:none;
 background:radial-gradient(42% 38% at 18% 12%,rgba(14,116,144,.20),transparent 70%),
 radial-gradient(38% 34% at 86% 88%,rgba(232,121,249,.07),transparent 70%),
 radial-gradient(30% 30% at 70% 20%,rgba(96,165,250,.08),transparent 70%);
 animation:adx-drift 26s ease-in-out infinite alternate}
body::after{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;opacity:.05;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)'/%3E%3C/svg%3E")}
@keyframes adx-drift{to{transform:translate3d(2%,-2%,0) scale(1.05)}}
@keyframes adx-pulse{0%,100%{opacity:1}50%{opacity:.35}}
[data-testid="stAppViewContainer"]{background:transparent}
[data-testid="stHeader"]{background:transparent;height:auto}
#MainMenu,[data-testid="stAppDeployButton"],[data-testid="stStatusWidget"],footer{display:none;visibility:hidden}
.block-container{padding-top:.6rem;padding-bottom:2rem;max-width:1560px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0B1424 0%,#0A111E 100%);border-right:1px solid #14324A;min-width:302px;max-width:302px}
[data-testid="stSidebar"] *{scrollbar-color:#0E7490 #0B1322}
h1,h2,h3,h4,p,label,span,div{color:#E6EDF7}
[data-testid="stCaptionContainer"],.stMarkdown small{color:#7C8AA0}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0B1322;border-radius:8px}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#0E7490,#155E75);border-radius:8px;border:2px solid #0B1322}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#22D3EE,#0E7490)}
*{scrollbar-width:thin;scrollbar-color:#0E7490 #0B1322}
[data-baseweb="select"]>div{background:#0E1930;border-color:#1E3A5C;color:#E6EDF7}
[data-baseweb="select"]>div:hover{border-color:#22D3EE}
[data-baseweb="popover"] ul{background:#0E1930;border:1px solid #1E3A5C}
[data-baseweb="popover"] li{color:#CFE0F2}
[data-baseweb="popover"] li:hover{background:#123049;color:#22D3EE}
[data-baseweb="input"],[data-baseweb="base-input"]{background:#0E1930;border-color:#1E3A5C}
input{color:#E6EDF7}
[data-testid="stSlider"] [role="slider"]{background:#22D3EE;border-color:#22D3EE;box-shadow:0 0 10px rgba(34,211,238,.5)}
[data-testid="stSlider"]>div>div>div>div{background:#0E7490}
[data-testid="stToggle"] [aria-checked="true"]{background-color:#0891B2!important}
[data-testid="stWidgetLabel"] label{font-size:.8rem;color:#AFC3DA}
button[kind="secondary"],[data-testid="baseButton-secondary"]{background:#0E1930;border:1px solid #23405F;color:#CFE9F5;border-radius:9px;transition:all .15s}
button[kind="secondary"]:hover,[data-testid="baseButton-secondary"]:hover{border-color:#22D3EE;color:#22D3EE;box-shadow:0 0 14px rgba(34,211,238,.18)}
button[kind="primary"],[data-testid="baseButton-primary"]{background:linear-gradient(90deg,#22D3EE,#60A5FA);color:#051018;font-weight:700;border:none;border-radius:9px}
button[kind="primary"]:hover,[data-testid="baseButton-primary"]:hover{filter:brightness(1.12);color:#051018}
.st-key-estop button{background:linear-gradient(180deg,#7F1D2B,#B91C3C)!important;border:1px solid #F43F5E!important;color:#FFE4EA!important;font-weight:800;letter-spacing:1px;box-shadow:0 0 18px rgba(244,63,94,.35)}
.st-key-estop button:hover{filter:brightness(1.2);box-shadow:0 0 26px rgba(244,63,94,.55)}
[data-testid="stTabs"] [data-baseweb="tab"]{color:#8B93A7;font-weight:600}
[data-testid="stTabs"] [aria-selected="true"]{color:#22D3EE}
[data-baseweb="tab-highlight"]{background:#22D3EE}
[data-baseweb="tab-border"]{background:#14324A}
[data-testid="stAlert"]{background:#0E1930;border:1px solid #1E3A5C;border-radius:10px}
[data-testid="stDownloadButton"] button{width:100%}
.hero{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:10px 16px;margin-bottom:10px;
 background:linear-gradient(90deg,rgba(14,116,144,.16),rgba(13,21,34,.6) 55%);border:1px solid #14324A;border-radius:14px}
.brand-mark{filter:drop-shadow(0 0 8px rgba(34,211,238,.6))}
.hero-title{font-size:1.35rem;font-weight:800;letter-spacing:2px;line-height:1.1}
.hero-title em{font-style:normal;color:#22D3EE}
.hero-sub{font-size:.72rem;color:#8FA3BD;letter-spacing:1.5px;text-transform:uppercase}
.tag{display:inline-block;font-family:Consolas,monospace;font-size:.62rem;letter-spacing:1.5px;padding:3px 9px;border-radius:20px;border:1px solid;margin-left:6px}
.tag-red{color:#FDA4AF;border-color:#F43F5E;background:rgba(244,63,94,.10);animation:adx-pulse 2.4s infinite}
.tag-cyan{color:#67E8F9;border-color:#0E7490;background:rgba(14,116,144,.12)}
.tag-dim{color:#8FA3BD;border-color:#23405F;background:#0E1930}
.pipe{display:flex;align-items:stretch;gap:4px;flex-wrap:wrap;margin:2px 0 12px}
.pnode{flex:1;min-width:138px;background:#0D1726;border:1px solid #1B3A57;border-radius:11px;padding:8px 10px;position:relative;overflow:hidden}
.pnode::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px}
.pnode.ok::before{background:#34D399}.pnode.review::before{background:#F5A524}
.pnode.fail::before{background:#F43F5E}.pnode.idle::before{background:#3D5A7A}.pnode.info::before{background:#60A5FA}
.pidx{font-family:Consolas,monospace;font-size:.62rem;color:#6E8199}
.pname{font-size:.66rem;font-weight:800;letter-spacing:1.2px;color:#CFE0F2;display:block;margin:1px 0 3px}
.pstat{font-family:Consolas,monospace;font-size:.66rem;font-weight:700}
.pstat.ok{color:#6EE7B7}.pstat.review{color:#FCD34D}.pstat.fail{color:#FDA4AF}.pstat.idle{color:#6E8199}.pstat.info{color:#93C5FD}
.pbar{height:4px;background:#14213A;border-radius:4px;margin:5px 0 4px;overflow:hidden}
.pbar i{display:block;height:100%;background:linear-gradient(90deg,#0E7490,#22D3EE);border-radius:4px}
.pmeta{font-family:Consolas,monospace;font-size:.62rem;color:#8FA3BD}
.plink{align-self:center;flex:0 0 26px}
.pclock{flex:0 0 168px;background:#0D1726;border:1px solid #14324A;border-radius:11px;padding:8px 12px;font-family:Consolas,monospace}
.pclock .t{font-size:1.05rem;font-weight:800;color:#22D3EE}
.pclock .s{font-size:.62rem;color:#8FA3BD;letter-spacing:1px}
.viewport{border:1px solid #1B3A57;border-radius:14px;overflow:hidden;background:#070C14;
 box-shadow:inset 0 0 70px rgba(8,145,178,.07),0 12px 44px rgba(0,0,0,.5)}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:10px}
.kpi{background:#0D1726;border:1px solid #1B3A57;border-radius:11px;padding:9px 11px;min-width:0}
.kpi-label{font-size:.6rem;letter-spacing:1.6px;color:#8FA3BD;text-transform:uppercase;font-weight:700}
.kpi-val{font-family:Consolas,monospace;font-size:1.28rem;font-weight:800;color:#E6EDF7;line-height:1.25}
.kpi-val small{font-size:.7rem;color:#8FA3BD;font-weight:400}
.kpi-sub{font-family:Consolas,monospace;font-size:.62rem;color:#6E8199}
.panel{background:#0D1726;border:1px solid #1B3A57;border-radius:12px;padding:12px 14px;margin-bottom:10px}
.panel-h{font-size:.66rem;letter-spacing:2px;color:#8FA3BD;text-transform:uppercase;font-weight:800;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}
.chip{display:inline-block;font-family:Consolas,monospace;font-size:.64rem;font-weight:700;padding:2px 8px;border-radius:12px;border:1px solid;letter-spacing:.5px;white-space:nowrap}
.chip.ok{color:#6EE7B7;border-color:rgba(52,211,153,.5);background:rgba(52,211,153,.10)}
.chip.review{color:#FCD34D;border-color:rgba(245,165,36,.5);background:rgba(245,165,36,.10)}
.chip.fail{color:#FDA4AF;border-color:rgba(244,63,94,.5);background:rgba(244,63,94,.10)}
.chip.info{color:#93C5FD;border-color:rgba(96,165,250,.5);background:rgba(96,165,250,.10)}
.chip.dim{color:#8FA3BD;border-color:#23405F;background:#0E1930}
.chip.mut{color:#F0ABFC;border-color:rgba(232,121,249,.5);background:rgba(232,121,249,.10)}
.evrow{display:flex;gap:8px;align-items:baseline;padding:4px 0;border-bottom:1px dashed #14213A;font-size:.7rem}
.evrow .t{font-family:Consolas,monospace;color:#6E8199;flex:0 0 52px}
.evrow .d{color:#AFC3DA;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tbl-wrap{max-height:430px;overflow:auto;border:1px solid #1B3A57;border-radius:11px}
.tbl{width:100%;border-collapse:collapse;font-size:.73rem}
.tbl th{position:sticky;top:0;background:#0E1930;color:#8FA3BD;font-size:.6rem;letter-spacing:1.4px;text-transform:uppercase;text-align:left;padding:8px 10px;border-bottom:1px solid #1E3A5C;z-index:2}
.tbl td{padding:6px 10px;border-bottom:1px solid #10203A;color:#CFE0F2;font-family:Consolas,monospace;white-space:nowrap}
.tbl tr:nth-child(even) td{background:rgba(14,25,48,.45)}
.tbl tr:hover td{background:rgba(14,116,144,.12)}
.sec-h{font-size:.64rem;letter-spacing:2.4px;color:#22D3EE;text-transform:uppercase;font-weight:800;margin:14px 0 6px;border-bottom:1px solid #14324A;padding-bottom:4px}
.limits{background:rgba(244,63,94,.06);border:1px solid rgba(244,63,94,.35);border-radius:11px;padding:10px 12px;margin-top:14px}
.limits .h{font-size:.62rem;letter-spacing:1.8px;color:#FDA4AF;font-weight:800;margin-bottom:6px}
.limits li{font-size:.68rem;color:#D7B7BE;margin:3px 0;list-style:none}
.gate{background:#0D1726;border:1px solid #1B3A57;border-radius:11px;padding:10px 12px;text-align:center}
.gate .v{font-family:Consolas,monospace;font-size:1.25rem;font-weight:800}
.gate.pass .v{color:#6EE7B7}.gate.fail .v{color:#FDA4AF}
.gate .n{font-size:.6rem;letter-spacing:1.2px;color:#8FA3BD;text-transform:uppercase}
.gate .thr{font-family:Consolas,monospace;font-size:.62rem;color:#6E8199}
.footer{margin-top:18px;padding:10px 16px;border:1px solid #14324A;border-radius:11px;background:#0B1424;
 font-family:Consolas,monospace;font-size:.64rem;color:#6E8199;display:flex;gap:14px;flex-wrap:wrap;justify-content:space-between}
.insp-ev{font-family:Consolas,monospace;font-size:.68rem;color:#AFC3DA;padding:3px 0;border-bottom:1px dashed #14213A}
.minirow{display:flex;justify-content:space-between;font-family:Consolas,monospace;font-size:.66rem;color:#8FA3BD;padding:3px 0}
@media (max-width:1200px){.kpis{grid-template-columns:repeat(3,1fr)}.pclock{flex:1 1 100%}}
@media (max-width:640px){.kpis{grid-template-columns:repeat(2,1fr)}.hero-title{font-size:1.05rem}
 [data-testid="stSidebar"]{min-width:270px;max-width:290px}}
</style>
"""

# ----------------------------------------------------------------------------
# Live fragments (partial reruns — the "video" feed)
# ----------------------------------------------------------------------------
@st.fragment(run_every=0.25)
def pipe_fragment() -> None:
    eng: Engine = st.session_state.eng
    glyph_map = {"ok": "● OK", "review": "▲ REVIEW", "fail": "✕ FAIL", "idle": "○ IDLE", "info": "◆ ACTIVE"}
    nodes = []
    for i, s in enumerate(eng.stages):
        stt = s["status"]
        confw = int(clamp(s["conf"], 0, 1) * 100)
        nodes.append(f"<div class='pnode {stt}'><span class='pidx'>0{i + 1}</span><span class='pname'>{STAGE_SHORT[i]}</span>"
                     f"<span class='pstat {stt}'>{glyph_map.get(stt, '○')}</span>"
                     f"<div class='pbar'><i style='width:{confw}%'></i></div>"
                     f"<span class='pmeta'>{s['conf']:.2f} · {s['lat']:.2f} ms</span></div>")
        if i < 5:
            off = (eng.t * 30) % 22
            dots = "".join(f"<circle cx='{4 + ((off + k * 8) % 22):.1f}' cy='6' r='1.8' fill='{C['cyan']}' opacity='{0.9 - k * 0.28:.2f}'/>" for k in range(3))
            nodes.append(f"<div class='plink'><svg viewBox='0 0 26 12' width='26' height='12'>{dots}</svg></div>")
    mode = "E-STOP" if eng.estop else ("RUN" if eng.running else "PAUSE")
    clock = (f"<div class='pclock'><div class='t'>{fmt_clock(eng.t)}</div>"
             f"<div class='s'>{eng.ep_id} · PART {min(eng.part_idx + 1, 5)}/5 · {mode}</div>"
             f"<div class='s'>120 Hz · {eng.fps:.0f} fps · budget {LAT_BUDGET_MS:.0f} ms</div></div>")
    st.markdown(f"<div class='pipe'>{''.join(nodes)}{clock}</div>", unsafe_allow_html=True)

@st.fragment(run_every=0.1)
def live_fragment() -> None:
    eng: Engine = st.session_state.eng
    cfg = read_cfg()
    for f in ("noise", "difficulty", "tol", "force_limit", "retries", "randomize", "oracle", "fault"):
        setattr(eng.cfg, f, getattr(cfg, f))
    eng.cfg.retries = int(cfg.retries)
    now = time.perf_counter()
    dt = clamp(now - getattr(eng, "_last_wall", now), 0.0, 0.5)
    eng._last_wall = now
    if dt > 0.001:
        eng.fps = 0.9 * eng.fps + 0.1 * (1.0 / dt)
    if eng.running and not eng.estop:
        if dt > 0.8:
            eng.drops_ticks += 1
        t0 = time.perf_counter()
        eng.step(dt * cfg.speed)
        snap = eng.snapshot()
        scene = render_scene(snap, cfg.overlays)
        eng.tick_ms = 0.85 * eng.tick_ms + 0.15 * (time.perf_counter() - t0) * 1000.0
    else:
        snap = eng.snapshot()
        scene = render_scene(snap, cfg.overlays)
    st.markdown(f"<div class='viewport'>{scene}</div>", unsafe_allow_html=True)
    st.caption("Digital twin · top-down orthographic · synthetic geometry · every overlay is computed from live state, not prerecorded.")
    k = kpis(eng)
    gcol = C["ok"] if k["succ"] >= GATES["success_min"] else C["warn"]
    err_spark = spark_svg(list(eng.err_hist), 140, 34, C["cyan"], ref=eng.cfg.tol)
    cyc_spark = spark_svg(list(eng.cycle_hist), 140, 34, C["blue"])
    last_safety = next((e["type"] for e in reversed(eng.events) if e["type"] in ("FORCE_LIMIT", "E_STOP", "TIMEOUT")), "none")
    cards = f"""<div class='kpis'>
<div class='kpi'><div class='kpi-label'>Insertion success</div>{gauge_svg(k['succ'], gcol, 116)}<div class='kpi-sub'>n={k['n']} placements</div></div>
<div class='kpi'><div class='kpi-label'>Placement error</div><div class='kpi-val'>{k['err']:.3f}<small> mm</small></div>{err_spark}<div class='kpi-sub'>tol {eng.cfg.tol:.2f} mm (dashed)</div></div>
<div class='kpi'><div class='kpi-label'>Cycle time</div><div class='kpi-val'>{k['cycle']:.1f}<small> s</small></div>{cyc_spark}<div class='kpi-sub'>{k['phr']:.0f} parts/hr</div></div>
<div class='kpi'><div class='kpi-label'>Safety events</div><div class='kpi-val' style='color:{C['warn'] if k['safety'] else C['ok']}'>{k['safety']}</div><div class='kpi-sub'>last: {esc(last_safety)}</div><div class='kpi-sub'>supervisor: every tick</div></div>
<div class='kpi'><div class='kpi-label'>Recoveries</div><div class='kpi-val' style='color:{C['mag']}'>{k['recov']}</div><div class='kpi-sub'>FP rate {k['fp'] * 100:.2f}%</div><div class='kpi-sub'>retry budget {eng.cfg.retries}</div></div>
</div>"""
    st.markdown(cards, unsafe_allow_html=True)

@st.fragment(run_every=0.3)
def telem_fragment() -> None:
    eng: Engine = st.session_state.eng
    sel = st.session_state.get("insp_in", "Auto (follow FSM)")
    idx = PH_STAGE.get(eng.ph, 5) if sel.startswith("Auto") else int(sel[:2]) - 1
    s = eng.stages[idx]
    stt = s["status"]
    gmap = {"ok": "● OK", "review": "▲ REVIEW", "fail": "✕ FAIL", "idle": "○ IDLE"}
    ev_html = "".join(f"<div class='insp-ev'>▸ {esc(x)}</div>" for x in s["ev"])
    lat_ok = s["lat"] < LAT_BUDGET_MS
    head = (f"<div class='panel-h'><span>Stage inspector · 0{idx + 1}</span>"
            f"{chip(gmap.get(stt, stt), stt if stt in gmap else 'dim')}</div>")
    body = (f"<div style='font-weight:800;font-size:.9rem'>{STAGE_NAMES[idx]}</div>"
            f"<div style='font-size:.66rem;color:#8FA3BD;letter-spacing:1px;margin-bottom:6px'>capability: {STAGE_CAP[idx]} {chip(s['label'], 'mut' if 'ESTIMATED' in s['label'] else 'info')}</div>"
            f"<div class='pbar'><i style='width:{int(clamp(s['conf'], 0, 1) * 100)}%'></i></div>"
            f"<div class='minirow'><span>confidence {s['conf']:.2f}</span><span>latency {s['lat']:.2f} ms {'✓' if lat_ok else '✕'} / {LAT_BUDGET_MS:.0f} ms</span></div>"
            f"{ev_html}")
    minis = "".join(f"<div class='minirow'><span>0{j + 1} {STAGE_SHORT[j]}</span>{chip(gmap.get(x['status'], '○'), x['status'] if x['status'] in gmap else 'dim')}</div>"
                    for j, x in enumerate(eng.stages) if j != idx)
    st.markdown(f"<div class='panel'>{head}{body}<div style='margin-top:8px'>{minis}</div></div>", unsafe_allow_html=True)
    ev_kind = {"DEFECT": "fail", "DROP": "fail", "E_STOP": "fail", "FORCE_LIMIT": "review",
               "OCCLUSION": "review", "RECOVER": "mut", "RESCAN_OK": "info", "VERIFY_OK": "ok",
               "EPISODE_DONE": "ok", "EPISODE_START": "info", "GRASP": "info", "PERCEPT_MISS": "fail",
               "TIMEOUT": "fail", "RESET": "dim"}
    rows = "".join(f"<div class='evrow'><span class='t'>{fmt_clock(e['t'])}</span>{chip(e['type'], ev_kind.get(e['type'], 'dim'))}<span class='d'>{esc(e['detail'])}</span></div>"
                   for e in list(eng.events)[-8:][::-1])
    st.markdown(f"<div class='panel'><div class='panel-h'><span>Live event feed</span>{chip('HASH-CHAINED', 'info')}</div>{rows}</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar — permanently visible control deck (all live)
# ----------------------------------------------------------------------------
def cb_reseed() -> None:
    if guard("reseed", "Reseed & rebuild"):
        st.session_state.do_rebuild = True

def cb_randseed() -> None:
    if guard("reseed", "Randomize seed"):
        st.session_state.seed_in = int(np.random.default_rng().integers(1, 99999))
        st.session_state.do_rebuild = True

def cb_demo() -> None:
    s = st.session_state
    s.fault_in, s.speed_in, s.noise_in, s.diff_in = "Demo script", 1.0, "Medium", "Nominal"
    s.tol_in, s.retry_in, s.oracle_in = 0.35, 2, False
    eng: Engine = s.eng
    eng.soft_reset()
    flash("Demo restarted — watch for the 1 mm connector defect and autonomous re-seat.", "🎬")

def sidebar(eng: Engine) -> None:
    with st.sidebar:
        st.markdown("<div class='sec-h'>Operator</div>", unsafe_allow_html=True)
        st.selectbox("Role (service-layer RBAC)", list(ROLE_RANK.keys()), index=2, key="role_in",
                     help="Viewer: watch · Analyst: export/stress · Approver: reset/reseed/E-STOP release · Admin: tamper drill. E-STOP engage is always allowed.")
        st.markdown("<div class='sec-h'>Motion & task</div>", unsafe_allow_html=True)
        st.slider("Simulation speed", 0.25, 4.0, 1.0, 0.25, key="speed_in", format="%.2f×",
                  help="Time multiplier on the fixed 120 Hz control loop. Physics stays deterministic per seed.")
        st.selectbox("Difficulty", DIFFS, key="diff_in",
                     help="Nominal σ≈0.11 mm · Tight σ≈0.17 mm · Adversarial σ≈0.26 mm + wrong-object & slip risk.")
        st.selectbox("Fault injection", FAULTS, key="fault_in",
                     help="Injected every episode from the next one. 'Demo script' rotates: 1 mm misalign → clean → occlusion → drop.")
        st.slider("Placement tolerance", 0.05, 1.0, 0.35, 0.05, key="tol_in", format="%.2f mm",
                  help="Quality-verification threshold. The 1 mm connector fault fails any tolerance below 1 mm — then recovery kicks in.")
        st.slider("Max recovery retries / part", 0, 3, 2, 1, key="retry_in",
                  help="Bounded retry budget for re-seat / re-grasp. 0 disables autonomous recovery (watch failures stick).")
        st.markdown("<div class='sec-h'>Physics & perception</div>", unsafe_allow_html=True)
        st.select_slider("Sensor noise", ["Low", "Medium", "High"], value="Medium", key="noise_in",
                         help="Depth σ, detection confidence, placement σ and perception-miss risk scale with noise.")
        st.slider("Grip / insertion force limit", 2.0, 12.0, 6.0, 0.5, key="force_in", format="%.1f N",
                  help="Safety supervisor clamps Fz every tick; exceeding it triggers admittance back-off + a safety event.")
        st.toggle("Domain randomization", True, key="rand_in",
                  help="Per-episode lighting hue, friction μ, pose jitter and extra placement variance.")
        st.toggle("Oracle perception (ground truth)", False, key="oracle_in",
                  help="Debug mode: perfect poses, σ×0.35, no occlusion misses. Compare against noisy mode in Evaluation.")
        st.markdown("<div class='sec-h'>Viewport overlays</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.toggle("Detections", True, key="ov_det")
            st.toggle("Planned path", True, key="ov_path")
            st.toggle("Motion trail", True, key="ov_trail")
        with c2:
            st.toggle("Tactile map", True, key="ov_tac")
            st.toggle("Force gauge", True, key="ov_force")
        st.markdown("<div class='sec-h'>Seed & reset</div>", unsafe_allow_html=True)
        st.number_input("Randomization seed", 1, 99999, 7, 1, key="seed_in",
                        help="Same seed ⇒ identical history, faults and outcomes. Applied on Reseed.")
        b1, b2 = st.columns(2)
        with b1:
            st.button("↺ Reseed & rebuild", key="reseedbtn", on_click=cb_reseed, use_container_width=True)
        with b2:
            st.button("🎲 Random seed", key="randseedbtn", on_click=cb_randseed, use_container_width=True)
        st.markdown("<div class='sec-h'>Export (Analyst+)</div>", unsafe_allow_html=True)
        if permit("export"):
            st.download_button("⬇ Episodes CSV", episodes_csv(eng), "assemblydex_episodes.csv", "text/csv", key="dl_csv", use_container_width=True)
            st.download_button("⬇ Full report JSON", json.dumps(metrics_payload(eng), indent=2), "assemblydex_report.json", "application/json", key="dl_json", use_container_width=True)
        else:
            st.button("⬇ Export (locked)", disabled=True, use_container_width=True)
            st.caption("Switch role to Analyst or higher to export.")
        st.markdown("""<div class='limits'><div class='h'>✕ WHAT THIS SYSTEM WILL NOT DO</div>
<li>✕ Drive real hardware — simulation only (HAL reserved)</li>
<li>✕ Use personal / proprietary / real production data</li>
<li>✕ Make network calls or require API keys</li>
<li>✕ Exceed joint · velocity · force limits (vetoed each tick)</li>
<li>✕ Hide failures — every defect is logged & hash-chained</li></div>""", unsafe_allow_html=True)
        st.caption(f"run {RUN_ID} · logs/app.log · v{APP_VERSION}")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
def header(eng: Engine) -> None:
    left, right = st.columns([1.5, 1.0], gap="small")
    with left:
        st.markdown(f"""<div class='hero'>
<svg class='brand-mark' width='40' height='40' viewBox='0 0 40 40'><path d='M20 2 L36 11 V29 L20 38 L4 29 V11 Z' fill='none' stroke='#22D3EE' stroke-width='2'/><path d='M12 27 L17 17 L24 21 L29 12' fill='none' stroke='#E879F9' stroke-width='2.4' stroke-linecap='round'/><circle cx='29' cy='12' r='3' fill='#22D3EE'/><circle cx='12' cy='27' r='2.4' fill='#9FB4CC'/></svg>
<div><div class='hero-title'>ASSEMBLY<em>DEX</em> AI</div><div class='hero-sub'>Precision Micro-Assembly Humanoid · Digital-Twin Console</div></div>
<div style='margin-left:auto'><span class='tag tag-red'>SIMULATION ONLY</span><span class='tag tag-cyan'>CPU · OFFLINE</span><span class='tag tag-dim'>v{APP_VERSION}</span></div></div>""", unsafe_allow_html=True)
    with right:
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("⏸ Pause" if eng.running else "▶ Run", key="runbtn", type="primary", use_container_width=True):
                eng.running = not eng.running
                log_event("OPERATOR", "pause" if not eng.running else "run")
        with b2:
            st.button("🎬 Demo", key="demobtn", on_click=cb_demo, use_container_width=True,
                      help="One click: showcase seed settings, restart the cell, guaranteed 1 mm defect + recovery in the first episode.")
        with b3:
            if st.button("↺ Reset", key="resetbtn", use_container_width=True):
                if guard("reset", "Reset cell"):
                    eng.soft_reset()
                    flash("Cell reset — history and audit chain preserved.", "↺")
        with b4:
            if eng.estop:
                if st.button("🔓 Release", key="estop", use_container_width=True):
                    if guard("release_estop", "Release E-STOP"):
                        eng.estop = False
                        eng._ev("E_STOP", "released by operator · resuming")
                        flash("E-STOP released — motion re-enabled (simulated).", "🔓")
            else:
                if st.button("⏹ E-STOP", key="estop", use_container_width=True):
                    eng.estop = True
                    eng.safety_count += 1
                    eng._ev("E_STOP", "operator engaged safe stop · torque disabled (sim)")
                    flash("E-STOP engaged — safe stop. All roles may engage; Approver+ releases.", "🛑")

# ----------------------------------------------------------------------------
# Records & Replay tab
# ----------------------------------------------------------------------------
def cb_set_replay(epid: str) -> None:
    st.session_state.replay_ep = epid

def cb_step(d: int) -> None:
    key = st.session_state.get("cur_scrub_key")
    steps = st.session_state.get("cur_steps", [])
    if key and steps:
        st.session_state[key] = int(clamp(st.session_state.get(key, 0) + d, 0, len(steps) - 1))

def cb_jump_defect() -> None:
    key = st.session_state.get("cur_scrub_key")
    steps = st.session_state.get("cur_steps", [])
    if key and steps:
        idx = next((i for i, s in enumerate(steps) if s["ph"] == "RETRACT" or (s["flash"] and s["flash"]["col"] == C["bad"])), len(steps) // 2)
        st.session_state[key] = idx

def records_tab(eng: Engine) -> None:
    st.markdown("#### Episode records")
    f1, f2, f3, f4 = st.columns([1.4, 1.0, 1.0, 0.8])
    with f1:
        q = st.text_input("Search", "", key="rec_search", placeholder="Search EP id / fault / part…").strip().lower()
    with f2:
        out = st.selectbox("Outcome", ["All", "SUCCESS", "PARTIAL", "FAILED"], key="rec_outcome")
    with f3:
        sort = st.selectbox("Sort by", ["Newest", "Cycle time ↓", "Max error ↓", "Recoveries ↓"], key="rec_sort")
    with f4:
        nrows = st.selectbox("Rows", [12, 25, 50], key="rec_n")
    eps = list(eng.episodes)
    if out != "All":
        eps = [e for e in eps if e["outcome"] == out]
    if q:
        eps = [e for e in eps if q in e["id"].lower() or q in str(e["fault"]).lower() or q in e["noise"].lower() or q in e["difficulty"].lower()]
    if sort == "Newest":
        eps = eps[::-1]
    elif sort == "Cycle time ↓":
        eps = sorted(eps, key=lambda e: e["cycle_s"], reverse=True)
    elif sort == "Max error ↓":
        eps = sorted(eps, key=lambda e: e["err_max"], reverse=True)
    else:
        eps = sorted(eps, key=lambda e: e["recoveries"], reverse=True)
    eps = eps[:nrows]
    okind = {"SUCCESS": "ok", "PARTIAL": "review", "FAILED": "fail"}
    rows = []
    for e in eps:
        rows.append([esc(e["id"]), chip(e["outcome"], okind[e["outcome"]]), f"{e['parts_ok']}/5",
                     f"{e['cycle_s']:.1f} s", f"{e['err_mean']:.3f}", f"{e['err_max']:.3f}",
                     str(e["recoveries"]), esc(e["noise"]), esc(e["difficulty"]),
                     chip("ORACLE", "info") if e["oracle"] else chip("NOISY", "dim"), esc(e["fault"])])
    if rows:
        st.markdown(table_html(["EP", "Outcome", "Parts", "Cycle", "Mean mm", "Max mm", "Recov", "Noise", "Difficulty", "Perception", "Fault"], rows), unsafe_allow_html=True)
    else:
        st.info("No episodes match the current filters — clear the search or run the cell.")
    st.markdown("#### Failure log · classified, with replay")
    fails = [e for e in eng.episodes if e["outcome"] != "SUCCESS"][::-1][:6]
    if not fails:
        st.success("No failures logged yet. Inject a fault from the control deck (or set retries to 0) to see classified failures here.")
    for e in fails:
        causes = sorted({p["cause"] for p in eng.placements if p["ep"] == e["id"] and not p["ok"] and p["cause"]})
        c1, c2 = st.columns([4.5, 1])
        with c1:
            cl = ", ".join(causes) if causes else "recovered in-cycle"
            st.markdown(f"<div class='evrow'><span class='t'>{esc(e['id'])}</span>{chip(e['outcome'], okind[e['outcome']])}<span class='d'>{esc(cl)} · max Δ {e['err_max']:.2f} mm · {e['cycle_s']:.1f}s · fault: {esc(e['fault'])}</span></div>", unsafe_allow_html=True)
        with c2:
            st.button("Replay ↦", key=f"rp_{e['id']}", on_click=cb_set_replay, args=(e["id"],), use_container_width=True)
    st.markdown("#### Episode replay · scrub logged steps, synchronized plots")
    opts = [e["id"] for e in eng.episodes[::-1] if e["id"] in eng.archive]
    if not opts:
        st.info("Replay buffer is empty — run an episode first.")
        return
    if st.session_state.get("replay_ep") not in opts:
        st.session_state.replay_ep = opts[0]
    r1, r2, r3, r4 = st.columns([1.4, 0.7, 0.7, 1.0])
    with r1:
        epid = st.selectbox("Episode", opts, key="replay_ep")
    steps = eng.archive.get(epid, [])
    st.session_state.cur_steps = steps
    if len(steps) < 2:
        st.info("This episode has too few archived frames (buffer keeps the 30 most recent episodes).")
        return
    key = f"scrub_{epid}"
    st.session_state.cur_scrub_key = key
    if key not in st.session_state:
        st.session_state[key] = 0
    st.session_state[key] = int(clamp(st.session_state[key], 0, len(steps) - 1))
    with r2:
        st.button("◀ Step", key="prevstep", on_click=cb_step, args=(-3,), use_container_width=True)
    with r3:
        st.button("Step ▶", key="nextstep", on_click=cb_step, args=(3,), use_container_width=True)
    with r4:
        st.button("⚡ Jump to defect", key="jumpdef", on_click=cb_jump_defect, use_container_width=True)
    idx = st.slider("Scrub (0.12 s sim per frame)", 0, len(steps) - 1, key=key)
    snap = steps[idx]
    v1, v2 = st.columns([1.55, 1.0], gap="medium")
    with v1:
        st.markdown(f"<div class='viewport'>{render_scene(snap, {'det': True, 'path': True, 'tac': True, 'force': True, 'trail': False})}</div>", unsafe_allow_html=True)
    with v2:
        forces = [s["force"] for s in steps]
        seg_map = {"PERCEIVE": C["blue"], "RESCAN": C["warn"], "PLAN": C["blue"], "APPROACH": C["teal"],
                   "GRASP": C["cyan"], "TRANSIT": C["teal"], "INSERT": C["cyan"], "VERIFY": C["mag"],
                   "RETRACT": C["warn"], "COMPLETE": C["ok"], "IDLE": C["mut"]}
        segs = []
        n = len(steps)
        for i, s in enumerate(steps):
            segs.append(f"<rect x='{i / n * 360:.2f}' y='6' width='{360 / n + 0.4:.2f}' height='14' fill='{seg_map.get(s['ph'], C['mut'])}' opacity='0.85'/>")
        cx = idx / max(1, n - 1) * 360
        ribbon = (f"<svg viewBox='0 0 360 26' width='100%' style='display:block'>{''.join(segs)}"
                  f"<line x1='{cx:.1f}' y1='2' x2='{cx:.1f}' y2='24' stroke='{C['hi']}' stroke-width='2'/></svg>")
        meta = next((e for e in eng.episodes if e["id"] == epid), None)
        outcome_chip = chip(meta["outcome"], okind[meta["outcome"]]) if meta else chip("—", "dim")
        st.markdown(f"""<div class='panel'><div class='panel-h'><span>Replay telemetry · {esc(epid)}</span>{outcome_chip}</div>
<div class='minirow'><span>t = {snap.get('t_rel', 0):.2f} s / {steps[-1].get('t_rel', 0):.1f} s</span><span>frame {idx + 1}/{n}</span></div>
<div class='minirow'><span>phase</span>{chip(snap['ph'], 'review' if snap['recover'] else 'info')}</div>
<div class='minirow'><span>focus</span><span>{esc(snap['focus'])} → S{snap['socket'] + 1}</span></div>
<div class='minirow'><span>Fz {snap['force']:.2f} N</span><span>retries left {snap['retries']}</span></div>
<div style='margin-top:8px' class='kpi-label'>Force trace (limit dashed)</div>{spark_svg(forces, 360, 70, C['warn'], cursor=idx, ref=snap['limit'], ymin=0)}
<div style='margin-top:8px' class='kpi-label'>Phase timeline</div>{ribbon}
<div class='kpi-sub' style='margin-top:6px'>blue=perceive/plan · teal=move · cyan=grasp/insert · magenta=verify · amber=recover · green=complete</div>
</div>""", unsafe_allow_html=True)
        st.download_button("⬇ Replay force CSV", "t_rel_s,force_n,phase\n" + "\n".join(f"{s.get('t_rel', 0)},{s['force']:.3f},{s['ph']}" for s in steps),
                           f"{epid}_replay.csv", "text/csv", key=f"drl_{epid}", use_container_width=True)

# ----------------------------------------------------------------------------
# Evaluation tab
# ----------------------------------------------------------------------------
def eval_tab(eng: Engine) -> None:
    k = kpis(eng)
    gates = gate_rows(k)
    cols = st.columns(4)
    for c, g in zip(cols, gates):
        with c:
            st.markdown(f"<div class='gate {'pass' if g['ok'] else 'fail'}'><div class='n'>{esc(g['name'])}</div><div class='v'>{esc(g['fmt'])}</div><div class='thr'>{esc(g['thr'])} · {'PASS ✓' if g['ok'] else 'FAIL ✕'}</div></div>", unsafe_allow_html=True)
    npass = sum(1 for g in gates if g["ok"])
    lo, hi = boot_ci([p["ok"] for p in eng.placements])
    st.markdown(f"**evaluate gate: {'PASS' if npass == 4 else 'FAIL'} ({npass}/4)** · insertion success 95% bootstrap CI **[{lo * 100:.1f}%, {hi * 100:.1f}%]** · n={k['n']} placements · thresholds live in the config block of `app.py` (GATES).")
    if "baseline" in st.session_state:
        b = st.session_state.baseline
        d1, d2, d3 = st.columns(3)
        d1.metric("Δ success vs pinned", f"{(k['succ'] - b['succ']) * 100:+.2f} pp")
        d2.metric("Δ mean error vs pinned", f"{(k['err'] - b['err']):+.4f} mm", delta_color="inverse")
        d3.metric("Δ cycle vs pinned", f"{k['cycle'] - b['cycle']:+.2f} s", delta_color="inverse")
    if st.button("📌 Pin current metrics as regression baseline", key="pinbtn"):
        if guard("pin", "Pin baseline"):
            st.session_state.baseline = dict(k)
            flash("Baseline pinned — future runs are compared against it.", "📌")
            st.rerun()
    st.markdown("#### Ablations · oracle vs noisy vs recovery vs trivial benchmark")
    rows = []
    for r in ablation_rows(eng):
        rows.append([esc(r["name"]), str(r["n"] or "—"), f"{r['succ'] * 100:.1f}%",
                     f"{r['err']:.3f} mm" if r["err"] is not None else "—",
                     chip(f"{r['lift'] * 100:+.1f} pp", "ok" if r["lift"] > 0 else "fail")])
    st.markdown(table_html(["Variant", "n", "Success", "Mean err (ok)", "Lift vs random"], rows), unsafe_allow_html=True)
    st.caption("No-recovery row is a counterfactual replay of logged raw errors; oracle rows come from episodes actually run with ground-truth perception. Random placer = P(|err| ≤ tol) for uniform ±1 mm.")
    st.markdown("#### Robustness · degradation across noise levels")
    groups = {}
    for lvl in ["Low", "Medium", "High"]:
        pl = [p for p in eng.placements if p["noise"] == lvl]
        if pl:
            oks = [p["final_mm"] for p in pl if p["ok"]]
            groups[lvl] = (float(np.mean([p["ok"] for p in pl])), float(np.mean(oks)) if oks else 0.0, len(pl))
    if groups:
        lvls = list(groups.keys())
        succs = [groups[l][0] for l in lvls]
        errs = [groups[l][1] for l in lvls]
        def labeled_chart(vals, color, title, fmt, ymin, ymax):
            w, h = 340, 150
            pts = []
            for i, v in enumerate(vals):
                x = 44 + i * ((w - 80) / max(1, len(vals) - 1))
                y = h - 34 - (h - 58) * ((v - ymin) / max(1e-6, ymax - ymin))
                pts.append((x, y, v, lvls[i]))
            poly = " ".join(f"{x:.0f},{y:.0f}" for x, y, _, _ in pts)
            dots = "".join(f"<circle cx='{x:.0f}' cy='{y:.0f}' r='4' fill='{color}'/><text x='{x:.0f}' y='{y - 9:.0f}' text-anchor='middle' font-size='10' font-weight='700' fill='{C['hi']}' font-family='Consolas,monospace'>{fmt(v)}</text><text x='{x:.0f}' y='{h - 14}' text-anchor='middle' font-size='9' fill='{C['dim']}' font-family='Consolas,monospace'>{lab} (n={groups[lab][2]})</text>" for x, y, v, lab in pts)
            return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='100%' style='display:block'>"
                    f"<text x='10' y='16' font-size='9' letter-spacing='2' fill='{C['mut']}' font-family='Consolas,monospace'>{title}</text>"
                    f"<line x1='34' y1='{h - 30}' x2='{w - 12}' y2='{h - 30}' stroke='{C['grid']}'/>"
                    f"<polyline points='{poly}' fill='none' stroke='{color}' stroke-width='2.2'/>{dots}</svg>")
        ch1 = labeled_chart(succs, C["ok"], "SUCCESS RATE vs NOISE", lambda v: f"{v * 100:.0f}%", 0.0, 1.05)
        ch2 = labeled_chart(errs, C["warn"], "MEAN ERROR mm vs NOISE", lambda v: f"{v:.2f}", 0.0, max(errs) * 1.3 + 0.05)
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(f"<div class='panel'>{ch1}</div>", unsafe_allow_html=True)
            st.download_button("⬇ chart SVG", ch1, "degradation_success.svg", "image/svg+xml", key="dch1")
        with g2:
            st.markdown(f"<div class='panel'>{ch2}</div>", unsafe_allow_html=True)
            st.download_button("⬇ chart SVG", ch2, "degradation_error.svg", "image/svg+xml", key="dch2")
    st.markdown("#### Error analysis · worst placements and concrete fixes")
    rows = []
    for w in worst_rows(eng):
        rows.append([esc(w["ep"]), esc(w["part"]), f"{w['raw']:.3f}", f"{w['final']:.3f}",
                     chip("OK" if w["ok"] else "FAIL", "ok" if w["ok"] else "fail"),
                     esc(w["cause"]), esc(w["cat"]), f"<span style='white-space:normal'>{esc(w['fix'])}</span>"])
    st.markdown(table_html(["EP", "Part", "Raw mm", "Final mm", "Result", "Cause", "Category", "Fix / limitation"], rows), unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.download_button("⬇ metrics.json", json.dumps(metrics_payload(eng), indent=2), "metrics.json", "application/json", key="dmj", use_container_width=True)
    with e2:
        st.download_button("⬇ metrics.md", metrics_md(eng), "metrics.md", "text/markdown", key="dmm", use_container_width=True)

# ----------------------------------------------------------------------------
# Audit & Safety tab
# ----------------------------------------------------------------------------
def audit_tab(eng: Engine) -> None:
    st.markdown("#### Hard rules · enforced in code, not just UI")
    r1, r2, r3 = st.columns(3)
    rules = [
        ("RULE 1 · Simulation only", "No hardware write path exists. Every actuator call terminates in the simulated cell; exports are watermarked SIMULATION ONLY."),
        ("RULE 2 · Hardware abstraction layer", "Commands are typed dataclass messages (ROS-2-shaped). A real bridge must be added explicitly — nothing here can address a device."),
        ("RULE 3 · CPU simplified mode", "Fixed 120 Hz planar physics, no GPU, no full engine. Latency budget 2000 ms/stage enforced and displayed live."),
    ]
    for c, (h, b) in zip((r1, r2, r3), rules):
        with c:
            st.markdown(f"<div class='panel'><div class='panel-h'><span>{esc(h)}</span>{chip('ENFORCED', 'ok')}</div><div style='font-size:.72rem;color:#AFC3DA'>{esc(b)}</div></div>", unsafe_allow_html=True)
    st.markdown("#### Append-only audit · SHA-256 hash chain")
    rows = [[str(e["seq"]), f"{e['t']:.3f}", esc(e["ep"]), chip(e["type"], "fail" if e["type"] in ("DEFECT", "DROP", "E_STOP") else "info"),
             f"<span style='white-space:normal'>{esc(e['detail'])}</span>", e["hash"][:10] + "…", e["prev"][:10] + "…"]
            for e in eng.audit[-12:][::-1]]
    st.markdown(table_html(["Seq", "t sim", "EP", "Type", "Detail", "Hash", "Prev"], rows), unsafe_allow_html=True)
    a1, a2 = st.columns(2)
    with a1:
        if st.button("🔍 Verify full chain", key="verifybtn", use_container_width=True):
            ok, bad, head = verify_chain(eng.audit)
            if ok:
                st.success(f"Chain VERIFIED · {len(eng.audit)} entries · head `{head[:16]}…`")
                log_event("AUDIT_VERIFY", "chain ok", n=len(eng.audit))
            else:
                st.error(f"TAMPER DETECTED at seq {bad} — chain broken.")
    with a2:
        if st.button("🧪 Tamper drill (Admin, on a copy)", key="tamperbtn", use_container_width=True):
            if guard("tamper", "Tamper drill"):
                if len(eng.audit) > 4:
                    fake = copy.deepcopy(eng.audit)
                    mid = len(fake) // 2
                    fake[mid]["detail"] = fake[mid]["detail"] + " [injected edit]"
                    ok, bad, _ = verify_chain(fake)
                    if not ok:
                        st.error(f"Drill result: single-entry edit detected at seq {bad} ✓ — detection works. Production chain untouched.")
                        log_event("TAMPER_DRILL", "detected", seq=bad)
                    else:
                        st.warning("Drill inconclusive — chain unexpectedly valid.")
                else:
                    st.info("Chain too short for a drill — run a few episodes first.")
    st.markdown("#### Role boundaries (service layer)")
    acts = ["Watch live cell", "Engage E-STOP", "Export / stress batch", "Reset / reseed / release E-STOP", "Tamper drill"]
    rows = []
    for rname, rank in ROLE_RANK.items():
        cells = [chip("✓", "ok"), chip("✓", "ok"),
                 chip("✓", "ok") if rank >= 1 else chip("✕", "fail"),
                 chip("✓", "ok") if rank >= 2 else chip("✕", "fail"),
                 chip("✓", "ok") if rank >= 3 else chip("✕", "fail")]
        rows.append([chip(rname.upper(), "info" if rname != "Admin" else "mut")] + cells)
    st.markdown(table_html(["Role"] + acts, rows), unsafe_allow_html=True)
    st.markdown("#### Runtime & performance")
    buf_kb = sum(len(v) for v in eng.archive.values()) * 0.6
    p1, p2 = st.columns([2, 1])
    with p1:
        st.markdown(f"""<div class='panel'><div class='minirow'><span>tick build (step+render)</span><span>{eng.tick_ms:.1f} ms EMA · budget {LAT_BUDGET_MS:.0f} ms ✓</span></div>
<div class='minirow'><span>control rate</span><span>120 Hz fixed · feed {eng.fps:.0f} fps</span></div>
<div class='minirow'><span>dropped feed ticks (&gt;0.8 s)</span><span>{eng.drops_ticks}</span></div>
<div class='minirow'><span>history build (22 eps, same code path)</span><span>{eng.build_s:.2f} s</span></div>
<div class='minirow'><span>buffers</span><span>{len(eng.episodes)} eps · {len(eng.placements)} placements · {len(eng.audit)} audit · ≈{buf_kb:.0f} KB replay</span></div>
<div class='minirow'><span>last stress batch</span><span>{f'{eng.stress_last:.2f} s / 60 eps' if eng.stress_last else 'not run'}</span></div>
<div class='minirow'><span>structured logs</span><span>logs/app.log · run {RUN_ID}</span></div></div>""", unsafe_allow_html=True)
    with p2:
        if st.button("🏋 Stress batch ×60 episodes", key="stressbtn", use_container_width=True):
            if guard("stress", "Stress batch"):
                with st.spinner("Fast-forwarding 60 episodes through the full pipeline…"):
                    eng.auto_pattern = history_pattern
                    el = eng.fast_forward(60)
                    eng.auto_pattern = None
                    eng.stress_last = el
                    eng._tick_stages()
                flash(f"Stress batch done: 60 episodes in {el:.2f}s ({60 / max(0.01, el):.0f} eps/s, CPU).", "🏋")
                st.rerun()
        st.caption("Scale note: each stage is a pure typed function — move it to a queue/worker, GPU or cloud service later without changing contracts. Replay buffer keeps the 30 newest episodes to bound memory on an 8 GB laptop.")

# ----------------------------------------------------------------------------
# Guide tab
# ----------------------------------------------------------------------------
def guide_tab(eng: Engine) -> None:
    st.markdown("#### Mission")
    st.markdown("AssemblyDex AI is an **embodied-AI simulation** of a precision micro-assembly humanoid: it perceives synthetic RGB-D + tactile streams, recognizes components, plans insertions, executes force-controlled manipulation, verifies quality and reports production KPIs — then **recovers from its own mistakes** under a safety supervisor. Everything on screen is computed live from a seeded engine; nothing is prerecorded.")
    flow = "".join(f"<div class='pnode ok' style='min-width:120px'><span class='pidx'>0{i + 1}</span><span class='pname'>{STAGE_SHORT[i]}</span><span class='pmeta'>{STAGE_CAP[i]}</span></div>" + ("<div class='plink'><svg viewBox='0 0 26 12' width='26' height='12'><path d='M6 2 L14 6 L6 10' fill='none' stroke='#22D3EE' stroke-width='2'/></svg></div>" if i < 5 else "") for i in range(6))
    st.markdown(f"<div class='pipe'>{flow}</div>", unsafe_allow_html=True)
    st.markdown("#### Data contracts (every stage output carries status · confidence · evidence · latency)")
    rows = [
        ["01 RGB-D + Tactile", "ObsFrame{rgb, depth, taxel[16], t}", "SensorBundle{detections, conf}", "ok / needs_review / failed", "0–1", "ms"],
        ["02 Recognition", "SensorBundle", "GraspPlan{pid, pose, width, score}", "same", "0–1", "ms"],
        ["03 Planner", "GraspPlan + board model", "InsertPlan{waypoints, spiral, clearance}", "same", "0–1", "ms"],
        ["04 Dex controller", "InsertPlan + force feedback", "ForceCmd{Fz, admittance} (ROS-2-shaped)", "same", "0–1", "ms"],
        ["05 Verification", "final pose + measurement", "VerifyReport{Δmm, class, label}", "same", "0–1", "ms"],
        ["06 Dashboard", "VerifyReports + events", "KpiSnapshot + recovery decisions", "same", "0–1", "ms"],
    ]
    st.markdown(table_html(["Stage", "Input", "Output", "Status", "Conf", "Timing"], rows), unsafe_allow_html=True)
    st.markdown("#### Demo storyboard (90 s)")
    story = [["0–10 s", "Open app — cell is already running", "“A micro-assembly robot that catches its own mistakes.”"],
             ["10–30 s", "Point at feeder, detections, tactile map", "“Synthetic RGB-D + 16 taxels, all seeded and offline.”"],
             ["30–60 s", "Wait for J-PIN4 verify failure → RECOVERY banner", "“1 mm misalignment detected… autonomous re-seat.”"],
             ["60–75 s", "Press ⏹ E-STOP, then Release", "“Safety supervisor vetoes every tick; one-click safe stop.”"],
             ["75–85 s", "Evaluation tab: gates + CI + ablations", "“Success with bootstrap CI, oracle vs noisy lift.”"],
             ["85–90 s", "Audit tab: verify chain + tamper drill", "“Tamper-evident log. Sim only — next step: HAL bridge.”"]]
    st.markdown(table_html(["Time", "Click path", "Caption"], story), unsafe_allow_html=True)
    st.markdown("#### Quick start (Windows · VS Code · offline)")
    st.code("python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt\nstreamlit run app.py", language="powershell")
    st.markdown("#### Responsible use & limitations")
    st.markdown("- **Intended:** research, demos, education, offline evaluation of assembly logic. **Prohibited:** commanding real hardware, safety-certified decisions, claims of real-world accuracy.\n- Simplified planar physics (no full MuJoCo contact dynamics); tactile and depth are parametric models, not renders.\n- Learned layers (imitation / VLA) are intentionally replaced by transparent rules + statistics so everything runs CPU-only; the registry point is the stage function boundary.\n- All data is synthetic and seeded; the locked evaluation uses held-out seed patterns (history cycles noise/difficulty/oracle). No personal data, no secrets, no uploads, no network.\n- Human oversight: Approver role gates resets and E-STOP release; every output is labeled SIMULATED / ESTIMATED / VERIFIED (SIM GT).")
    st.download_button("🖨 Printable production report (HTML)", report_html(eng), "assemblydex_production_report.html", "text/html", key="drep", use_container_width=True)

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="AssemblyDex AI · Micro-Assembly Digital Twin",
                       page_icon="🦾", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    eng = get_engine()
    if st.session_state.pop("do_rebuild", False):
        with st.spinner(f"Rebuilding cell from seed {st.session_state.get('seed_in', 7)}…"):
            st.session_state.eng = build_engine(int(st.session_state.get("seed_in", 7)))
        eng = st.session_state.eng
        flash(f"Cell rebuilt from seed {eng.cfg.seed} — identical seed, identical history.", "🎲")
    render_flash()
    sidebar(eng)
    header(eng)
    pipe_fragment()
    col_l, col_r = st.columns([1.62, 1.0], gap="medium")
    with col_l:
        live_fragment()
    with col_r:
        st.selectbox("Stage inspector", ["Auto (follow FSM)"] + [f"0{i + 1} · {n}" for i, n in enumerate(STAGE_NAMES)],
                     key="insp_in", help="Auto follows the finite-state machine; pin any stage to inspect its evidence.")
        telem_fragment()
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["📋 Records & Replay", "📊 Evaluation", "🛡 Audit & Safety", "📖 Guide"])
    with t1:
        records_tab(eng)
    with t2:
        eval_tab(eng)
    with t3:
        audit_tab(eng)
    with t4:
        guide_tab(eng)
    st.markdown(f"<div class='footer'><span>SIMULATION ONLY · synthetic data · no hardware I/O · no network · CPU simplified physics</span><span>seed {eng.cfg.seed} · run {RUN_ID} · AssemblyDex AI v{APP_VERSION}</span></div>", unsafe_allow_html=True)

try:
    main()
except Exception as exc:  # global handler: full context to log, friendly banner to user
    log_event("FATAL", str(exc), exc_type=type(exc).__name__)
    LOG.exception("unhandled error")
    st.error("Something went wrong in the console. The full context was written to logs/app.log — press ↺ Reset or reload the page to recover.")