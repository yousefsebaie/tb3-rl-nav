#!/usr/bin/env python3
"""Live mission monitor for the two-Burger CyberScape -> MAPPO missions (runs on the Mac).

One page, refreshed every second: both robots' state (from mappo_agent.py /status), the phases
(from the hardware sender's log) and the survivor pictures with the vision verdicts.

  MAPPO_AGENTS="http://<B1>:8765,http://<B2>:8765" python3 mission_monitor.py   ->  http://localhost:8780
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PICTURES = HERE / "rl_point_nav" / "results" / "survivor_pictures"
SENDER_LOG = Path(os.environ.get("CYBERSCAPE_ISAAC_SENDER_LOG", Path.home() / "cyberscape_mappo_hw" / "cyberscape_sender.log"))
AGENTS = [a.strip().rstrip("/") for a in os.environ.get("MAPPO_AGENTS", "").split(",") if a.strip()]
NAMES = ("Robot 1 (camera)", "Robot 2 (first-aid kits)")
PORT = int(os.environ.get("MONITOR_PORT", "8780"))


def agent_status(url: str) -> dict:
    try:
        with urllib.request.urlopen(url + "/status", timeout=1.0) as response:
            return json.loads(response.read())
    except Exception:
        return {"state": "OFFLINE"}


def mission() -> dict:
    """Phases of the current run from the sender log (everything after the last 'Loaded approved plans')."""
    text = SENDER_LOG.read_text(errors="replace") if SENDER_LOG.exists() else ""
    run = text[text.rfind("Loaded approved plans"):] if "Loaded approved plans" in text else ""
    phases: dict[int, dict] = {}
    found = []
    for line in run.splitlines():
        m = re.match(r"MAPPO hw sender: phase (\d+): TurtleBot3_(\d): (.*)", line)
        if m:
            p = phases.setdefault(int(m.group(1)), {"lines": {}, "state": "running", "summary": ""})
            p["lines"][m.group(2)] = m.group(3)
        m = re.match(r"MAPPO robots completed phase (\d+): (.*)", line)
        if m and int(m.group(1)) in phases:
            phases[int(m.group(1))].update(state="done", summary=m.group(2))
        m = re.match(r"MAPPO hw sender: phase (\d+) FAILED: (.*)", line)
        if m and int(m.group(1)) in phases:
            phases[int(m.group(1))].update(state="failed", summary=m.group(2))
        m = re.match(r"MAPPO hw sender: (TurtleBot3_\d) reports survivor (\w+) at \(([-\d.]+), ([-\d.]+)\)", line)
        if m:
            found.append({"robot": m.group(1), "survivor": m.group(2), "x": float(m.group(3)), "y": float(m.group(4))})
    overall = ("complete" if "MAPPO mission complete" in run else "stopped" if "MAPPO mission stopped" in run
               else "running" if run else "waiting for approval")
    return {"state": overall, "phases": [{"number": n, **phases[n]} for n in sorted(phases)], "found": found}


def pictures(since: float) -> list[dict]:
    out = []
    for verdict_file in sorted(PICTURES.glob("*.json")) if PICTURES.exists() else []:
        if verdict_file.stat().st_mtime < since:
            continue
        verdict = json.loads(verdict_file.read_text())
        out.append({"picture": verdict.get("picture"), "which": verdict.get("which"),
                    "confidence": verdict.get("confidence"), "reason": verdict.get("reason", "")})
    return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Rescue Mission Monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#f4f6f8; --card:#fff; --ink:#18212b; --muted:#5f6b7a; --line:#dde3ea; --ok:#2e8b57; --run:#1f6fd1; --bad:#c8323c; --r1:#1f6fd1; --r2:#d9731a; }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
.wrap { max-width:1280px; margin:0 auto; padding:20px max(16px,env(safe-area-inset-left)); display:flex; flex-direction:column; gap:16px; }
header { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
h1 { font-size:1.5rem; margin:0; } h2 { font-size:1rem; margin:0 0 10px; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.pill { padding:4px 12px; border-radius:999px; color:#fff; font-weight:600; font-size:.9rem; }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; } @media (max-width:800px) { .grid { grid-template-columns:1fr; } }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; min-width:0; }
.robot b { font-size:1.15rem; } .robot .tag { display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px; }
.big { font-size:1.6rem; font-weight:700; margin:6px 0; } .muted { color:var(--muted); font-size:.92rem; }
.phase { display:grid; grid-template-columns:70px 1fr 1fr; gap:10px; padding:8px 0; border-top:1px solid var(--line); font-size:.95rem; }
.phase.running { background:#eef4fd; } .phase .n { font-weight:700; }
.pics { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:12px; }
.pic img { width:100%; border-radius:8px; display:block; } .pic .v { font-weight:700; margin-top:6px; }
.yes { color:var(--ok); } .no { color:var(--muted); }
.found { font-size:1.1rem; padding:6px 0; }
</style></head><body><div class="wrap">
<header><h1>Rescue Mission Monitor</h1><span id="mission" class="pill" style="background:var(--muted)">...</span>
<span class="muted">CyberScape plan &rarr; human approval &rarr; MAPPO on two TurtleBot3s</span></header>
<div class="grid" id="robots"></div>
<div class="grid">
  <div class="card"><h2>Survivors</h2><div id="found" class="muted">none confirmed yet</div><div class="pics" id="pics" style="margin-top:12px"></div></div>
  <div class="card"><h2>Phases</h2><div id="phases" class="muted">waiting for the plan to be approved</div></div>
</div></div>
<script>
const COLORS = ["var(--r1)", "var(--r2)"];
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function stateColor(s) { return s === "BUSY" || s === "running" ? "var(--run)" : s === "DONE" || s === "complete" ? "var(--ok)" : s === "FAILED" || s === "OFFLINE" || s === "stopped" ? "var(--bad)" : "var(--muted)"; }
async function tick() {
  let d; try { d = await (await fetch("/api/state")).json(); } catch (e) { return; }
  const m = document.getElementById("mission"); m.textContent = "Mission: " + d.mission.state; m.style.background = stateColor(d.mission.state);
  document.getElementById("robots").innerHTML = d.robots.map((r, i) => {
    const st = r.status, doing = st.state === "BUSY" ? "working on phase " + st.phase : st.state === "OFFLINE" ? "not reachable" : st.phase ? "phase " + st.phase + " " + st.state.toLowerCase() : "ready";
    const pose = st.pose ? `at (${st.pose[0].toFixed(2)}, ${st.pose[1].toFixed(2)}) m` : "";
    const mate = st.teammate && st.pose ? `other robot ${Math.hypot(st.teammate.x - st.pose[0], st.teammate.y - st.pose[1]).toFixed(2)} m away` : "";
    return `<div class="card robot"><b><span class="tag" style="background:${COLORS[i]}"></span>${esc(r.name)}</b>
      <div class="big" style="color:${stateColor(st.state)}">${esc(doing)}</div><div class="muted">${esc(st.summary || "")}</div>
      <div class="muted">${esc(pose)} &middot; ${esc(mate)}</div></div>`; }).join("");
  document.getElementById("found").innerHTML = d.mission.found.length ? d.mission.found.map(f =>
    `<div class="found"><b class="yes">${esc(f.survivor)} confirmed</b> at (${f.x.toFixed(2)}, ${f.y.toFixed(2)}) m &rarr; location sent to Robot 2</div>`).join("") : "none confirmed yet";
  document.getElementById("pics").innerHTML = d.pictures.slice().reverse().map(p =>
    `<div class="pic"><img src="/pictures/${encodeURIComponent(p.picture)}" alt="Robot 1 camera picture">
     <div class="v ${p.which ? "yes" : "no"}">${p.which ? esc(p.which) + " confirmed (" + Math.round(p.confidence * 100) + "%)" : "no survivor"}</div>
     <div class="muted">${esc(p.reason)}</div></div>`).join("");
  document.getElementById("phases").innerHTML = d.mission.phases.length ? d.mission.phases.slice().reverse().map(p =>
    `<div class="phase ${p.state}"><div class="n" style="color:${stateColor(p.state)}">P${p.number}<br><span class="muted">${p.state}</span></div>
     <div><b style="color:var(--r1)">R1</b> ${esc((p.lines["1"] || "").replace(/TurtleBot3_1\\./g, ""))}</div>
     <div><b style="color:var(--r2)">R2</b> ${esc((p.lines["2"] || "").replace(/TurtleBot3_2\\./g, ""))}</div></div>`).join("") : "waiting for the plan to be approved";
}
tick(); setInterval(tick, 1000);
</script></body></html>"""


def main() -> None:
    started = time.time()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                state = {"robots": [{"name": n, "status": agent_status(u)} for n, u in zip(NAMES, AGENTS)],
                         "mission": mission(), "pictures": pictures(started)}
                self._send(200, json.dumps(state).encode(), "application/json")
            elif self.path.startswith("/pictures/"):
                name = Path(urllib.request.unquote(self.path[len("/pictures/"):])).name
                path = PICTURES / name
                if path.suffix == ".jpg" and path.exists():
                    self._send(200, path.read_bytes(), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args):
            pass

    print(f"[MONITOR] http://localhost:{PORT}  agents={AGENTS}  sender log={SENDER_LOG}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
