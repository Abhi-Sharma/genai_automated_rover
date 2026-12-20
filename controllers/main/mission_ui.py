"""Small localhost-only UI for natural-language rover mission commands."""

import json
import os
import queue
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


_requests = queue.Queue(maxsize=1)
_status_lock = threading.Lock()
_status = {
    "status": "idle",
    "mission_id": None,
    "mission_state": "IDLE",
    "target_object": None,
    "current_navigation_goal": None,
    "failure_reason": None,
    "interpreter_source": None,
    "original_command": "",
    "mission": None,
    "selected_action": "",
    "selected_target": "",
    "target_state": "",
    "target_world_position": None,
    "target_range": None,
    "goal": None,
    "current_position": None,
    "current_heading": None,
    "current_waypoint": None,
    "current_waypoint_index": None,
    "planned_path": "none",
    "obstacle_info": "not evaluated",
    "model_status": "not loaded",
    "camera_frame_count": 0,
    "camera_status": "waiting",
    "exploration_coverage_pct": 0.0,
    "visited_sectors": 0,
    "total_sectors": 0,
    "remaining_sectors": 0,
    "blocked_sectors": 0,
    "current_exploration_target": None,
    "stuck_detected": False,
    "recovery_attempts": 0,
    "last_error_or_recovery": "",
    "explored_areas": "0 / 0 sectors",
    "remaining_exploration_goals": 0,
    "object_inventory": [],
    "execution_logs": [],
    "mission_report": None,
    "explanation": "Enter a mission to begin.",
    "safety_status": "not evaluated",
    "decision_source": "not started",
    "completion_status": "waiting for a mission",
    "clarification_question": "",
    "detector_note": "",
}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rover Mission Control</title>
<style>
  :root{color-scheme:dark;--bg:#0b1220;--panel:#121d30;--line:#273650;--text:#e8eef8;--muted:#9fb0c8;--accent:#42d3a5}
  *{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top,#172842,var(--bg) 55%);color:var(--text);font:15px system-ui,sans-serif}
  main{max-width:900px;margin:36px auto;padding:0 18px}.card{background:#121d30eF;border:1px solid var(--line);border-radius:16px;padding:22px;margin:16px 0;box-shadow:0 12px 35px #0003}
  h1{margin:0 0 6px;font-size:28px}h2{font-size:17px;margin:0 0 14px}.muted{color:var(--muted)}textarea{width:100%;min-height:90px;background:#0b1424;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px;font:inherit;resize:vertical}
  button{border:0;border-radius:9px;padding:11px 16px;font-weight:700;cursor:pointer;background:var(--accent);color:#05251d;margin:12px 8px 0 0}button.secondary{background:#253650;color:var(--text)}button:disabled{opacity:.5;cursor:wait}
  .status{display:inline-block;background:#22314a;border-radius:999px;padding:5px 10px;color:var(--accent);font-weight:700}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.item{padding:12px;background:#0c1627;border-radius:9px;border:1px solid #1d2b41;min-height:60px}.label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}.value{margin-top:5px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0a1321;border:1px solid var(--line);padding:14px;border-radius:10px;max-height:300px;overflow:auto}
  @media(max-width:620px){.grid{grid-template-columns:1fr}main{margin:18px auto}}
</style></head>
<body><main>
  <section class="card"><h1>Rover Mission Control</h1><div class="muted">Describe the mission in ordinary English. SmolLM2 interprets it; the safety-checked rover planner chooses goals and controls no motors directly.</div>
    <textarea id="command" maxlength="400" placeholder="Example: Explore the arena while avoiding high-risk areas."></textarea>
    <button id="start" onclick="sendMission()">Start mission</button><button class="secondary" onclick="control('pause')">Pause</button><button class="secondary" onclick="control('resume')">Resume</button><button class="secondary" onclick="control('stop')">Stop</button><button class="secondary" onclick="control('reset')">Reset</button><button class="secondary" onclick="returnToStart()">Return to Start</button>
    <div class="muted" id="feedback" role="status"></div>
  </section>
  <section class="card"><h2>Mission status <span id="status" class="status">idle</span></h2>
    <div class="grid">
      <div class="item"><div class="label">Original command</div><div class="value" id="original"></div></div>
      <div class="item"><div class="label">Mission ID / lifecycle</div><div class="value" id="missionIdentity"></div></div>
      <div class="item"><div class="label">Interpreted mission</div><div class="value" id="interpretation"></div></div>
      <div class="item"><div class="label">Parsed intent / requested target</div><div class="value" id="intentTarget"></div></div>
      <div class="item"><div class="label">Selected action</div><div class="value" id="action"></div></div>
      <div class="item"><div class="label">Selected target</div><div class="value" id="target"></div></div>
      <div class="item"><div class="label">Target state / location</div><div class="value" id="targetState"></div></div>
      <div class="item"><div class="label">Generated goal</div><div class="value" id="goal"></div></div>
      <div class="item"><div class="label">Current position &amp; heading</div><div class="value" id="position"></div></div>
      <div class="item"><div class="label">Current waypoint</div><div class="value" id="waypoint"></div></div>
      <div class="item"><div class="label">Planned path</div><div class="value" id="plannedPath"></div></div>
      <div class="item"><div class="label">Obstacle info</div><div class="value" id="obstacleInfo"></div></div>
      <div class="item"><div class="label">GenAI model status</div><div class="value" id="modelStatus"></div></div>
      <div class="item"><div class="label">Camera feed</div><div class="value" id="cameraStatus"></div></div>
      <div class="item"><div class="label">Exploration coverage</div><div class="value" id="exploration"></div></div>
      <div class="item"><div class="label">Stuck / recovery</div><div class="value" id="stuckStatus"></div></div>
      <div class="item"><div class="label">Explanation</div><div class="value" id="explanation"></div></div>
      <div class="item"><div class="label">Safety validation</div><div class="value" id="safety"></div></div>
      <div class="item"><div class="label">Decision source</div><div class="value" id="source"></div></div>
      <div class="item"><div class="label">Completion</div><div class="value" id="completion"></div></div>
      <div class="item"><div class="label">Failure / clarification</div><div class="value" id="failure"></div></div>
    </div>
    <div id="clarification" class="item" style="display:none;margin-top:12px"></div>
    <div id="detectorNote" class="item" style="display:none;margin-top:12px"></div>
  </section>
  <section class="card"><h2>Detected object inventory</h2><pre id="inventory">No objects detected yet.</pre></section>
  <section class="card"><h2>Execution logs</h2><pre id="logs">No execution events yet.</pre></section>
  <section class="card"><h2>Validated mission JSON</h2><pre id="mission">No mission interpreted yet.</pre></section>
  <section class="card"><h2>AI mission report</h2><pre id="report">No mission report generated yet.</pre></section>
</main>
<script>
async function sendMission(){
  const button=document.getElementById('start'), text=document.getElementById('command').value.trim();
  if(!text){document.getElementById('feedback').textContent='Enter a mission first.';return;}
  button.disabled=true; document.getElementById('feedback').textContent='Submitting mission…';
  try{const r=await fetch('/api/mission',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command:text})});
    const d=await r.json(); document.getElementById('feedback').textContent=d.message||'Mission submitted.';
  }catch(e){document.getElementById('feedback').textContent='Could not reach the rover controller.';}
  button.disabled=false;
}
async function control(action){try{const r=await fetch('/api/'+action,{method:'POST'});const d=await r.json();document.getElementById('feedback').textContent=d.message||action+' requested.';}catch(e){document.getElementById('feedback').textContent='Could not reach the rover controller.';}}
async function returnToStart(){document.getElementById('command').value='Return to the starting position.';await sendMission();}
function setText(id,value){document.getElementById(id).textContent=value||'—';}
async function refresh(){try{const r=await fetch('/api/status');const s=await r.json();
  setText('status',s.status);setText('original',s.original_command);setText('missionIdentity',`${s.mission_id||'—'} · ${s.mission_state||'IDLE'}`);setText('interpretation',s.mission&&s.mission.mission_name);setText('intentTarget',s.mission?`${s.mission.objective} · ${s.mission.target_object||'no object target'}`:'—');
  setText('action',s.selected_action);setText('target',s.selected_target);setText('targetState',s.target_state?`${s.target_state}${s.target_world_position?` at (${s.target_world_position[0].toFixed(2)}, ${s.target_world_position[1].toFixed(2)})`:''}${s.target_range!=null?` · ${s.target_range.toFixed(2)} m`:''}`:'—');setText('goal',s.goal?`x=${s.goal[0].toFixed(2)}, y=${s.goal[1].toFixed(2)}`:'—');
  const posText=s.current_position?`x=${s.current_position[0].toFixed(2)}, y=${s.current_position[1].toFixed(2)}`:'—';
  const yawText=s.current_heading!=null?` · yaw=${s.current_heading.toFixed(2)} rad`:'';
  setText('position',posText+yawText);
  setText('waypoint',s.current_waypoint?`#${s.current_waypoint_index}: (${s.current_waypoint[0].toFixed(2)}, ${s.current_waypoint[1].toFixed(2)})`:'—');
  setText('plannedPath',s.planned_path);
  setText('obstacleInfo',s.obstacle_info);
  setText('modelStatus',s.model_status);
  setText('cameraStatus',`frames=${s.camera_frame_count??0} · ${s.camera_status||'waiting'}`);
  const pct=(s.exploration_coverage_pct!=null)?Number(s.exploration_coverage_pct).toFixed(1):'0.0';
  setText('exploration',`Visited: ${s.visited_sectors??0}/${s.total_sectors??0} (${pct}%) · Remaining: ${s.remaining_sectors??0} · Blocked: ${s.blocked_sectors??0}`);
  setText('stuckStatus',`stuck=${Boolean(s.stuck_detected)} · attempts=${s.recovery_attempts??0}${s.last_error_or_recovery?' · '+s.last_error_or_recovery:''}`);
  setText('explanation',s.explanation);setText('safety',s.safety_status);setText('source',s.decision_source||s.interpreter_source);setText('completion',s.completion_status);setText('failure',s.failure_reason||s.clarification_question);
  const inv=s.object_inventory||[];
  document.getElementById('inventory').textContent=inv.length?inv.map(o=>`${o.object_id} | ${o.class_name} | conf=${o.confidence} | obs=${o.observations} | est=(${o.position[0].toFixed(2)}, ${o.position[1].toFixed(2)}) ±${o.uncertainty_m}m | ${o.source}`).join('\n'):'No objects detected yet.';
  const logs=s.execution_logs||[];
  document.getElementById('logs').textContent=logs.length?logs.slice(-25).map(e=>`[${e.sim_time!=null?e.sim_time+'s':e.timestamp}] ${e.type}: ${e.message}`).join('\n'):'No execution events yet.';
  document.getElementById('mission').textContent=s.mission?JSON.stringify(s.mission,null,2):'No mission interpreted yet.';
  document.getElementById('report').textContent=s.mission_report?JSON.stringify(s.mission_report,null,2):'No mission report generated yet.';
  const c=document.getElementById('clarification');c.style.display=s.clarification_question?'block':'none';c.textContent=s.clarification_question||'';
  const n=document.getElementById('detectorNote');n.style.display=s.detector_note?'block':'none';n.textContent=s.detector_note||'';
}catch(e){setText('status','controller unavailable');}}
setInterval(refresh,1000);refresh();
</script></body></html>"""


def update_status(**changes):
    with _status_lock:
        _status.update(changes)


def get_status():
    with _status_lock:
        return dict(_status)


def next_request():
    try:
        return _requests.get_nowait()
    except queue.Empty:
        return None


def queue_request(request):
    """Queue one validated UI action for the Webots controller loop."""
    if request.get("type") == "stop":
        while True:
            try:
                _requests.get_nowait()
            except queue.Empty:
                break
    try:
        _requests.put_nowait(request)
    except queue.Full:
        return False
    if request["type"] == "mission":
        update_status(status="queued", original_command=request["command"],
                      clarification_question="", completion_status="waiting for interpretation")
    else:
        status = {"pause": "pause requested", "resume": "resume requested", "stop": "stop requested"}.get(request["type"], "request queued")
        update_status(status=status, completion_status=f"{request['type']} requested")
    return True


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type="application/json"):
        payload = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            return self._send(200, PAGE, "text/html")
        if self.path == "/api/status":
            return self._send(200, get_status())
        if self.path == "/api/report":
            return self._send(200, get_status().get("mission_report") or {})
        self._send(404, {"message": "Not found"})

    def do_POST(self):
        if self.path not in {"/api/mission", "/api/stop", "/api/pause", "/api/resume", "/api/reset"}:
            return self._send(404, {"message": "Not found"})
        if self.path != "/api/mission":
            request = {"type": self.path.rsplit("/", 1)[-1]}
        else:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                return self._send(400, {"message": "Invalid request"})
            command = data.get("command") if isinstance(data, dict) else None
            if not isinstance(command, str) or not command.strip() or len(command) > 400:
                return self._send(400, {"message": "Enter a mission up to 400 characters."})
            request = {"type": "mission", "command": command.strip()}
        if not queue_request(request):
            return self._send(409, {"message": "The rover is already processing a request."})
        self._send(202, {"message": "Request sent to the rover controller."})

    def log_message(self, _format, *_args):
        return


def start_server():
    host = "127.0.0.1"
    port = int(os.environ.get("ROVER_MISSION_UI_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="mission-ui", daemon=True)
    thread.start()
    server.mission_ui_thread = thread
    url = f"http://{host}:{port}"
    print(f"Natural-language Mission Control: {url}", flush=True)
    if os.environ.get("ROVER_OPEN_MISSION_UI", "1") == "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return server
