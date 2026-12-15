"""Build an offline review of measured Panda policy outcomes from local run artifacts."""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _trace(path, meta):
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Trace digest differs for {path.name}")
    with np.load(path, allow_pickle=False) as f:
        frames = f["rgb"]
        n, h, w, _ = frames.shape
        if n != 93 or h != w or h > 224:
            raise ValueError("Unexpected recording shape")
        # A single sprite sheet per trial lets the browser scrub without a video codec.
        padded = np.pad(frames, ((0, 100 - n), (0, 0), (0, 0), (0, 0)))
        sheet = padded.reshape(10, 10, h, w, 3).transpose(0, 2, 1, 3, 4).reshape(10 * h, 10 * w, 3)
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, format="PNG")
        if "body_position" in f:
            selected = int(meta["goal"].startswith("green-"))
            z = f["body_position"][:, selected, 2]
            force = f["body_forces"][:, selected, :2]
        else:
            z = f["object"][:, 2]
            force = f["forces"][:, :2]
        lift = (z - z[0]) * 1000
        metrics = meta.get("metrics", meta.get("measurements", {}))
        return {
            "image": base64.b64encode(buf.getvalue()).decode(),
            "success": meta["status"] == "success",
            "lift": lift.round(2).tolist(),
            "force": force.mean(axis=1).round(2).tolist(),
            "error": metrics.get("target_error_m"),
            "motion": metrics.get("unrequested_motion_m"),
        }


def build_review(source, evaluation, output):
    source, evaluation, output = map(Path, (source, evaluation, output))
    raw = (source / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    report = json.loads((evaluation / "report.json").read_text())
    if report["manifest_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Evaluation and collection belong to different runs")
    trials = {(r["case"], r["goal"], r["policy"]): r for r in report["trials"]}
    cases = {}
    goals = manifest["config"]["goals"]
    control = "red-blue" if "red-blue" in goals else "blue"
    for case in manifest["config"]["cases"]:
        if case["split"] != "test":
            continue
        name = case["id"]
        if name != f"layout-{case['seed']}" or not isinstance(case["seed"], int):
            raise ValueError("Invalid case ID")
        case_data = {}
        for goal in goals:
            k = f"{name}-{goal}"
            demo = manifest["episodes"][k]
            for method in ("rgb", "mean"):
                trial = trials[name, goal, method]
                if trial["start"] != demo["start"]:
                    raise ValueError("Initial states differ")
                case_data[goal + "-" + method] = _trace(evaluation / f"{k}-{method}.npz", trial)
            case_data[goal + "-teacher"] = _trace(source / f"{k}.npz", demo)
        weak = manifest["episodes"][name + "-weak"]
        if (
            weak["goal"] != control
            or weak["start"] != manifest["episodes"][name + "-" + control]["start"]
        ):
            raise ValueError("Negative control starts elsewhere")
        case_data[control + "-weak"] = _trace(source / f"{name}-weak.npz", weak)
        cases[name] = case_data
    totals = {
        method: sum(row["status"] == "success" for (_, _, p), row in trials.items() if p == method)
        for method in ("mean", "rgb")
    }
    totals["trials_each"] = len(cases) * len(goals)
    if (
        not cases
        or len(trials) != totals["trials_each"] * 2
        or len(trials) != len(report["trials"])
    ):
        raise ValueError("Expected all paired test trials exactly once")
    data = json.dumps(
        {"cases": cases, "totals": totals, "goals": goals, "control": control}, allow_nan=False
    ).replace("<", "\\u003c")
    temp = output.with_suffix(".html.tmp")
    temp.write_text(_HTML.replace("__DATA__", data))
    temp.replace(output)
    return {"review": str(output), "layouts": len(cases)}


_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Panda · Trial review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#132729;font:15px system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:24px}header,.row,.panehead,.controls,.readout{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
header,.panehead{justify-content:space-between}header{border-bottom:1px solid #c6cfcc;padding:0 0 18px}
h1{font-size:30px;letter-spacing:-1.1px;margin:4px 0}small,label{font-size:12px;letter-spacing:.04em;color:#526566}
strong{font-weight:650}#score{font-size:16px;font-weight:600}select,button{font:inherit;background:white;padding:8px 12px;border:1px solid #b7c5c3;border-radius:7px;color:inherit;cursor:pointer}
select{display:block;margin-top:5px;max-width:100%}.controls{margin:18px 0}label{flex:1;min-width:145px}label select{width:100%;font-size:15px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{min-width:0;background:white;border:1px solid #d2dcda;border-radius:12px;overflow:hidden}
.panehead,.readout{padding:13px 16px}.status{font-size:13px;color:#116550;background:#e2f4eb;padding:4px 9px;border-radius:5px}.miss{color:#963e19;background:#fceadf}
.frame{margin:auto;max-width:360px;aspect-ratio:1;background-size:1000% 1000%;background-repeat:no-repeat}
.camera{background:#1d2a30}canvas{width:100%;height:68px;display:block}.readout{font-size:13px;font-variant-numeric:tabular-nums;justify-content:space-between}
footer{padding:16px 0;font-size:13px;color:#526566;line-height:1.6}#play{background:#115d58;color:white;min-width:84px;border:0}
#pos{flex:1;min-width:110px;accent-color:#115d58}.time{font:14px monospace}.row{padding:18px 0 5px}
@media(max-width:660px){main{padding:12px}.pair{gap:6px}.panehead,.readout{padding:9px;gap:6px}label{min-width:130px}.controls{gap:8px}.panehead{min-height:80px}.readout{font-size:11px}.frame{width:100%}}
</style>
<main><header><div><small>ROBOPHYSICS &nbsp; / &nbsp; PANDA</small><h1>Transfer trials</h1></div><div><small>HELD-OUT SUCCESSES</small><div id="score"></div></div></header>
<div class="controls">
<label>Layout<select id="layout"></select></label>
<label>Instruction<select id="goal"></select></label>
<label>Compare RGB policy with<select id="method"><option value="mean">Average trajectory</option><option value="teacher">Privileged teacher</option><option value="weak">Weak grip · blue only</option></select></label>
</div>
<div class="pair"></div>
<div class="row"><button id="play">Play</button><input type="range" id="pos" min="0" max="92" value="0" aria-label="Frame"><span class="time"></span></div>
<footer>Recorded RGB frames from matched starts at 25 Hz. <strong style="color:#007569">Green</strong> shows lift (−20 to 120 mm).
<strong style="color:#a86710">Amber</strong> shows mean pad force (0 to 20 N). Placement error is the worst horizontal error during the last six frames. Verdicts apply to the whole trial.</footer>
</main>
<script>
const data=__DATA__,el=s=>document.querySelector(s),layout=el('#layout'),goal=el('#goal'),method=el('#method'),pos=el('#pos'),play=el('#play');
for(const id of Object.keys(data.cases))layout.add(new Option(id.replace('layout-','Layout '),id));
for(const [id,text] of Object.entries(data.goals))goal.add(new Option(text,id));
const totals=data.totals;el('#score').textContent='RGB '+totals.rgb+' / '+totals.trials_each+'    ·    Average '+totals.mean+' / '+totals.trials_each;
let timer=null,panels=[];
function show(){
 const t=+pos.value; el('.time').textContent=(t/25).toFixed(2)+' / 3.68 s';
 for(const [p,r] of panels){
  p.querySelector('.frame').style.backgroundPosition=(t%10)*100/9+'% '+Math.floor(t/10)*100/9+'%';
  p.querySelector('.readout').textContent='Lift '+r.lift[t].toFixed(1)+' mm   ·   Grip '+r.force[t].toFixed(1)+' N'+(r.error===null?'':'   ·   Error '+(r.error*1000).toFixed(1)+' mm')+(r.motion===null?'':'   ·   Peak unintended motion '+(r.motion*1000).toFixed(2)+' mm');
  const c=p.querySelector('canvas'),g=c.getContext('2d');g.clearRect(0,0,600,100);
  for(const [v,scale,base,color] of [[r.lift,140,20,'#007569'],[r.force,20,0,'#c4821d']]){
    g.strokeStyle=color;g.lineWidth=2.5;g.beginPath();v.forEach((a,i)=>g.lineTo(12+576*i/92,92-84*(a+base)/scale));g.stroke();
  }
  g.fillStyle='#213e4f';g.fillRect(11+576*t/92,0,2,100);
 }
}
function load(){
 method.options[2].disabled=goal.value!==data.control; if(goal.value!==data.control&&method.value==='weak')method.value='mean';
 el('.pair').replaceChildren();panels=[];
 for(const mode of ['rgb',method.value]){
  const r=data.cases[layout.value][goal.value+'-'+mode],p=document.createElement('section');p.className='panel';
  p.innerHTML='<div class="panehead"><strong></strong><span class="status"></span></div><div class="camera"><div class="frame"></div></div><div class="readout"></div><canvas width="600" height="100"></canvas>';
  p.querySelector('strong').textContent=mode==='rgb'?'RGB policy':method.selectedOptions[0].text;
  const status=p.querySelector('.status');status.textContent=r.success?'Success':'Failed';if(!r.success)status.classList.add('miss');
  p.querySelector('.frame').style.backgroundImage='url(data:image/png;base64,'+r.image+')';el('.pair').append(p);panels.push([p,r]);
 }
 show();
}
function pause(){clearInterval(timer);timer=null;play.textContent='Play'}
play.onclick=()=>{if(timer){pause();return}if(+pos.value===92)pos.value=0;play.textContent='Pause';timer=setInterval(()=>{pos.value=+pos.value+1;show();if(+pos.value===92)pause()},40)};
for(const select of [layout,goal,method])select.onchange=load;pos.oninput=show;load();
</script></html>"""
