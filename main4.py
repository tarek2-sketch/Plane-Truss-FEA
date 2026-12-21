"""Plane Truss FEA (SI units).  Run: python main.py
Install: python -m pip install fastapi uvicorn numpy pydantic
"""
import threading
import webbrowser
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

FIXED = {"free": (), "pin": (0, 1), "roller": (1,), "rollerv": (0,)}


# ---------- Direct stiffness method (m, N, Pa, m2) ----------
def solve(nodes, elements):
    n = len(nodes)
    if n < 2 or not elements:
        raise ValueError("Define at least 2 nodes and 1 element.")
    xy = np.array([[p["x"], p["y"]] for p in nodes], float)
    F = np.array([v for p in nodes for v in (p["fx"], p["fy"])], float)
    K = np.zeros((2*n, 2*n))
    data, seen, used = [], set(), set()
    for e, el in enumerate(elements, 1):
        i, j = el["i"] - 1, el["j"] - 1
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"Element {e}: unknown node.")
        if frozenset((i, j)) in seen:
            raise ValueError(f"Element {e} duplicates another element.")
        seen.add(frozenset((i, j)))
        used.update((i, j))
        dx, dy = xy[j] - xy[i]
        L = np.hypot(dx, dy)
        if L < 1e-9:
            raise ValueError(f"Element {e} has zero length.")
        l, m = dx/L, dy/L
        k = el["E"]*el["A"]/L
        dof = [2*i, 2*i+1, 2*j, 2*j+1]
        b = np.array([-l, -m, l, m])
        K[np.ix_(dof, dof)] += k*np.outer(b, b)
        data.append(dict(e=e, i=i+1, j=j+1, L=L, k=k, A=el["A"], E=el["E"], dof=dof, b=b))
    if len(used) < n:
        lone = ", ".join(str(a+1) for a in range(n) if a not in used)
        raise ValueError(f"Node(s) {lone} not connected to any element.")
    fixed = [2*a+c for a, p in enumerate(nodes) for c in FIXED[p["support"]]]
    free = [d for d in range(2*n) if d not in fixed]
    Kff = K[np.ix_(free, free)]
    if len(fixed) < 3:
        raise ValueError("Unstable: at least 3 restrained directions are needed.")
    if free and np.linalg.cond(Kff) > 1e11:
        raise ValueError("Unstable truss (mechanism) or extreme stiffness differences.")
    u = np.zeros(2*n)
    u[free] = np.linalg.solve(Kff, F[free])
    R = K @ u - F
    R[free] = 0  # reactions exist only at restrained directions
    for d in data:
        d["N"] = float(d["k"] * d["b"] @ u[d["dof"]])  # + tension
        d["stress"] = d["N"]/d["A"]
        d["strain"] = d["stress"]/d["E"]
    total = F + R
    scale = max(1.0, np.abs(total).sum())
    sums = [total[0::2].sum(), total[1::2].sum(),
            np.sum(xy[:, 0]*total[1::2] - xy[:, 1]*total[0::2])]
    span = max(1.0, np.abs(xy).max())
    ok = bool(max(abs(sums[0]), abs(sums[1])) < 1e-6*scale and abs(sums[2]) < 1e-6*scale*span)
    return dict(u=u, F=F, R=R, K=K, fixed=fixed, elements=data, sums=sums, ok=ok)


# ---------- Direct method check: joint equilibrium + virtual work ----------
def direct(res):
    els, fixed, F = res["elements"], res["fixed"], res["F"]
    size, m = len(F), len(els)
    if m + len(fixed) != size:
        return None  # statically indeterminate
    C = np.zeros((size, size))
    for c, el in enumerate(els):
        C[el["dof"], c] = -el["b"]
    for c, d in enumerate(fixed):
        C[d, m+c] = 1
    N = np.linalg.solve(C, -F)[:m]
    flex = np.array([e["L"]/(e["E"]*e["A"]) for e in els])
    u = np.zeros(size)
    for d in range(size):
        if d not in fixed:
            unit = np.zeros(size)
            unit[d] = 1
            u[d] = np.sum(np.linalg.solve(C, -unit)[:m]*N*flex)
    return dict(N=N, u=u)


# ---------- API ----------
class Node(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    support: Literal["free", "pin", "roller", "rollerv"] = "free"
    fx: float = Field(0, allow_inf_nan=False)
    fy: float = Field(0, allow_inf_nan=False)

class Element(BaseModel):
    i: int
    j: int
    E: float = Field(gt=0, allow_inf_nan=False)
    A: float = Field(gt=0, allow_inf_nan=False)

class Truss(BaseModel):
    nodes: list[Node] = Field(max_length=200)
    elements: list[Element] = Field(max_length=500)

app = FastAPI(title="Plane Truss FEA")

@app.post("/api/solve")
def api_solve(t: Truss):
    try:
        r = solve([n.model_dump() for n in t.nodes], [e.model_dump() for e in t.elements])
    except ValueError as err:
        raise HTTPException(400, str(err))
    d = direct(r)
    diff = None
    if d:
        rel = lambda a, b: float(np.abs(a-b).max() / max(np.abs(b).max(), 1e-30) * 100)
        diff = dict(u=rel(r["u"], d["u"]), N=rel(np.array([e["N"] for e in r["elements"]]), d["N"]))
    keys = ("e", "i", "j", "L", "N", "stress", "strain")
    return dict(u=r["u"].tolist(), R=r["R"].tolist(), K=r["K"].tolist(), fixed=r["fixed"],
                sums=[float(s) for s in r["sums"]], ok=r["ok"], diff=diff,
                elements=[{k: float(e[k]) for k in keys} for e in r["elements"]])


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plane Truss FEA</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--bg:#eef3fc;--card:#fff;--ink:#17213a;--line:#dbe3f3;--blue:#FF3030;--purple:#7c3aed;--cyan:#06b6d4}
body.dark{--bg:#0e1424;--card:#18213a;--ink:#e6ecfa;--line:#2c3858}
*{box-sizing:border-box}body{margin:0;font:14px "Segoe UI",system-ui,sans-serif;background:var(--bg);color:var(--ink);transition:background .3s,color .3s}
header{background:linear-gradient(110deg,var(--blue),var(--purple));color:#fff;padding:12px 16px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
h1{font-size:21px;margin:0 auto 0 0}h2{font-size:15px;margin:0 0 8px;cursor:pointer}
#status{padding:4px 12px;border-radius:20px;background:#0003}
#kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;padding:12px 12px 0}
#kpis div{background:var(--card);border-radius:14px;padding:10px 14px;border-top:4px solid var(--cyan);box-shadow:0 4px 14px #FF303018}
#kpis b{display:block;font-size:24px;color:var(--blue)}
main{display:grid;grid-template-columns:minmax(0,430px) minmax(0,1fr);gap:12px;padding:12px}
@media(max-width:900px){main{grid-template-columns:minmax(0,1fr)}main>div:last-child{order:-1}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;margin-bottom:12px;overflow-x:auto;box-shadow:0 4px 16px #1b2b6512;animation:in .4s}
.card:hover,#kpis div:hover{box-shadow:0 8px 24px #FF30302e}#kpis div{transition:.2s}#kpis div:hover{transform:translateY(-3px)}
@keyframes in{from{opacity:0;transform:translateY(8px)}}
.shut>:not(h2){display:none}h2:after{content:" ▾";color:var(--purple)}.shut h2:after{content:" ▸"}
table{border-collapse:collapse;width:100%;margin-bottom:8px}td,th{border-bottom:1px solid var(--line);padding:5px 6px;text-align:right}
tr[data-k]{cursor:pointer}tr[data-k]:hover,tr.sel{background:#06b6d433}
input,select{width:100%;min-width:62px;padding:5px;font:inherit;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:7px;transition:.2s}
input:focus,select:focus{outline:2px solid var(--cyan)}input:placeholder-shown{border-color:#e5533d}
input[type=checkbox],input[type=range]{width:auto;min-width:0}
button{font:inherit;padding:7px 12px;border:1px solid var(--blue);border-radius:9px;background:var(--card);color:var(--blue);cursor:pointer;transition:.15s}
button:hover{transform:translateY(-2px)}button:active{transform:scale(.95)}
.go,button.on{background:linear-gradient(100deg,var(--blue),var(--purple));color:#fff}.go{width:100%;padding:12px;font-weight:600}
.busy:before{content:"";display:inline-block;width:13px;height:13px;margin-right:8px;border:2px solid #fff;border-top-color:transparent;border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(1turn)}}
.bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
#steps span{display:inline-block;padding:3px 9px;margin:2px;border-radius:20px;border:1px solid var(--line)}#steps .done{background:#16a34a;color:#fff}
#plot{height:62vh;min-height:360px}#charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}#charts div{height:250px}
#msg{color:#e5533d;font-weight:600}#els td{padding:5px 2px}#els td:nth-child(5) input{min-width:124px}.T{color:var(--blue);font-weight:600}.C{color:#E5E5E5;font-weight:600}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* dark engineering dashboard */
:root{color-scheme:dark;--bg:#0B1120;--side:#111827;--card:#172033;--ink:#F8FAFC;--muted:#94A3B8;--line:#283552;--blue:#3B82F6;--cyan:#FF3030;--purple:#A78BFA}
body.light{color-scheme:light;--bg:#eef3fc;--side:#e4ebf8;--card:#fff;--ink:#17213a;--muted:#55647d;--line:#dbe3f3}
header{background:var(--side);color:var(--ink);padding:7px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:20}
h1{font-size:17px}h1:first-letter{color:var(--cyan)}header button{padding:5px 10px}
#status{background:var(--card);border:1px solid var(--line)}#status:before{content:"●";color:#22C55E;margin-right:6px;animation:pulse 1.8s infinite}
@keyframes pulse{50%{opacity:.25}}
th,summary,#steps span,label{color:var(--muted)}th{background:transparent}#steps .done{background:#22C55E22;border-color:#22C55E;color:#22C55E}
#kpis div{border:1px solid var(--line);border-top:2px solid var(--cyan);box-shadow:none;color:var(--muted)}#kpis b{color:var(--ink);font-variant-numeric:tabular-nums}
.card{box-shadow:0 6px 18px #0004}.card:hover,#kpis div:hover,.card:focus-within{border-color:#3B82F688;box-shadow:0 0 16px #3B82F633}
button{border-color:var(--line);color:var(--ink)}button:hover{border-color:var(--cyan);box-shadow:0 0 10px #FF303044}
.go,button.on{background:linear-gradient(100deg,#2563eb,#7c3aed);color:#fff;border-color:transparent}
main{grid-template-columns:minmax(0,445px) minmax(0,1fr);align-items:start}main.wide{grid-template-columns:minmax(0,1fr)}main.wide>.side{display:none}
.side{background:var(--side);border:1px solid var(--line);border-radius:14px;padding:8px}
.stage{position:relative}#plot{height:68vh;background:#0B1120;border:1px solid var(--line);border-radius:10px;overflow:hidden}body.light #plot{background:#fff}
#view{position:absolute;z-index:5;left:24px;right:24px;top:62px;width:fit-content;max-width:calc(100% - 48px);padding:6px 10px;border-radius:12px;border:1px solid var(--line);background:color-mix(in srgb,var(--card) 88%,transparent);backdrop-filter:blur(6px)}
#view button{padding:4px 10px}
#plot .annotation-arrow-g{animation:pulse 1.6s ease-in-out infinite;filter:drop-shadow(0 0 3px #f59e0b)}
@media(max-width:900px){main{grid-template-columns:minmax(0,1fr)}main>div:last-child{order:-1}#view{position:static;width:auto;max-width:100%}#plot{height:55vh}}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}

/* black / red / white identity */
:root{--bg:#090909;--side:#111111;--card:#181818;--card2:#202020;--ink:#FFFFFF;--muted:#A3A3A3;--line:#333333;--blue:#E10600;--cyan:#FF3030;--purple:#FF5555}
body.light{--bg:#f2f2f2;--side:#e7e7e7;--card:#fff;--card2:#f5f5f5;--ink:#111;--muted:#555;--line:#ccc}
body{background:radial-gradient(ellipse at top,#1c0c0c 0,var(--bg) 55%) fixed var(--bg);accent-color:#E10600}
header{background:#050505;color:#fff;border-bottom:2px solid #E10600}header button{background:#181818;color:#fff;border-color:#333}header #status{background:#181818;color:#fff}
h1{text-transform:uppercase;letter-spacing:.08em;font-style:italic}h1:first-letter{color:#E10600}
.card{background:linear-gradient(160deg,var(--card2),var(--card) 45%)}h2{border-left:3px solid #E10600;padding-left:8px}
#kpis div{border-top:1px solid var(--line);border-left:4px solid #E10600}
.card:hover,#kpis div:hover,.card:focus-within{border-color:#E1060099;box-shadow:0 0 14px #E1060033}#kpis div:hover{border-left-color:#FF5555}
button:hover{box-shadow:0 0 10px #E1060055}.go,button.on,header button.on{background:linear-gradient(100deg,#B00500,#FF3030);color:#fff;border-color:#FF5555;box-shadow:0 0 10px #E1060055}
tr[data-k]:hover,tr.sel{background:#E1060030}.T{color:#FF3030}.C{color:var(--ink)}#msg{color:#FF5555}
#plot,body.light #plot,#charts>div{background:#090909;border-radius:10px}#charts{gap:8px}
#plot .annotation-arrow-g{filter:drop-shadow(0 0 4px #E10600)}
</style></head><body>
<header><h1>△ Plane Truss Studio</h1><button title="Show or hide the modeling sidebar" onclick="side()">☰ Model</button><span id="status">Ready</span>
<button onclick="load('tri')">Triangle example</button><button onclick="load('p1')">Project 1 example</button>
<button onclick="load(last)">Reset model</button><button onclick="clearAll()">Clear model</button>
<button onclick="csv()">Export CSV</button><button onclick="document.body.classList.toggle('light');draw();charts()">◐ Theme</button></header>
<div id="kpis"></div>
<main><div class="side">
<div id="steps"></div>
<div class="card" id="nodes"></div><div class="card" id="els"></div>
<div class="card" id="sups"></div><div class="card" id="loads"></div>
<div class="card"><h2>Step 5 · Solve</h2><button class="go" onclick="run()">Solve truss</button><p id="msg"></p></div>
</div><div>
<div class="card stage">
<div class="bar" id="view"><button data-v="orig">Original</button><button data-v="def">Deformed</button><button data-v="both" class="on">Both</button>
<label><input type="checkbox" id="nl" checked> Node labels</label><label><input type="checkbox" id="el" checked> Element labels</label>
<label><input type="checkbox" id="ld" checked> Loads</label><label><input type="checkbox" id="sp" checked> Supports</label></div>
<div class="bar">Scale <input id="scale" type="number" min="0" style="width:100px"><input id="mult" type="range" min="0" max="3" step="0.1" value="1"><button onclick="$('scale').value='';$('mult').value=1;draw()">Auto</button><button onclick="replay()">▶ Replay</button></div>
<div id="plot"></div><div id="info">Click an element or a result row to inspect it.</div></div>
<details class="card"><summary>Learn: how the analysis works</summary><ol>
<li>Each member gets an axial stiffness EA/L (area in m², E in Pa = N/m²).</li><li>Member matrices are rotated and added into the global matrix K.</li>
<li>Supports remove restrained movements, then K·u = F is solved for displacements.</li><li>Member stretch gives force: <b class="T">tension</b> pulls a member longer, <b class="C">compression</b> squeezes it shorter.</li>
<li>The structure deforms because every loaded member changes length slightly. The drawing exaggerates this by the scale factor.</li></ol></details>
<div id="out"></div></div></main>
<script>
const $=id=>document.getElementById(id);
const T={nodes:["Step 1 · Nodes",["x","y"],["X (m)","Y (m)"]],
 els:["Step 2 · Elements",["i","j","A","E"],["Start","End","Area (m²)","E (Pa)"]],
 sups:["Step 3 · Supports",["n","type"],["Node","Restraint"]],
 loads:["Step 4 · Loads",["n","fx","fy"],["Node","Fx (N) →+","Fy (N) ↑+"]]};
const TYPES={pin:"X and Y (pin)",roller:"Y only (roller)",rollerv:"X only (roller)"};
const list=a=>a.map(r=>[...r]);
function example(name){
 const mk=(pts,con,A,E,s,l)=>({nodes:pts.map(([x,y])=>({x,y})),els:con.map(([i,j])=>({i,j,A,E})),
  sups:list(s).map(([n,type])=>({n,type})),loads:list(l).map(([n,fx,fy])=>({n,fx,fy}))});
 if(name==="tri")return mk([[0,0],[4,0],[2,1.5]],[[1,2],[1,3],[2,3]],0.001,200e9,[[1,"pin"],[2,"roller"]],[[3,0,-10000]]);
 return mk([[0,0],[3.6576,0],[7.3152,0],[10.9728,0],[3.6576,2.7432],[7.3152,2.7432]],
  [[1,2],[2,3],[3,4],[1,5],[2,5],[5,3],[5,6],[3,6],[6,4]],0.00202683,68947573,[[1,"pin"],[4,"roller"]],[[3,0,-5337.866],[6,1779.289,0]]);
}
let M,res=null,last="tri";
function render(){
 for(const [key,[title,fields,heads]] of Object.entries(T)){
  const cell=(row,a,f)=>{
   const at=`onchange="edit('${key}',${a},'${f}',this.value)"`;
   if(["i","j","n","type"].includes(f)){
    const opts=f==="type"?Object.entries(TYPES):M.nodes.map((_,k)=>[k+1,key==="els"?"N"+(k+1):"Node "+(k+1)]);
    return `<select ${at}>${opts.map(([v,t])=>`<option value="${v}" ${v==row[f]?"selected":""}>${t}</option>`).join("")}</select>`;
   }
   return `<input type="number" step="any" value="${row[f]}" ${at}>`;
  };
  $(key).innerHTML=`<h2>${title}</h2><table><tr><th>ID</th>${heads.map(h=>`<th>${h}</th>`).join("")}<th></th></tr>${
   M[key].map((row,a)=>`<tr><td>${a+1}</td>${fields.map(f=>`<td>${cell(row,a,f)}</td>`).join("")}<td><button title="Delete" onclick="del('${key}',${a})">×</button></td></tr>`).join("")
  }</table><button onclick="add('${key}')">+ Add</button>`;
 }
}
function stale(){res=null;$("out").innerHTML="";$("msg").textContent="";render();draw()}
function edit(k,a,f,v){M[k][a][f]=f==="type"?v:v===""?"":+v;stale()}
function add(k){
 M[k].push({nodes:{x:0,y:0},els:{i:1,j:2,A:0.001,E:200e9},sups:{n:1,type:"pin"},loads:{n:1,fx:0,fy:0}}[k]);stale()}
function del(k,a){
 M[k].splice(a,1);
 if(k==="nodes"){const id=a+1,fix=v=>v>id?v-1:v;
  M.els=M.els.filter(e=>e.i!==id&&e.j!==id);M.els.forEach(e=>{e.i=fix(e.i);e.j=fix(e.j)});
  for(const s of ["sups","loads"]){M[s]=M[s].filter(r=>r.n!==id);M[s].forEach(r=>r.n=fix(r.n))}}
 stale()}
function load(name){last=name;M=example(name);$("scale").value="";stale();run()}
function clearAll(){if(confirm("Clear the whole model?")){M={nodes:[],els:[],sups:[],loads:[]};stale()}}
const fail=t=>{$("msg").textContent=t};
async function run(){
 if(Object.values(M).some(rows=>rows.some(r=>Object.values(r).includes(""))))return fail("Fill every empty field.");
 if(new Set(M.sups.map(s=>s.n)).size<M.sups.length)return fail("Give each node only one support row.");
 const nodes=M.nodes.map((p,a)=>{const l=M.loads.filter(q=>q.n===a+1);
  return {...p,support:(M.sups.find(s=>s.n===a+1)||{}).type||"free",fx:l.reduce((t,q)=>t+q.fx,0),fy:l.reduce((t,q)=>t+q.fy,0)}});
 const sent=JSON.stringify({nodes,elements:M.els});
 const reply=await fetch("/api/solve",{method:"POST",headers:{"Content-Type":"application/json"},body:sent});
 const data=await reply.json();
 if(!reply.ok)return fail(typeof data.detail==="string"?data.detail:"Check inputs: A and E must be positive numbers.");
 res=data;fail("");show();replay()}
const f=v=>Math.abs(v)<1e-9?"0":+v.toPrecision(5);
const state=N=>Math.abs(N)<1e-6?"Zero":N>0?"Tension":"Compression";
function tables(){
 const u=res.u,E=res.elements;
 return [["Node displacements",["Node","Ux (mm)","Uy (mm)","Resultant (mm)"],
   M.nodes.map((_,a)=>[a+1,f(u[2*a]*1000),f(u[2*a+1]*1000),f(Math.hypot(u[2*a],u[2*a+1])*1000)])],
  ["Support reactions",["Node","Rx (kN)","Ry (kN)"],M.sups.map(s=>[s.n,f(res.R[2*s.n-2]/1000),f(res.R[2*s.n-1]/1000)])],
  ["Element results",["Element","Length (m)","Force (kN)","Stress (MPa)","Strain","Status"],
   E.map(e=>[e.e,f(e.L),f(e.N/1000),f(e.stress/1e6),f(e.strain),state(e.N)])]];
}
function show(){
 const E=res.elements,u=res.u;
 const umax=Math.max(...M.nodes.map((_,a)=>Math.hypot(u[2*a],u[2*a+1])))*1000;
 const ten=Math.max(0,...E.map(e=>e.stress))/1e6,com=Math.min(0,...E.map(e=>e.stress))/1e6;
 const nmax=E.reduce((a,e)=>Math.abs(e.N)>Math.abs(a.N)?e:a);
 const card=([t,h,b])=>`<div class="card"><h2>${t}</h2><table><tr>${h.map(x=>`<th>${x}</th>`).join("")}</tr>${
  b.map(r=>`<tr>${r.map(c=>`<td class="${c==="Tension"?"T":c==="Compression"?"C":""}">${c}</td>`).join("")}</tr>`).join("")}</table></div>`;
 const [sx,sy,mo]=res.sums;
 $("out").innerHTML=card(["Global results",["Quantity","Value"],[["Nodes",M.nodes.length],["Elements",E.length],
   ["Max displacement (mm)",f(umax)],["Max tensile stress (MPa)",f(ten)],["Max compressive stress (MPa)",f(com)],
   ["Max axial force (kN)",f(Math.abs(nmax.N)/1000)+" (element "+nmax.e+")"]]])
  +`<div class="card"><h2>What this means</h2><p>Element ${nmax.e} carries the largest force, in ${state(nmax.N).toLowerCase()}. The largest node movement is ${f(umax)} mm. Tension members stretch and compression members shorten; check compression members for buckling separately.</p>
  <p>Equilibrium ${res.ok?"✔ passed":"✘ failed"}: ΣFx=${sx.toExponential(1)} N, ΣFy=${sy.toExponential(1)} N, ΣM=${mo.toExponential(1)} N·m.</p>
  <p>${res.diff?`Direct method difference: displacements ${res.diff.u.toExponential(1)}%, forces ${res.diff.N.toExponential(1)}%.`:"Statically indeterminate: direct statics check not applicable."}</p></div>`
  +tables().map(card).join("")
  +`<details class="card"><summary>Global stiffness matrix K (N/m)</summary><table>${res.K.map(r=>`<tr>${r.map(v=>`<td>${f(v)}</td>`).join("")}</tr>`).join("")}</table></details>`;
}
function csv(){
 if(!res)return fail("Solve the model first.");
 const text=tables().map(([t,h,b])=>[t,h.join(","),...b.map(r=>r.join(","))].join("\n")).join("\n\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type:"text/csv"}));a.download="truss_results.csv";a.click()}
function draw(){
 const P=M.nodes,data=[],notes=[];
 const size=Math.max(1,...["x","y"].map(k=>P.length?Math.max(...P.map(p=>+p[k]))-Math.min(...P.map(p=>+p[k])):0));
 let s=0;
 if(res){const top=Math.max(...res.u.map(Math.abs));
  s=$("scale").value===""?(top?+(0.08*size/top).toPrecision(2):1):+$("scale").value;$("scale").value=s}
 const Q=res?P.map((p,a)=>({x:p.x+s*res.u[2*a],y:p.y+s*res.u[2*a+1]})):P;
 const line=(a,b,color,dash,name,legend)=>data.push({x:[a.x,b.x],y:[a.y,b.y],mode:"lines",name,legendgroup:name,showlegend:legend,line:{color,dash,width:3}});
 const shown=new Set();
 M.els.forEach((e,k)=>{const a=P[e.i-1],b=P[e.j-1];if(!a||!b)return;
  line(a,b,"#9aa7b4",res?"dot":"solid","Original",!shown.has("Original"));shown.add("Original");
  if(res){const n=state(res.elements[k].N);
   line(Q[e.i-1],Q[e.j-1],{Tension:"#1463c2",Compression:"#c62828",Zero:"#555"}[n],"solid",n,!shown.has(n));shown.add(n)}
  notes.push({x:(a.x+b.x)/2,y:(a.y+b.y)/2,text:"E"+(k+1),showarrow:false,bgcolor:"#fff"})});
 data.push({x:P.map(p=>p.x),y:P.map(p=>p.y),text:P.map((_,a)=>"N"+(a+1)),mode:"markers+text",textposition:"top right",marker:{color:"#1d2733",size:8},name:"Nodes"});
 M.sups.forEach(q=>{const p=P[q.n-1];if(p)data.push({x:[p.x],y:[p.y],mode:"markers",showlegend:false,hovertext:TYPES[q.type],
  marker:{symbol:q.type==="pin"?"triangle-up":q.type==="roller"?"circle-open":"square-open",size:18,color:"#2e7d32",standoff:9,angle:0}})});
 M.loads.forEach(q=>{const p=P[q.n-1],F=Math.hypot(q.fx,q.fy);if(p&&F)notes.push({x:p.x,y:p.y,ax:-60*q.fx/F,ay:60*q.fy/F,
  text:f(F)+" N",arrowcolor:"#e67700",arrowwidth:3,arrowhead:2})});
 Plotly.react("plot",data,{annotations:notes,margin:{l:50,r:20,t:30,b:80},dragmode:"pan",legend:{orientation:"h",y:-0.18},
  xaxis:{title:"x (m)"},yaxis:{title:"y (m)",scaleanchor:"x"}},{responsive:true,scrollZoom:true});
}
let sel=null,view="both",tab=0,frame=0;
const TIPS={"Step 1 · Nodes":"Joints of the truss, coordinates in metres","Step 2 · Elements":"Area in m² (1 cm² = 0.0001 m²). E in Pa (steel ≈ 200e9)","Step 3 · Supports":"A pin holds X and Y, a roller holds one direction","Step 4 · Loads":"Newtons. Positive Fx is right, positive Fy is up"};
const shut=new Set(),baseRender=render;
render=()=>{baseRender();for(const [k,[title]] of Object.entries(T)){const box=$(k),h=box.querySelector("h2");
 h.innerHTML=`${{nodes:"●",els:"╱",sups:"▲",loads:"↓"}[k]} ${title} <span title="${TIPS[title]}">ⓘ</span>`;
 box.classList.toggle("shut",shut.has(k));h.onclick=()=>{shut.has(k)?shut.delete(k):shut.add(k);box.classList.toggle("shut")}}
 $("steps").innerHTML=["nodes","els","sups","loads","solve"].map((k,a)=>`<span class="${(k==="solve"?res:M[k].length)?"done":""}">${a+1} ${["Nodes","Elements","Supports","Loads","Solve"][a]}</span>`).join("")};
function count(el,to){const from=+el.dataset.v||0,t0=performance.now();el.dataset.v=to;
 const step=now=>{const t=Math.max(0,Math.min(1,(now-t0)/600));el.textContent=f(from+(to-from)*t);if(t<1)requestAnimationFrame(step)};requestAnimationFrame(step)}
$("kpis").innerHTML=["Nodes","Elements","Max displacement (mm)","Max axial force (kN)"].map(t=>`<div>${t}<b></b></div>`).join("");
function kpis(){const v=[M.nodes.length,M.els.length,res?Math.max(...M.nodes.map((_,a)=>Math.hypot(res.u[2*a],res.u[2*a+1])))*1000:0,res?Math.max(...res.elements.map(e=>Math.abs(e.N)))/1000:0];
 document.querySelectorAll("#kpis b").forEach((b,a)=>count(b,v[a]))}
stale=()=>{cancelAnimationFrame(frame);res=null;sel=null;$("out").innerHTML="";$("msg").textContent="";$("status").textContent="Ready";$("info").textContent="Click an element or a result row to inspect it.";render();draw();kpis()};
const baseRun=run;
run=async()=>{const b=document.querySelector(".go");b.classList.add("busy");b.disabled=true;$("status").textContent="Solving…";res=null;
 try{await baseRun()}catch(err){fail("Cannot reach the solver. Is main.py still running?")}
 b.classList.remove("busy");b.disabled=false;$("status").textContent=res?"✔ Solved":"⚠ Not solved";if(!res){$("out").innerHTML="";draw()}render();kpis()};
function replay(){cancelAnimationFrame(frame);const t0=performance.now();
 const step=now=>{const t=Math.max(0,Math.min(1,(now-t0)/900));draw(t*t*(3-2*t));if(t<1)frame=requestAnimationFrame(step)};frame=requestAnimationFrame(step)}
function pick(type,id){sel={type,id};document.querySelectorAll("tr[data-k]").forEach(r=>r.classList.toggle("sel",r.dataset.k===type+id));
 const e=M.els[id-1],r=res&&res.elements[id-1];
 $("info").innerHTML=type==="n"?`<b>Node ${id}</b>: x=${M.nodes[id-1].x} m, y=${M.nodes[id-1].y} m`+(res?`, Ux=${f(res.u[2*id-2]*1000)} mm, Uy=${f(res.u[2*id-1]*1000)} mm`:""):
  `<b>Element ${id}</b>: A=${e.A} m², E=${e.E.toExponential(3)} Pa`+(r?`, L=${f(r.L)} m, force=${f(r.N/1000)} kN, stress=${f(r.stress/1e6)} MPa, strain=${f(r.strain)}, <b class="${state(r.N)[0]}">${state(r.N)}</b>`:"");draw()}
draw=(t=1)=>{const P=M.nodes,data=[],notes=[],on=id=>$(id).checked,ink=getComputedStyle(document.body).color;
 const size=Math.max(1,...["x","y"].map(k=>P.length?Math.max(...P.map(p=>+p[k]))-Math.min(...P.map(p=>+p[k])):0));
 let s=0;if(res){const top=Math.max(...res.u.map(Math.abs));if($("scale").value==="")$("scale").value=top?+(0.08*size/top).toPrecision(2):1;s=$("scale").value*$("mult").value*t}
 const Q=res&&view!=="orig"?P.map((p,a)=>({x:p.x+s*res.u[2*a],y:p.y+s*res.u[2*a+1]})):P;
 const line=(a,b,color,width,dash)=>data.push({x:[a.x,b.x],y:[a.y,b.y],mode:"lines",hoverinfo:"skip",line:{color,width,dash}});
 M.els.forEach((e,k)=>{const a=P[e.i-1],b=P[e.j-1],c=Q[e.i-1],d=Q[e.j-1];if(!a||!b)return;
  const r=res&&res.elements[k],n=r?state(r.N):"";
  if(sel&&sel.type==="e"&&sel.id===k+1)line(c,d,"#FF303088",19);
  if(view!=="def"||!res)line(a,b,"#737373",res?2:4,res?"dash":"solid");
  if(res&&view!=="orig")line(c,d,{Tension:"#FF303033",Compression:"#E5E5E533",Zero:"#8a8a8a33"}[n],13);
  if(res&&view!=="orig")line(c,d,{Tension:"#FF3030",Compression:"#E5E5E5",Zero:"#8a8a8a"}[n],5);
  data.push({x:[(c.x+d.x)/2],y:[(c.y+d.y)/2],mode:on("el")?"markers+text":"markers",text:["E"+(k+1)],textposition:"bottom center",customdata:[["e",k+1]],
   marker:{size:11,color:"#A3A3A3",opacity:.35},hovertext:[`Element ${k+1}`+(r?`<br>${f(r.N/1000)} kN · ${n}`:"")],hoverinfo:"text"})});
 data.push({x:Q.map(p=>p.x),y:Q.map(p=>p.y),mode:"markers",hoverinfo:"skip",marker:{size:25,color:"#E1060033"}});
 data.push({x:Q.map(p=>p.x),y:Q.map(p=>p.y),mode:on("nl")?"markers+text":"markers",text:P.map((_,a)=>"N"+(a+1)),textposition:"top center",customdata:P.map((_,a)=>["n",a+1]),
  hovertext:P.map((p,a)=>`Node ${a+1} (${p.x}, ${p.y}) m`),hoverinfo:"text",marker:{color:P.map((_,a)=>sel&&sel.type==="n"&&sel.id===a+1?"#FF3030":"#FFFFFF"),size:12,line:{color:"#E10600",width:3}}});
 if(on("sp"))M.sups.forEach(q=>{const p=Q[q.n-1];if(p)data.push({x:[p.x],y:[p.y],mode:"markers",hovertext:[TYPES[q.type]],hoverinfo:"text",marker:{symbol:q.type==="pin"?"triangle-up":q.type==="roller"?"circle-open":"square-open",size:20,color:"#D4D4D4",standoff:10,angle:0}})});
 if(on("ld"))M.loads.forEach(q=>{const p=Q[q.n-1],F=Math.hypot(q.fx,q.fy),len=25+40*t;if(p&&F)notes.push({x:p.x,y:p.y,ax:-len*q.fx/F,ay:len*q.fy/F,text:f(F)+" N",arrowcolor:"#E10600",arrowwidth:3,arrowhead:2})});
 Plotly.react("plot",data,{annotations:notes,showlegend:false,uirevision:JSON.stringify(P),paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#E5E5E5"},
  margin:{l:45,r:15,t:15,b:40},dragmode:"pan",hoverlabel:{bgcolor:"#181818",bordercolor:"#FF3030",font:{color:"#F8FAFC"}},xaxis:{title:"x (m)",gridcolor:"#ffffff14"},yaxis:{title:"y (m)",scaleanchor:"x",gridcolor:"#ffffff14"}},{responsive:true,scrollZoom:true});
 const plot=$("plot");if(!plot.bound){plot.bound=true;plot.on("plotly_click",ev=>{const c=ev.points[0].customdata;if(c)pick(c[0],c[1])})}};
show=()=>{const names=["Displacements","Reactions","Element forces"],[sx,sy,mo]=res.sums;
 $("out").innerHTML=`<div class="card"><div class="bar">${names.map((n,a)=>`<button class="${a===tab?"on":""}" onclick="tab=${a};show()">${n}</button>`).join("")}</div>`
 +tables().map(([t,h,b],a)=>a!==tab?"":`<table><tr>${h.map(x=>`<th>${x}</th>`).join("")}</tr>${b.map(r=>{const type=a===2?"e":"n";return `<tr data-k="${type+r[0]}" onclick="pick('${type}',${r[0]})">${r.map(c=>`<td class="${c==="Tension"?"T":c==="Compression"?"C":""}">${c}</td>`).join("")}</tr>`}).join("")}</table>`).join("")
 +`<p>Equilibrium ${res.ok?"✔ passed":"✘ failed"} (ΣFx=${sx.toExponential(1)} N, ΣFy=${sy.toExponential(1)} N, ΣM=${mo.toExponential(1)} N·m). ${res.diff?`Direct method difference: ${res.diff.u.toExponential(1)}% displacement, ${res.diff.N.toExponential(1)}% force.`:"Indeterminate: no direct statics check."}</p></div>
 <div class="card"><div id="charts"><div></div><div></div><div></div><div></div></div></div>
 <details class="card"><summary>Global stiffness matrix K (N/m)</summary><table>${res.K.map(r=>`<tr>${r.map(v=>`<td>${f(v)}</td>`).join("")}</tr>`).join("")}</table></details>`;charts()};
function charts(){if(!res)return;const box=$("charts").children,E=res.elements,x=E.map(e=>"E"+e.e),col=E.map(e=>e.N<0?"#E5E5E5":"#FF3030"),ink=getComputedStyle(document.body).color;
 const plot=(a,title,trace)=>Plotly.react(box[a],[trace],{title,paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{color:"#E5E5E5"},margin:{l:45,r:10,t:40,b:30}},{responsive:true,displayModeBar:false});
 plot(0,"Axial force (kN)",{type:"bar",x,y:E.map(e=>e.N/1000),marker:{color:col}});
 plot(1,"Stress (MPa)",{type:"bar",x,y:E.map(e=>e.stress/1e6),marker:{color:col}});
 plot(2,"Displacement (mm)",{type:"bar",x:M.nodes.map((_,a)=>"N"+(a+1)),y:M.nodes.map((_,a)=>Math.hypot(res.u[2*a],res.u[2*a+1])*1000),marker:{color:"#E10600"}});
 const names=["Tension","Compression","Zero"];
 plot(3,"Member states",{type:"pie",hole:.55,labels:names,values:names.map(n=>E.filter(e=>state(e.N)===n).length),marker:{colors:["#FF3030","#E5E5E5","#8a8a8a"]}})}
document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>{view=b.dataset.v;document.querySelectorAll("[data-v]").forEach(o=>o.classList.toggle("on",o===b));draw()});
["nl","el","ld","sp"].forEach(id=>$(id).onchange=()=>draw());$("scale").onchange=$("mult").oninput=()=>draw();
function side(){document.querySelector("main").classList.toggle("wide");setTimeout(()=>Plotly.Plots.resize($("plot")),50)}
load("tri");
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
