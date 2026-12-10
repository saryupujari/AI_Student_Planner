const $=id=>document.getElementById(id);
const DEFAULT_API="https://studypilot-api-7er3.onrender.com";
const savedApi=localStorage.getItem("studyPilotApi")||"";
let apiBase=DEFAULT_API;
if(apiBase===DEFAULT_API)localStorage.setItem("studyPilotApi",DEFAULT_API);
const dialog=$("settingsDialog");
function connection(ok,label,sub=""){[$("apiDot"),$("topDot")].forEach(x=>x.classList.toggle("ok",ok));$("apiLabel").textContent=label;$("apiSub").textContent=sub;$("topStatus").textContent=ok?"Connected":"Disconnected"}
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
async function api(path,opts={}){if(!apiBase)throw Error("Add your Render API URL using API settings.");const r=await fetch(apiBase.replace(/\/$/,"")+path,{...opts,headers:{"Content-Type":"application/json",...(opts.headers||{})}});let b;try{b=await r.json()}catch{b={detail:r.statusText}}if(!r.ok)throw Error(typeof b.detail==="string"?b.detail:JSON.stringify(b.detail||b));return b}
async function connect(){
 localStorage.setItem("studyPilotApi",DEFAULT_API);
 try{
  const h=await api("/health");
  const keys=["dataset","random_forest","chroma_rag","gemini","langgraph"];
  const ready=h.state==="ready"&&keys.every(k=>h[k]===true);
  const failed=keys.filter(k=>h[k]!==true);
  const details=failed.length?"Needs attention: "+failed.join(", "):"All backend components ready";
  connection(true,ready?"API connected":"API reachable · backend needs attention",details);
  $("studentCount").textContent=h.student_count??"—";
  $("accuracy").textContent=h.model_metrics?(h.model_metrics.accuracy*100).toFixed(1)+"%":"—";
  if(h.errors&&Object.keys(h.errors).length){
   console.error("Backend component errors",h.errors);
   $("apiSub").textContent=details+" · "+Object.entries(h.errors).map(([k,v])=>k+": "+v).join(" | ");
  }
  try{
   const list=await api("/students");
   const sel=$("studentId"),old=sel.value;
   sel.innerHTML=list.map(s=>'<option value="'+esc(s.student_id)+'">'+esc(s.student_id)+' · grade '+s.previous_grade+' · attendance '+s.attendance+'%</option>').join("");
   if(list.some(s=>s.student_id===old))sel.value=old;
   await refreshHistory();
  }catch(e){
   $("apiSub").textContent+=" · Student list: "+e.message;
   console.error("Could not load students",e);
  }
 }catch(e){
  connection(false,"API unavailable",e.message);
  console.error("Render API connection failed",e);
 }
}
function agent(name,state){const el=document.querySelector('[data-agent="'+name+'"]');el.classList.remove("running","done");if(state)el.classList.add(state);el.querySelector(".agent-state").textContent=state==="running"?"Running…":state==="done"?"Completed":"Ready when run"}
function put(id,value){$(id).textContent=value||"No output returned."}
$("settingsBtn").onclick=()=>{$("apiUrl").value=apiBase;dialog.showModal()};
$("saveApi").onclick=e=>{e.preventDefault();apiBase=$("apiUrl").value.trim().replace(/\/$/,"");localStorage.setItem("studyPilotApi",apiBase);dialog.close();connect()};
$("runBtn").onclick=async()=>{const b=$("runBtn");b.disabled=true;b.textContent="Running agents…";$("errorBox").hidden=true;$("results").hidden=true;$("runState").textContent="Workflow in progress";["performance","planning","learning","monitoring"].forEach(a=>agent(a,"running"));try{const x=await api("/run",{method:"POST",body:JSON.stringify({student_id:$("studentId").value,question:$("question").value,progress_update:$("progress").value})});["performance","planning","learning","monitoring"].forEach(a=>agent(a,"done"));put("performanceOut",x.performance_report);put("planningOut",x.study_plan);put("contextOut",x.retrieved_context);put("learningOut",x.learning_answer);put("monitoringOut",x.monitoring_report);$("riskChip").textContent="Risk estimate "+(x.risk_probability*100).toFixed(1)+"%";$("results").hidden=false;$("runState").textContent="Workflow completed";await refreshHistory()}catch(e){$("errorBox").textContent=e.message;$("errorBox").hidden=false;$("runState").textContent="Workflow did not complete";["performance","planning","learning","monitoring"].forEach(a=>agent(a,""))}finally{b.disabled=false;b.innerHTML='Run all agents <span>→</span>'}};
async function refreshHistory(){try{const rows=await api("/progress/"+encodeURIComponent($("studentId").value));$("historyList").innerHTML=rows.length?rows.map(r=>'<div class="history-item">'+esc(r.update_text)+'<small>'+esc(r.created_at)+'</small></div>').join(""):'<p class="muted">No progress entries recorded yet.</p>'}catch(e){$("historyList").innerHTML='<p class="muted">'+esc(e.message)+'</p>'}}
$("refreshHistory").onclick=refreshHistory;$("studentId").onchange=refreshHistory;connect();