import {endpoint} from "./collection-config.js";
import {CONSENT, movement, valid} from "./movement.js";

const params = new URLSearchParams(location.search);
const local = location.origin === "http://127.0.0.1:18761" && params.get("collection")==="local";
const url = local ? "http://127.0.0.1:8787/v1/cases" : endpoint;
const enabled = !params.has("autotest") && (local || /^https:\/\/[^/]+\/v1\/cases$/.test(url));
const key = "anomaly:"+CONSENT+":"+url;
const prefix = key+":pending:";
const toggle = document.getElementById("contribute");
const status = document.getElementById("contributionStatus");
let timer, active, problem="", backoff=2000, retryAt=0;

export function participant(){
  try { return enabled && localStorage.getItem(key) || null; }
  catch { return null; }
}
function pending(){
  return Object.keys(localStorage).filter(k=>k.startsWith(prefix));
}
function refresh(){
  const id=participant();
  toggle.checked=!!id;
  status.textContent=problem;
  if(!problem && id){
    const n=pending().length;
    status.textContent=n ? n+" pending. Retries automatically." : "Sharing on for new cases. No uploads pending.";
  }
}
function schedule(){
  clearTimeout(timer);
  if(!participant() || active || !navigator.onLine)return;
  timer=setTimeout(flush,Math.max(0,retryAt-Date.now()));
}
async function flush(){
  const id=participant();
  if(!id || active || !navigator.onLine)return;
  const next=pending()[0];
  if(!next)return;
  const body=localStorage.getItem(next);
  const controller=active=new AbortController();
  const timeout=setTimeout(()=>controller.abort(),15000);
  try {
    const data=JSON.parse(body);
    if(!valid(data) || data.participant!==id){
      localStorage.removeItem(next);
      return;
    }
    const response=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},
      body,credentials:"omit",referrerPolicy:"no-referrer",redirect:"error",signal:controller.signal});
    if(response.status===204){
      localStorage.removeItem(next);
      backoff=2000;
      retryAt=Date.now()+5100;
    } else if([400,413,415,422].includes(response.status)){
      localStorage.removeItem(next);
      problem="An invalid case could not be shared.";
    } else {
      if(response.status===429)backoff=Math.max(backoff,60000);
      throw new Error("Upload deferred");
    }
  } catch {
    retryAt=Date.now()+backoff;
    backoff=Math.min(300000,backoff*2);
  } finally {
    clearTimeout(timeout);
    active=null;
    refresh();
    if(participant() && pending().length)schedule();
  }
}

// Store synchronously before starting any network work, including on pagehide.
export function enqueue(log,id){
  if(!id || participant()!==id || !log.ticks.length)return;
  try {
    const data=movement(log,id);
    data.id=crypto.randomUUID(); // Do not link to the tester's local log ID.
    if(!valid(data))throw new Error("Invalid case");
    localStorage.setItem(prefix+data.id,JSON.stringify(data));
    schedule();
  } catch { problem="Case not queued. Check browser storage or case data."; }
  refresh();
}

if(enabled && crypto.randomUUID){
  document.getElementById("sharing").hidden=false;
  toggle.onchange=()=>{
    problem="";
    try {
      if(toggle.checked){
        localStorage.setItem(key,crypto.randomUUID());
      } else {
        localStorage.removeItem(key);
        active?.abort();
        clearTimeout(timer);
        for(const k of pending())localStorage.removeItem(k);
      }
    } catch { problem="Unable to change sharing. Check browser storage permissions."; }
    refresh();
  };
  addEventListener("storage",e=>{
    if(e.key!==null && !e.key.startsWith(key))return;
    if(!participant())active?.abort();
    refresh();
    schedule();
  });
  addEventListener("online",schedule);
  addEventListener("pageshow",schedule);
  refresh();
  schedule();
}
