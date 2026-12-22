import {stationTitle} from "./plaza.js?v=15";

const $ = id => document.getElementById(id);
const levels = [[0,"Rookie"],[100,"Investigator"],[350,"Inspector"],[800,"Master Detective"]];
const key = "plaza.career.1";
const record = {xp:0, wins:0, cases:0, streak:0, perfect:0, shots:0, caught:0, days:{}};
try { Object.assign(record, JSON.parse(localStorage.getItem(key))); } catch {}
const rank = () => levels.filter(([xp])=>record.xp>=xp).at(-1)[1];
export function career() {
  $("score").textContent = rank()+"  ·  "+record.xp+" XP";
  const next = levels.find(([xp])=>xp>record.xp);
  $("career").innerHTML = '<strong>'+rank()+'</strong> · '+record.xp+' XP'+
    '<progress max="'+(next?.[0]||record.xp)+'" value="'+record.xp+'"></progress>'+
    (next ? (next[0]-record.xp)+' XP to '+next[1] : 'Top rank')+
    '<p>'+record.wins+(record.wins===1?" win":" wins")+" / "+record.cases+(record.cases===1?" case":" cases")+" · "+record.streak+' streak<br>'+
    record.perfect+(record.perfect===1?" perfect capture · ":" perfect captures · ")+(record.shots ? Math.round(100*record.caught/record.shots)+'% shot accuracy' : 'No shots yet')+'</p>';
}

export function createNotebook(G, name, select, notify) {
  let notes, log, stations;
  const names = ["High","Watch","Low"];
  function reset() {
    log=[];
    stations=Object.entries(G.geo.stations);
    $("forecast").replaceChildren(...stations.map(([id])=>new Option(stationTitle(id),id)));
    notes=G.st.positions.map(()=>({mark:"",pin:false,text:"",visits:[],prediction:null}));
    $("roster").replaceChildren(...notes.map((_,i)=>{
      const button=document.createElement("button");
      button.onclick=()=>select(i);
      return button;
    }));
    $("note").value="";
    $("forecastStatus").textContent="";
    $("note").dataset.slot="";
    update();
  }
  const logItem = (slot,text) => log.push({slot,text,t:G.st.t});
  function mark(slot,value) {
    if(G.st.done || G.cursor!=null || slot<0)return;
    notes[slot].mark=value;
    logItem(slot,value ? "Marked "+value : "Removed mark");
    update();
  }
  $("marks").onclick=e=>{ if(e.target.dataset.mark!==undefined)mark(G.sel,e.target.dataset.mark); };
  $("pin").onclick=()=>{
    const n=notes[G.sel];
    n.pin=!n.pin;
    logItem(G.sel,n.pin?"Pinned":"Unpinned");
    update();
  };
  $("note").oninput=()=>{notes[G.sel].text=$("note").value;};
  $("predict").onclick=()=>{
    const n=notes[G.sel], id=$("forecast").value;
    if(n.prediction || G.st.done || G.cursor!=null)return;
    n.prediction=id;
    logItem(G.sel,"Predicted "+stationTitle(id));
    update();
  };
  function observe(previous) {
    G.st.positions.forEach(([x,y],i)=>{
      const n=notes[i];
      const id=stations.find(([,p])=>p[0]===x && p[1]===y)?.[0];
      if(!id)return;
      if(previous[i][0]===x && previous[i][1]===y){
        if(n.visits.length)n.visits.at(-1).ticks++;
        return;
      }
      n.visits.push({id,ticks:1,t:G.hist.length-1});
      if(n.prediction){
        const hit=n.prediction===id;
        const result=name(i)+" reached "+stationTitle(id)+(hit?" · Prediction correct!":" · Prediction missed");
        log.push({slot:i,t:G.st.t,text:result.slice(name(i).length+1),hit});
        n.last=result;
        n.prediction=null;
        notify(result);
      }
    });
  }
  const route=n=>n.visits.map(v=>stationTitle(v.id)+" ×"+v.ticks).join(" → ")||"No visits yet";
  function update(){
    const locked=G.cursor!=null||G.st.done;
    const pinned=notes.filter(n=>n.pin).length;
    $("pinCount").textContent=pinned+"/"+G.options.pin_limit+" pinned";
    $("pins").replaceChildren();
    if(!pinned)$("pins").textContent="Pin runners to compare their routes.";
    notes.forEach((n,i)=>{
      const b=$("roster").children[i];
      b.textContent=name(i)+(n.pin?" ◆":"")+(G.st.cleared.includes(i)?" ×":"");
      b.dataset.mark=n.mark;
      b.setAttribute("aria-pressed",String(i===G.sel));
      b.title=n.mark || "Unmarked";
      if(n.pin){
        const card=document.createElement("button");
        card.textContent=name(i)+" · "+(n.mark||"Unmarked")+" — "+route(n)+(n.prediction?" · Forecast "+stationTitle(n.prediction):"");
        card.onclick=()=>select(i);
        $("pins").append(card);
      }
    });
    const n=notes[G.sel];
    $("inspector").hidden=!n;
    $("pickHint").hidden=!!n;
    if(!n)return;
    $("person").textContent=name(G.sel)+" · "+(n.mark||"Unmarked");
    $("pin").textContent=n.pin?"Unpin":"Pin";
    $("pin").disabled=locked||(!n.pin && pinned>=G.options.pin_limit);
    for(const b of $("marks").children){
      b.disabled=locked;
      b.setAttribute("aria-pressed",String(b.dataset.mark===n.mark));
    }
    $("visits").textContent="Visits in ticks · "+route(n);
    if($("note").dataset.slot!==String(G.sel)){
      $("note").dataset.slot=String(G.sel);
      $("note").value=n.text;
    }
    $("note").disabled=locked;
    $("forecast").disabled=$("predict").disabled=locked||!!n.prediction;
    $("forecastStatus").textContent=n.prediction?"Waiting for "+stationTitle(n.prediction):n.last||"";
  }
  function finish(){
    const r=G.st.reveal;
    const won=["DETECTED","DEADLINE_MISSION_FAILED"].includes(r.outcome);
    const events=G.st.events, shots=events.filter(e=>e.type.startsWith("accuse")).length;
    const caught=r.outcome==="DETECTED", perfect=caught&&shots===1;
    const hits=log.filter(e=>e.hit).length, resolved=log.filter(e=>e.hit!=null).length;
    const scored=G.scored && (!G.daily || !record.days[G.daily]);
    const xp=scored ? (caught?40:won?20:0)+(perfect?15:0)+Math.min(15,hits*5):0;
    if(scored){
      record.cases++;
      record.wins+=Number(won);
      record.streak=won?record.streak+1:0;
      record.shots+=shots;
      record.caught+=Number(caught);
      record.perfect+=Number(perfect);
      record.xp+=xp;
      if(G.daily)record.days[G.daily]=true;
      try {localStorage.setItem(key,JSON.stringify(record));}catch{}
      career();
    }
    const title={DETECTED:"Hider caught",EXTRACTED:"Hider escaped",OUT_OF_GUESSES:"Last shot missed",DEADLINE_MISSION_FAILED:"Escape prevented"}[r.outcome];
    $("verdict").textContent=title;
    const first=log.find(e=>e.slot===r.hider_slot && e.text.startsWith("Marked"));
    const firstTrack=events.find(e=>e.type==="track"&&e.slot===r.hider_slot);
    const clue=[first&&"First marked at T"+first.t,firstTrack&&"Tracked at T"+firstTrack.t].filter(Boolean).join(" · ");
    $("verdict").className=won?"success":"loss";
    const actions=log.concat(events.map(e=>({slot:e.slot,t:e.t,text:e.type==="pulse" ? e.mode+" pulse" :
      {track:"Tracked",accuse_wrong:"Wrong accusation",accuse_correct:"Correct accusation"}[e.type]}))).sort((a,b)=>a.t-b.t);
    $("findings").innerHTML='<p>Hider <b>'+name(r.hider_slot)+'</b> · Tick '+r.tick+' · '+Math.max(0,G.geo.rules.guesses-shots)+' unused guesses</p>'+
      '<h3>Secret mission · '+r.progress+'/3</h3><ol>'+r.mission.map((id,i)=>'<li>'+stationTitle(id)+(i<r.progress?' ✓ · tick '+r.credit_ticks[i]:' · incomplete')+'</li>').join("")+'</ol>'+
      '<h3>Investigation</h3>'+(clue?'<p>'+clue+'</p>':'')+'<p>'+hits+'/'+resolved+' predictions correct'+(perfect?' · Perfect capture':'')+'</p>'+
      '<div class="log">'+(actions.map(a=>'<div>T'+a.t+' · '+(a.slot==null?'':name(a.slot)+' · ')+a.text+'</div>').join("")||"No actions recorded")+'</div>'+
      '<p>'+rank()+' · +'+xp+' XP'+(scored?'':' · Unranked repeat')+' · '+record.streak+' win streak</p>';
    const note=notes[r.hider_slot].text.trim();
    if(note){
      const row=document.createElement("p");
      row.textContent="Your note on "+name(r.hider_slot)+" — "+note;
      $("findings").append(row);
    }
    return {won,title};
  }
  // play log: the human's notebook at the end of the case (marks, pins, notes, predictions and their history)
  const snapshot=()=>({notes:notes.map(({mark,pin,text,visits,prediction})=>({mark,pin,text,visits,prediction})),history:log.slice()});
  return {reset,observe,update,finish,mark,snapshot,color:i=>["#ff405c","#ffa61c","#18aa89"][names.indexOf(notes[i].mark)]};
}
