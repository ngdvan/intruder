import {stationTitle} from "./plaza.js?v=17";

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

export function createCaseReport(G, name) {
  let log=[], marked=new Set();
  function reset(){
    log=[];
    marked.clear();
  }
  function toggleMark(slot){
    if(marked.has(slot))marked.delete(slot);
    else marked.add(slot);
    log.push({slot,t:G.st.t,text:marked.has(slot)?"Marked High":"Removed mark"});
    return marked.has(slot)?"High":"";
  }
  function finish(){
    const r=G.st.reveal;
    const won=["DETECTED","DEADLINE_MISSION_FAILED"].includes(r.outcome);
    const events=G.st.events, shots=events.filter(e=>e.type.startsWith("accuse")).length;
    const caught=r.outcome==="DETECTED", perfect=caught&&shots===1;
    const scored=G.scored && (!G.daily || !record.days[G.daily]);
    const xp=scored ? (caught?40:won?20:0)+(perfect?15:0):0;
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
      '<h3>Investigation</h3>'+(clue?'<p>'+clue+'</p>':'')+(perfect?'<p>Perfect capture</p>':'')+
      '<div class="log">'+(actions.map(a=>'<div>T'+a.t+' · '+(a.slot==null?'':name(a.slot)+' · ')+a.text+'</div>').join("")||"No actions recorded")+'</div>'+
      '<p>'+rank()+' · +'+xp+' XP'+(scored?'':' · Unranked repeat')+' · '+record.streak+' win streak</p>';
    return {won,title};
  }
  return {reset,finish,toggleMark,color:i=>marked.has(i)?"#ff405c":null};
}
