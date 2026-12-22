// This schema is deliberately narrower than the private local playlog.
export const CONSENT = "agent-improvement-v1";
export const SCHEMA = "anomaly.movement/1";
export const MAX_BYTES = 65536;
const uuid = x => typeof x === "string" && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(x);
const int = (x, max) => Number.isSafeInteger(x) && x >= 0 && x <= max;
const pair = a => Array.isArray(a) && a.length === 2;
const cell = a => pair(a) && int(a[0],9) && int(a[1],17);
const exact = (obj, keys) => obj && typeof obj === "object" && !Array.isArray(obj)
  && Object.keys(obj).length === keys.length && keys.every(k=>Object.hasOwn(obj,k));

export function movement(log, participant) {
  const hider = log.role === "hider";
  const finished = log.result.status === "finished";
  return {
    schema: SCHEMA, consent: CONSENT, participant, id: log.id,
    role: log.role, map: log.map, seed: log.seed,
    modelTicks: hider ? log.models.detector.ticks : log.models.hider.ticks,
    initial: log.initial.positions,
    slot: hider ? log.initial.me.slot : finished ? log.result.revelation.hider_slot : null,
    mission: hider ? log.initial.me.mission : finished ? log.result.revelation.mission : null,
    outcome: finished ? log.result.terminal.outcome : "abandoned",
    ticks: log.ticks.map(({ms, human, ai, positions})=>{
      const detector = hider ? ai : human;
      return {ms, positions, move:hider ? human.move : null, detector:[detector.kind,detector.arg]};
    })
  };
}

export function valid(data) {
  if (!exact(data,["schema","consent","participant","id","role","map","seed","modelTicks",
    "initial","slot","mission","outcome","ticks"])) return false;
  const {participant,id,role,map,initial,slot,mission,outcome,ticks} = data;
  if (data.schema !== SCHEMA || data.consent !== CONSENT || !uuid(participant) || !uuid(id)
    || !["hider","detector"].includes(role) || !["city","castle","winter","space","harbor","haunted"].includes(map)
    || !int(data.seed,Number.MAX_SAFE_INTEGER) || !int(data.modelTicks,Number.MAX_SAFE_INTEGER)
    || !["DETECTED","EXTRACTED","DEADLINE_MISSION_FAILED","OUT_OF_GUESSES","abandoned"].includes(outcome)
    || !Array.isArray(initial) || initial.length < 3 || initial.length > 11 || !initial.every(cell)
    || !Array.isArray(ticks) || ticks.length < 1 || ticks.length > 180) return false;
  if (role === "detector" && outcome === "abandoned") {
    if (slot !== null || mission !== null) return false;
  } else if (!int(slot,initial.length-1) || !Array.isArray(mission) || mission.length !== 3
    || !mission.every(m=>typeof m==="string" && /^[A-F]$/.test(m))) return false;
  let last = 0;
  for (const tick of ticks) {
    if (!exact(tick,["ms","positions","move","detector"]) || !int(tick.ms,Number.MAX_SAFE_INTEGER)
      || tick.ms < last || !Array.isArray(tick.positions) || tick.positions.length !== initial.length
      || !tick.positions.every(cell) || !pair(tick.detector)
      || (role === "hider" ? !int(tick.move,8) : tick.move !== null)) return false;
    last = tick.ms;
    const [kind,arg] = tick.detector;
    if (kind === "observe" ? arg !== -1 :
      ["push","pull"].includes(kind) ? !int(arg,35) :
      ["track","accuse"].includes(kind) ? !int(arg,initial.length-1) : true) return false;
  }
  return true;
}
