import test from "node:test";
import assert from "node:assert/strict";
import worker from "./worker.mjs";
import {movement,valid,MAX_BYTES} from "../docs/movement.js";

const positions=[[0,0],[4,3],[9,17]];
const detector={kind:"observe",arg:-1};
const log={
  id:crypto.randomUUID(),tester:"secret",client:{ua:"secret"},role:"detector",map:"city",seed:11,
  models:{hider:{ticks:100},detector:{ticks:200}},initial:{positions},
  ticks:[{ms:500,human:detector,positions}],
  result:{status:"finished",terminal:{outcome:"DETECTED"},notebook:"secret",
    revelation:{mission:["A","B","F"],hider_slot:1}}
};
const data=movement(log,crypto.randomUUID());
const origin="https://ngdvan.github.io";
const allow={limit:async()=>({success:true})};
const deny={limit:async()=>({success:false})};
function send(body=data,overrides={},options={}){
  const {method="POST",site=origin}=options;
  const req=new Request("https://worker.example/v1/cases",{
    method,headers:{"Origin":site,"Content-Type":"application/json"},
    body:method==="POST"?JSON.stringify(body):undefined
  });
  return worker.fetch(req,{GAME_ORIGIN:origin,NETWORK:allow,PLAYER:allow,...overrides});
}
test("minimal records preserve actions and exclude local fields",()=>{
  assert.ok(valid(data));
  assert.ok(!JSON.stringify(data).includes("secret"));
  const incomplete=movement({...log,result:{status:"abandoned"}},data.participant);
  assert.ok(valid(incomplete));
  assert.equal(incomplete.slot,null);
  assert.equal(incomplete.mission,null);
  assert.ok(!valid({...incomplete,slot:1}));
  const hider=movement({...log,role:"hider",initial:{positions,me:{slot:0,mission:["D","C","A"]}},
    ticks:[{ms:400,positions,human:{move:6},ai:detector}]},data.participant);
  assert.ok(valid(hider));
  assert.equal(hider.ticks[0].move,6);
});
test("no read route, wrong origins and throttled writes rejected",async()=>{
  assert.equal((await send(data,{}, {method:"GET"})).status,405);
  assert.equal((await send(data,{}, {site:"https://example.org"})).status,403);
  assert.equal((await send(data,{}, {method:"OPTIONS"})).status,204);
  for(const name of ["NETWORK","PLAYER"])
    assert.equal((await send(data,{[name]:deny})).status,429);
});
test("reject malformed, identifying and oversized payloads",async()=>{
  for(const change of [{tester:"abc"},{consent:false},{participant:"../"},{ticks:[]},
    {initial:[[10,17],...positions.slice(1)]},{ticks:[{...data.ticks[0],note:"private"}]},
    {ticks:[{...data.ticks[0],detector:["accuse",3]}]}]){
    assert.equal((await send({...data,...change})).status,422);
  }
  assert.equal((await send("x".repeat(MAX_BYTES))).status,413);
});
test("idempotent writes and retryable R2 errors",async()=>{
  const calls=[];
  const CASES={put:async(...args)=>{calls.push(args);return calls.length===1?{}:null;}};
  for(let i=0;i<2;i++)assert.equal((await send(data,{CASES})).status,204);
  assert.deepEqual(calls[0],calls[1]);
  const [key,body,options]=calls[0];
  assert.equal(key,"v1/"+data.participant+"/"+data.id+".json");
  assert.equal(options.onlyIf.etagDoesNotMatch,"*");
  assert.deepEqual(JSON.parse(body),data);
  assert.equal((await send(data,{CASES:{put:async()=>{throw Error();}}})).status,503);
});
