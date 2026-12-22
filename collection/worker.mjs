import {valid, MAX_BYTES} from "../docs/movement.js";

async function boundedJSON(request) {
  const reader = request.body.getReader();
  const bytes = new Uint8Array(MAX_BYTES);
  let size = 0;
  while (true) {
    const {done,value} = await reader.read();
    if (done) break;
    if (size + value.length > MAX_BYTES) {
      void reader.cancel();
      return null;
    }
    bytes.set(value,size);
    size += value.length;
  }
  return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes.subarray(0,size)));
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== "/v1/cases" || url.search) return new Response(null,{status:404});
    if (!env.GAME_ORIGIN || request.headers.get("Origin") !== env.GAME_ORIGIN)
      return new Response(null,{status:403});
    const reply = (status,extra={}) => new Response(null,{status,headers:{
      "Access-Control-Allow-Origin":env.GAME_ORIGIN, "Vary":"Origin", "Cache-Control":"no-store", ...extra
    }});
    if (request.method === "OPTIONS") return reply(204,{
      "Access-Control-Allow-Methods":"POST","Access-Control-Allow-Headers":"Content-Type",
      "Access-Control-Max-Age":"600"
    });
    if (request.method !== "POST") return reply(405);
    const limited = ()=>reply(429,{"Retry-After":"60"});
    const key = request.headers.get("CF-Connecting-IP") || "unknown";
    if (!(await env.NETWORK.limit({key})).success) return limited();
    if (request.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json"
      || request.headers.has("Content-Encoding")) return reply(415);
    if (Number(request.headers.get("Content-Length")) > MAX_BYTES) return reply(413);
    if (!request.body) return reply(400);
    let data;
    try { data = await boundedJSON(request); } catch { return reply(400); }
    if (data === null) return reply(413);
    if (!valid(data)) return reply(422);
    if (!(await env.PLAYER.limit({key:data.participant})).success) return limited();
    // Conditional writes make retries safe, including a lost response after a successful PUT.
    const object = "v1/"+data.participant+"/"+data.id+".json";
    try {
      await env.CASES.put(object,JSON.stringify(data),{
        onlyIf:{etagDoesNotMatch:"*"},httpMetadata:{contentType:"application/json"}
      });
      return reply(204);
    } catch { return reply(503); }
  }
};
