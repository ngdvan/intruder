const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const tau = Math.PI * 2;
const visits = new Map();
let shot = null;

export function resetEffects() {
  visits.clear();
  shot = null;
}

export function arrivals(stations, before, after, arrivalTime) {
  for (const [id, [x,y]] of Object.entries(stations)) {
    if (after.some(([a,b],i) => a===x && b===y && (before[i][0]!==x || before[i][1]!==y))) {
      visits.set(id,arrivalTime);
    }
  }
}

export function aim(slot, commit) {
  shot = {slot, commit, start:performance.now(), duration:reduced.matches ? 250 : 1370};
}
export const aiming = () => !!shot;
// Ease the last part of a moving runner's stride through the targeting sequence.
export function motionTime(now){
  if (!shot || reduced.matches) return now;
  return shot.start+(now-shot.start)*.18;
}
export const active = () => aiming() || visits.size > 0;

export function advance(now) {
  for (const [id,t] of visits) if (now-t >= 850) visits.delete(id);
  if (shot && now-shot.start >= shot.duration) {
    const {commit} = shot;
    shot = null;
    commit();
  }
}

function circle(ctx,r) {
  ctx.beginPath();
  ctx.arc(0,0,r,0,tau);
}

export function station(ctx, id, x, y, cell, now) {
  const t = (now-visits.get(id))/850;
  if (!(t>=0 && t<1)) return false;
  ctx.save();
  ctx.translate((x+.5)*cell,(y+.5)*cell);
  ctx.scale(cell,cell);
  ctx.globalAlpha = Math.min(1,2*(1-t));
  const glow = ctx.createRadialGradient(0,0,.12,0,0,1.55);
  glow.addColorStop(0,"#fff9bc");
  glow.addColorStop(.54,"#ffbe3799");
  glow.addColorStop(1,"#ffc33800");
  ctx.fillStyle=glow;
  ctx.fillRect(-1.55,-1.55,3.1,3.1);
  ctx.strokeStyle="#fffce6";
  ctx.lineWidth=.067;
  circle(ctx,reduced.matches ? .84 : .55+.94*Math.sqrt(t));
  ctx.stroke();
  if (!reduced.matches) {
    for (let i=0;i<8;i++) {
      ctx.rotate(tau/8);
      ctx.fillStyle=i%2 ? "#fff" : "#ffac12";
      ctx.fillRect(-.04,.62+t,.08,.29*(1-t));
    }
  }
  ctx.restore();
  return true;
}

export function camera(now,at,slot,revealedAt){
  if(reduced.matches)return null;
  if(shot){
    const t=(now-shot.start)/shot.duration;
    const ease=Math.min(1,t/.4,Math.max(0,(1-t)/.23));
    return {point:at(shot.slot),scale:1+1.2*ease*ease*(3-2*ease)};
  }
  const t=(now-revealedAt)/1600;
  if(slot>=0 && t>=0 && t<1)return {point:at(slot),scale:1+1.25*Math.sin(Math.PI*t)**2};
  return null;
}

export function crosshair(ctx, at, cell, now) {
  if (!shot) return;
  const [x,y] = at(shot.slot);
  const t = Math.min(1,(now-shot.start)/shot.duration);
  const impact = Math.max(0,(t-.55)/.45);
  const r = reduced.matches ? .72 : .7+.95*Math.max(0,1-t/.38)**2+.25*impact;
  ctx.save();
  ctx.translate((x+.5)*cell,(y+.42)*cell);
  ctx.scale(cell,cell);
  ctx.lineCap="round";
  if (!reduced.matches && t>.34 && t<.55) {
    const progress = (t-.34)/.21;
    const beam=ctx.createLinearGradient(-4,3,0,0);
    beam.addColorStop(0,"#ff6e1700");
    beam.addColorStop(.85,"#ff7a18");
    beam.addColorStop(1,"#fffadd");
    ctx.save();
    ctx.translate(-8*(1-progress),6*(1-progress));
    ctx.strokeStyle=beam;
    ctx.lineWidth=.14;
    ctx.beginPath();ctx.moveTo(-4,3);ctx.lineTo(0,0);ctx.stroke();
    ctx.restore();
  }
  ctx.globalAlpha=1-impact;
  for (const [color,width] of [["#291820",.13],["#ff4246",.073]]) {
    ctx.strokeStyle=color;
    ctx.lineWidth=width;
    circle(ctx,r);
    for (let i=0;i<4;i++) {
      ctx.rotate(tau/4);
      ctx.moveTo(0,r*.49);ctx.lineTo(0,r+.24);
    }
    ctx.stroke();
  }
  ctx.fillStyle="#ff3535";
  circle(ctx,.085);ctx.fill();
  if (impact && !reduced.matches) {
    ctx.fillStyle="#fff5b0";
    circle(ctx,.48*(1-impact));ctx.fill();
    for(let i=0;i<12;i++) {
      ctx.rotate(tau/12);
      ctx.fillStyle=i%2 ? "#fff" : "#ff6d20";
      ctx.fillRect(-.045,.18+impact*1.28,.09,.5*(1-impact));
    }
  }
  ctx.restore();
}
