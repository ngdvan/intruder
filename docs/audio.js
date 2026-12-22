// Local effects supplement the existing game score. Only public clock and user actions drive them.
let context, output, heartbeat;
function unlock(){
  if(!window.AudioContext)return;
  if(!context){
    context=new AudioContext();
    output=context.createGain();
    output.connect(context.destination);
  }
  if(context.state==="suspended")context.resume();
  mute();
}
export function mute(){
  if(output)output.gain.value=SND.on ? .47 : 0;
}
function tone(from,to,time,duration,volume){
  if(!context||!SND.on)return;
  const osc=context.createOscillator(), gain=context.createGain();
  osc.frequency.setValueAtTime(from,time);
  osc.frequency.exponentialRampToValueAtTime(to,time+duration);
  gain.gain.setValueAtTime(.001,time);
  gain.gain.exponentialRampToValueAtTime(volume,time+.009);
  gain.gain.exponentialRampToValueAtTime(.001,time+duration);
  osc.connect(gain).connect(output);
  osc.start(time);osc.stop(time+duration);
}
export function pressure(on){
  if(!on){clearInterval(heartbeat);heartbeat=null;return;}
  if(heartbeat)return;
  unlock();
  function beat(){
    if(!context||document.hidden)return;
    const t=context.currentTime;
    tone(90,43,t,.17,.39);tone(74,45,t+.17,.16,.22);
  }
  beat();
  heartbeat=setInterval(beat,910);
}
export function trigger(delay){
  unlock();
  if(!context || !SND.on)return;
  const t=context.currentTime+delay;
  const data=context.createBuffer(1,Math.floor(.22*context.sampleRate),context.sampleRate);
  const wave=data.getChannelData(0);
  for(let i=0;i<wave.length;i++)wave[i]=(Math.random()*2-1)*Math.exp(-8*i/wave.length)*.52;
  const noise=context.createBufferSource();
  noise.buffer=data;
  noise.connect(output);noise.start(t);
  tone(185,36,t,.32,.7);
}
