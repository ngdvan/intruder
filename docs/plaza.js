import * as T from "./three.js";

const packs = {
  "city-commercial": "building-a building-b building-d building-g detail-parasol-a detail-parasol-b",
  "city-roads": "tile-high road-straight road-crossing light-square",
  nature: "tree_oak tree_oak_fall plant_bushDetailed statue_ring",
  "fantasy-town": "fountain-round-detail stall-red stall-green hedge",
  coaster: "bench",
  car: "taxi van",
  "mini-characters": [..."abcdef"].flatMap(c => ["female","male"].map(s => "character-"+s+"-"+c)).join(" ")
};
const landmarks = {
  A: ["Fountain","fountain-round-detail"], B: ["Café","detail-parasol-a"],
  C: ["Market","stall-green"], D: ["Sculpture","statue_ring"],
  E: ["Taxi","taxi"], F: ["Kiosk","stall-red"]
};
export const stationTitle = id => landmarks[id][0];

export async function createPlaza(geo, cell) {
  const loader = new T.GLTFLoader(), models = {};
  await Promise.all(Object.entries(packs).flatMap(([pack, names]) => names.split(" ").map(async name => {
    const gltf = await loader.loadAsync("assets/"+pack+"/"+name+".glb");
    const box = new T.Box3().setFromObject(gltf.scene,true);
    models[name] = {...gltf, size:box.getSize(new T.Vector3()), center:box.getCenter(new T.Vector3())};
  })));
  const {width:w,height:h} = geo;
  const padX = w > 15 ? 5 : 5.5, padY = 3;
  const width = w+2*padX, height = h+2*padY;
  const renderer = new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:"low-power"});
  renderer.setSize(width*cell,height*cell,false);
  const scene = new T.Scene();
  // The orthographic projection keeps one simulation cell aligned with one overlay cell.
  const pitch = Math.PI/4.25, depth = 1/Math.sin(pitch);
  const camera = new T.OrthographicCamera(-width/2,width/2,height/2,-height/2,.1,120);
  camera.position.set(w/2,40*Math.sin(pitch),h*depth/2+40*Math.cos(pitch));
  camera.lookAt(w/2,0,h*depth/2);
  const sky = new T.HemisphereLight(0xfffaff,0xffd5ba,1.65);
  const sun = new T.DirectionalLight(0xfff0dc,2.15);
  sun.target.position.set(w/2,0,h*depth/2);
  sun.position.copy(sun.target.position).add(new T.Vector3(-9,17,6));
  sun.castShadow = true;
  Object.assign(sun.shadow.camera,{left:-20,right:20,top:21,bottom:-21,near:.1,far:55});
  sun.shadow.mapSize.set(2048,2048);
  sun.shadow.normalBias=.018;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  scene.add(sky,sun,sun.target);

  function place(name,x,z,span,angle=0,base=0,stretch=null) {
    const {scene:source,center,size} = models[name];
    const obj = source.clone();
    const scale = span/Math.max(size.x,size.z);
    obj.scale.set(scale,scale,scale);
    if(stretch) obj.scale.set(span/size.x,stretch[0]/size.y,stretch[1]*depth/size.z);
    obj.rotation.y=angle;
    const offset=center.clone();
    offset.y-=size.y/2;
    obj.position.set(x,base,z*depth).sub(offset.multiply(obj.scale).applyQuaternion(obj.quaternion));
    obj.traverse(m=>{if(m.isMesh){m.castShadow=true;m.receiveShadow=!name.startsWith("tree") && !name.startsWith("plant");}});
    scene.add(obj);
    return obj;
  }
  const paving = ["#ebd9bb","#e7d4b5","#eedec5","#e9d7bc","#e5cda9","#c39873"].map(color =>
    new T.MeshStandardMaterial({color,roughness:1}));
  for(let y=-3;y<h+3;y++) for(let x=-6;x<w+6;x++){
    const edge = x<0||x>=w||y<0||y>=h;
    const inset = x===0||x===w-1||y===0||y===h-1;
    const tile=place("tile-high",x+.5,y+.5,.991,0,-.12,[.12,.991]);
    const mat=paving[edge?5:inset?4:(x*7+y*13+x*y)%4];
    tile.traverse(m=>{if(m.isMesh)m.material=mat;});
  }
  const vehicles=[];
  for(let x=-5,i=0;x<w+7;x+=3.5,i++){
    place(["building-b","building-d","building-a","building-g"][i%4],x,-1.78,3.45,Math.PI);
    place(i%4===1?"road-crossing":"road-straight",x,h+1.72,3.5,0);
    if(i%2) vehicles.push(place(i%3?"van":"taxi",x,h+1.58,2.1,Math.PI/2,.3));
  }
  for(const side of [-1,1]){
    for(let y=1,i=0;y<h+1;y+=3,i++){
      place(["building-d","building-b","building-g","building-a"][i%4],side<0?-3.87:w+3.87,y,4.1,-side*Math.PI/2);
      place(i%2?"detail-parasol-a":"detail-parasol-b",side<0?-1.83:w+1.83,y+.45,1.22);
    }
    const x=side<0?-.99:w+.99;
    for(let y=0,i=0;y<h+1;y+=2,i++){
      if(i%3===1)place("bench",x,y,1.25,side*Math.PI/2);
      else place(i%5?"tree_oak":"tree_oak_fall",x,y,1.68);
      place("plant_bushDetailed",x,y+.78,.8);
      if(i%3===0)place("light-square",x-side*.42,y+1,.48);
    }
  }
  for(const [x,y] of geo.walls){
    place("hedge",x+.5,y+.5,1,0,0,[.54,1]);
    if((x+y)%3===0)place("tree_oak",x+.5,y+.5,1.18,0,.2);
    else place("plant_bushDetailed",x+.5,y+.5,.88,0,.39);
  }
  for(const [id,[x,y]] of Object.entries(geo.stations)){
    place(landmarks[id][1],x+.5,y+.5,id==="A"?1.85:1.45,id==="E"?1.15:-.2);
    if(id==="B") place("bench",x+.5,y+.88,.86);
  }
  // Cache the sunlit city. Draw pedestrians separately so no landmark can hide a player.
  vehicles.forEach(v=>v.visible=false);
  renderer.render(scene,camera);
  const background=document.createElement("canvas");
  background.width=width*cell; background.height=height*cell;
  background.getContext("2d").drawImage(renderer.domElement,0,0);
  const night=background.cloneNode();
  const dark=night.getContext("2d");
  sky.color.set(0x809add);sky.intensity=.86;
  sun.color.set(0x7399ef);sun.intensity=.85;
  renderer.render(scene,camera);
  dark.drawImage(renderer.domElement,0,0);
  dark.translate(padX*cell,padY*cell);
  function pool(x,y,r){
    const light=dark.createRadialGradient(x*cell,y*cell,0,x*cell,y*cell,r*cell);
    light.addColorStop(0,"#ffc76dad");light.addColorStop(.42,"#f697514d");light.addColorStop(1,"#ffac4500");
    dark.fillStyle=light;
    dark.fillRect((x-r)*cell,(y-r)*cell,2*r*cell,2*r*cell);
  }
  dark.globalCompositeOperation="screen";
  for(let y=1;y<h+1;y+=6)for(const x of [-.57,w+.57])pool(x,y,2.9);
  for(let x=-1;x<w+2;x+=3.5)pool(x,-.8,2.3);
  for(const [x,y] of Object.values(geo.stations))pool(x+.5,y+.5,2.1);
  sky.color.set(0xfffaff);sky.intensity=1.65;
  sun.color.set(0xfff0dc);sun.intensity=2.15;
  scene.clear();
  for(const v of vehicles){v.visible=true;scene.add(v);}
  renderer.shadowMap.enabled=false;
  sun.castShadow=false;
  sun.shadow.dispose();
  scene.add(sky,sun,sun.target);
  const actors=packs["mini-characters"].split(" ").map(name=>{
    const {scene:body,animations,size}=models[name];
    body.scale.setScalar(1.42/size.y);
    const mixer=new T.AnimationMixer(body);
    const walk=mixer.clipAction(animations.find(a=>a.name==="walk")).play();
    scene.add(body);
    const idle=mixer.clipAction(animations.find(a=>a.name==="idle")).play();
    return {body,mixer,walk,idle};
  });
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  function ambient(ctx,now,isNight){
    const time=reduced.matches?0:now/1000;
    const [x,y]=geo.stations.A;
    ctx.save();
    ctx.lineWidth=2;
    for(let i=0;i<3;i++){
      const t=(time*.63+i/3)%1;
      ctx.strokeStyle="rgba(163,248,255,"+(1-t)+")";
      ctx.beginPath();ctx.ellipse((x+.5)*cell,(y+.47)*cell,cell*(.1+t*.62),cell*(.08+t*.4),0,0,Math.PI*2);ctx.stroke();
    }
    vehicles.forEach((v,i)=>{
      const x=((time*1.28+i*7)%(vehicles.length*7))-4;
      v.position.x=x;
      if(isNight){
        const y=(h+1.58)*cell;
        const beam=ctx.createLinearGradient(x*cell,y,(x+3)*cell,y);
        beam.addColorStop(0,"#fff6aeb0");beam.addColorStop(1,"#ffd68900");
        ctx.fillStyle=beam;
        ctx.beginPath();ctx.moveTo(x*cell,y);ctx.lineTo((x+3)*cell,y-cell*.65);ctx.lineTo((x+3)*cell,y+cell*.65);ctx.fill();
      }
    });
    ctx.restore();
  }
  function crowd(ctx,count,at,dir,moving,f,now){
    actors.forEach(({body,mixer,walk,idle},i)=>{
      body.visible=i<count;
      if(!body.visible)return;
      const [x,y]=at(i);
      body.position.set(x+.5,0,(y+.89)*depth);
      body.rotation.y=dir[i];
      idle.enabled=!moving[i] || f>=1;
      walk.enabled=!idle.enabled;
      mixer.setTime(walk.enabled?f*walk.getClip().duration:reduced.matches?0:now*.001+i);
      ctx.fillStyle="rgba(62,39,24,.23)";
      ctx.beginPath();ctx.ellipse((x+.55)*cell,(y+.87)*cell,.32*cell,.13*cell,0,0,Math.PI*2);ctx.fill();
    });
    renderer.render(scene,camera);
    ctx.drawImage(renderer.domElement,-padX*cell,-padY*cell);
  }
  return {background,night,ambient,crowd,padX,padY,fullPad:padX};
}

