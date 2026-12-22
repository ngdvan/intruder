import * as T from "./three.js";

/* Map themes (visual only). Every theme dresses the SAME grid: walls, stations, spawn and rules come from the
   exported config, so the trained Hider plays the map it was trained on. A theme only changes models, colours,
   lighting and station names. All models: Kenney CC0 (see README.md). */
const characters = [..."abcdef"].flatMap(c => ["female","male"].map(s => "mini-characters/character-"+s+"-"+c));
const shared = ["city-roads/tile-high", ...characters];  // tile-high: ground tiles and water strips (recoloured)

const city = {
  name: "City Plaza",
  models: ["city-commercial/building-a","city-commercial/building-b","city-commercial/building-d","city-commercial/building-g",
    "city-commercial/detail-parasol-a","city-commercial/detail-parasol-b","city-roads/road-straight","city-roads/road-crossing",
    "city-roads/light-square","nature/tree_oak","nature/tree_oak_fall","nature/plant_bushDetailed","nature/statue_ring",
    "fantasy-town/fountain-round-detail","fantasy-town/stall-red","fantasy-town/stall-green","fantasy-town/hedge",
    "coaster/bench","car/taxi","car/van"],
  landmarks: { A:["Fountain","fountain-round-detail",1.85,-.2], B:["Café","detail-parasol-a",1.45,-.2], C:["Market","stall-green",1.45,-.2],
    D:["Sculpture","statue_ring",1.45,-.2], E:["Taxi","taxi",1.45,1.15], F:["Kiosk","stall-red",1.45,-.2] },
  paving: ["#ebd9bb","#e7d4b5","#eedec5","#e9d7bc","#e5cda9","#c39873"],
  ripple: "A", headlights: true,
  build({place,w,h,vehicle}) {
    for(let x=-5,i=0;x<w+7;x+=3.5,i++){
      place(["building-b","building-d","building-a","building-g"][i%4],x,-1.78,3.45,Math.PI);
      place(i%4===1?"road-crossing":"road-straight",x,h+1.72,3.5,0);
      if(i%2) vehicle(place(i%3?"van":"taxi",x,h+1.58,2.1,Math.PI/2,.3));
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
  },
  wall({place},x,y){
    place("hedge",x+.5,y+.5,1,0,0,[.54,1]);
    if((x+y)%3===0)place("tree_oak",x+.5,y+.5,1.18,0,.2);
    else place("plant_bushDetailed",x+.5,y+.5,.88,0,.39);
  },
  station({place},id,x,y){ if(id==="B") place("bench",x+.5,y+.88,.86); },
};

const harbor = {
  name: "Pirate Harbor",
  models: ["pirate/tower-complete-small","pirate/tower-complete-large","pirate/castle-wall","pirate/castle-gate","pirate/tower-watch",
    "pirate/palm-detailed-straight","pirate/palm-detailed-bend","pirate/palm-straight","pirate/barrel","pirate/crate","pirate/crate-bottles",
    "pirate/chest","pirate/cannon","pirate/flag-pirate-high","pirate/boat-row-small","pirate/rocks-sand-a","pirate/rocks-sand-b",
    "pirate/grass-plant","watercraft/buoy","watercraft/buoy-flag","watercraft/boat-fishing-small","watercraft/boat-sail-a",
    "watercraft/boat-tug-a","watercraft/cargo-container-a","watercraft/cargo-pile-a"],
  landmarks: { A:["Watchtower","tower-watch",1.55,0], B:["Cannon","cannon",1.25,.6], C:["Treasure","chest",.95,-.4],
    D:["Jolly Roger","flag-pirate-high",1.05,.3], E:["Rowboat","boat-row-small",1.5,1.1], F:["Cargo","crate-bottles",.95,.2] },
  paving: ["#ead3a2","#e5cc98","#efdbaf","#e8d09e","#b98c5a","#d9bd84"],
  water: [.65, 3.2, "#3a9cc4"], lane: {speed: .9, len: 30},
  light: {sky:[0xfff8f0,0xf6d7aa,1.6], sun:[0xfff0d2,2.2]},
  build({place,w,h,vehicle,strip}) {
    strip(h+.7,h+3.4,"#3a9cc4");
    for(let x=-5,i=0;x<w+7;x+=3.5,i++){
      if(i%3===1) place("tower-complete-small",x,-1.6,2.6,0);
      else place("castle-wall",x,-1.45,3.5,0);
      place(i%2?"palm-detailed-bend":"palm-detailed-straight",x+1.7,-.75,1.5,i);
    }
    const boats=["boat-tug-a","boat-fishing-small","boat-sail-a","boat-row-small"];
    boats.forEach((b,i)=>vehicle(place(b,0,h+2.1,b==="boat-row-small"?1.4:2.2,Math.PI/2,0),i*7.5));
    for(let x=-4;x<w+5;x+=4.3)place(x%2?"buoy":"buoy-flag",x,h+3.05,.55);
    for(const side of [-1,1]){
      const out=side<0?-3.6:w+3.6, mid=side<0?-2.1:w+2.1, x=side<0?-.95:w+.95;
      for(let y=0,i=0;y<h+1;y+=3,i++){
        place(["cargo-pile-a","cargo-container-a","rocks-sand-a","cargo-container-a","rocks-sand-b"][i%5],out,y+.5,2.3,i*.7+side);
        place(i%2?"barrel":"crate",mid,y+1.4,.85,i);
      }
      for(let y=0,i=0;y<h+1;y+=2,i++){
        if(i%3===1)place("barrel",x,y,.8,i);
        else place(i%2?"palm-detailed-bend":"palm-straight",x,y,1.45,i*1.3);
        place("grass-plant",x,y+.8,.7,i);
      }
    }
  },
  wall({place},x,y){
    const k=(x*5+y*3)%4;
    place(["crate","crate-bottles","barrel","crate"][k],x+.5,y+.5,k===2?.85:.95,(x+y)*.4);
    if(k===0)place("barrel",x+.5,y+.45,.55,0,.72);
  },
  station({place},id,x,y){ if(id==="F") place("crate",x+.95,y+.15,.6,.5); if(id==="B") place("barrel",x+.05,y+.95,.45); },
};

const winter = {
  name: "Winter Market",
  models: ["holiday/tree-decorated-snow","holiday/tree-snow-a","holiday/tree-snow-b","holiday/tree-snow-c","holiday/snowman-hat",
    "holiday/reindeer","holiday/nutcracker","holiday/sled","holiday/present-a-round","holiday/present-b-cube","holiday/snow-pile",
    "holiday/snow-bunker","holiday/lantern","holiday/bench","holiday/candy-cane-red","holiday/trainset-rail-straight",
    "holiday/train-locomotive","holiday/train-tender","holiday/train-wagon","holiday/train-wagon-logs","holiday/rocks-small",
    "holiday/gingerbread-man"],
  landmarks: { A:["Big Tree","tree-decorated-snow",1.45,0], B:["Snowman","snowman-hat",1.0,-.3], C:["Reindeer","reindeer",1.05,-.6],
    D:["Nutcracker","nutcracker",.75,-.2], E:["Sled","sled",1.1,1.1], F:["Presents","present-a-round",.75,0] },
  paving: ["#f2f5f9","#ecf0f6","#f6f8fb","#e8edf4","#d2dce8","#c3cfdd"],
  lane: {speed: 1.0, len: 24}, headlights: true,
  light: {sky:[0xeef4ff,0xd6e3f3,1.75], sun:[0xfff4e6,1.9]},
  build({place,w,h,vehicle}) {
    for(let x=-6,i=0;x<w+7;x+=1.3,i++){
      place(["tree-snow-a","tree-snow-b","tree-snow-c"][i%3],x,-2.35,1.35,i);
      place(["tree-snow-c","tree-snow-a","tree-snow-b"][i%3],x+.65,-1.2,1.15,i*2);
    }
    for(let x=-6;x<w+6;x+=1)place("trainset-rail-straight",x+.5,h+1.75,1.0,0);
    const train=[["train-locomotive",1.5,5.1],["train-tender",.8,3.95],["train-wagon",1.55,2.75],["train-wagon-logs",1.5,1.2],["train-wagon",1.55,-.35]];
    train.forEach(([n,s,off])=>vehicle(place(n,0,h+1.75,s,0),off));
    for(let x=-5;x<w+5;x+=2.6)place("snow-pile",x,h+2.75,1.3,x);
    for(const side of [-1,1]){
      const x=side<0?-.95:w+.95;
      for(let y=0,i=0;y<h+1;y+=2,i++){
        if(i%3===1)place("bench",x,y,1.0,side*Math.PI/2);
        else place(["tree-snow-a","tree-snow-b","tree-snow-c"][i%3],x,y,1.25,i);
        if(i%3===0)place("lantern",x-side*.45,y+1,.32);
        place("snow-pile",x,y+.85,.7,i);
      }
      for(let y=-.5,i=0;y<h+2;y+=1.5,i++){
        place(["tree-snow-b","tree-snow-c","tree-snow-a"][i%3],side<0?-2.3:w+2.3,y,1.4,i);
        place(["tree-snow-a","tree-snow-b","tree-snow-c"][i%3],side<0?-3.7-(i%2)*.5:w+3.7+(i%2)*.5,y+.6,1.6,i);
      }
    }
  },
  wall({place},x,y){
    place("snow-bunker",x+.5,y+.5,1.0,0);
    place(["tree-snow-a","tree-snow-b","tree-snow-c"][(x*2+y)%3],x+.5,y+.45,(x+y)%2?.95:.8,x,.08);
    if((x+y)%3===1)place("rocks-small",x+.25,y+.85,.4,x,.05);
  },
  station({place},id,x,y){
    if(id==="F"){place("present-b-cube",x+.95,y+.25,.42,.4);place("present-a-round",x+.1,y+.95,.36);}
    if(id==="A"){place("candy-cane-red",x+1.15,y+.8,.35,.3);place("gingerbread-man",x-.15,y+.95,.28,.2);}
  },
};

const haunted = {
  name: "Haunted Graveyard",
  models: ["graveyard/crypt-large","graveyard/crypt-a","graveyard/crypt-b","graveyard/crypt-small","graveyard/altar-stone",
    "graveyard/pumpkin-tall-carved","graveyard/pumpkin-carved","graveyard/pillar-obelisk","graveyard/coffin","graveyard/fire-basket",
    "graveyard/iron-fence","graveyard/pine-crooked","graveyard/pine-fall-crooked","graveyard/pine","graveyard/gravestone-cross",
    "graveyard/gravestone-round","graveyard/gravestone-bevel","graveyard/gravestone-broken","graveyard/stone-wall",
    "graveyard/stone-wall-damaged","graveyard/lightpost-single","graveyard/lantern-candle","graveyard/character-ghost",
    "graveyard/road","graveyard/bench-damaged","graveyard/rocks-tall","graveyard/candle-multiple"],
  landmarks: { A:["Crypt","crypt-small",1.35,0], B:["Altar","altar-stone",1.0,0], C:["Pumpkins","pumpkin-tall-carved",.55,-.4],
    D:["Obelisk","pillar-obelisk",.5,0], E:["Coffin","coffin",.75,1.2], F:["Bonfire","fire-basket",.6,0] },
  paving: ["#6f7b5b","#6a7656","#748060","#677352","#5b5447","#4b453a"],
  lane: {speed: .55, len: 26}, glow: true,
  light: {sky:[0xb7aee0,0x6c6250,1.25], sun:[0xffc79c,1.55]},
  night: {sky:[0x6b74b8,.7], sun:[0x6d86d8,.55]},
  build({place,w,h,vehicle}) {
    for(let x=-6,i=0;x<w+7;x+=1.15,i++)place(i%3?"pine":"pine-crooked",x,-2.55,1.3,i);
    for(let x=-5,i=0;x<w+6;x+=2.35,i++)place(i%2?"crypt-large":"crypt-small",x,-1.25,i%2?2.1:1.6,0);
    for(let x=-6;x<w+6;x+=.95)place("road",x+.5,h+1.75,1.0,0);
    for(let i=0;i<4;i++)vehicle(place("character-ghost",0,h+1.6+(i%2)*.4,.75,Math.PI/2,.35),i*6.5);
    for(let x=-5,i=0;x<w+6;x+=1.7,i++)place(["gravestone-cross","gravestone-round","gravestone-bevel","gravestone-broken"][i%4],x,h+2.85,.55,0);
    for(const side of [-1,1]){
      const xf=side<0?-.45:w+.45;
      for(let y=0;y<h;y++)place(y%5===2?"stone-wall-damaged":"iron-fence",xf,y+.5,1.0,Math.PI/2);
      for(let y=0,i=0;y<h+1;y+=2,i++){
        place(["pine","pine-crooked","pine-fall-crooked"][i%3],side<0?-1.3:w+1.3,y+.3,1.25,i);
        if(i%3===0)place("lightpost-single",side<0?-.85:w+.85,y+1.2,.45,side*Math.PI/2);
      }
      for(let y=-.4,i=0;y<h+2;y+=1.3,i++)for(let c=0;c<3;c++)
        place(["gravestone-cross","gravestone-round","gravestone-bevel","gravestone-broken","rocks-tall"][(i+c*2)%5],
          side<0?-2.4-c*1.05:w+2.4+c*1.05,y+(c%2)*.55,c===2&&i%4===1?1.0:.55,0);
    }
  },
  wall({place},x,y){
    const k=(x*3+y*5)%4;
    place(["gravestone-cross","gravestone-round","gravestone-bevel","gravestone-broken"][k],x+.5,y+.42,.62,0);
    place("stone-wall",x+.5,y+.9,1.0,0);
    if(k===1)place("pumpkin-carved",x+.2,y+.75,.3,.3);
    if(k===3)place("candle-multiple",x+.8,y+.7,.28);
  },
  station({place},id,x,y){
    if(id==="C"){place("pumpkin-carved",x+.95,y+.6,.42,.6);place("pumpkin-carved",x+.05,y+.95,.34,-.4);}
    if(id==="B"){place("candle-multiple",x+.5,y+.05,.3);place("lantern-candle",x+1.1,y+.6,.25);}
  },
};

const castle = {
  name: "Castle Courtyard",
  models: ["castle/tower-square","castle/tower-square-top-roof","castle/tower-hexagon-base","castle/tower-hexagon-roof","castle/wall",
    "castle/wall-doorway","castle/tree-large","castle/tree-small","castle/siege-catapult","castle/siege-ballista","castle/siege-trebuchet",
    "castle/flag-banner-long","castle/rocks-large","castle/rocks-small","castle/wall-half","fantasy-town/cart","fantasy-town/cart-high",
    "fantasy-town/fountain-square-detail","fantasy-town/banner-red","fantasy-town/banner-green","fantasy-town/lantern",
    "fantasy-town/rock-wide","fantasy-town/tree-high-round","fantasy-town/road"],
  landmarks: { A:["Fountain","fountain-square-detail",1.85,0], B:["Catapult","siege-catapult",1.4,-.4], C:["Hay Cart","cart-high",1.05,.5],
    D:["Ballista","siege-ballista",1.15,-.8], E:["Banner","flag-banner-long",.7,0], F:["Trebuchet","siege-trebuchet",1.35,.3] },
  paving: ["#d3cab9","#cdc3b1","#d8d0c1","#c9bfac","#a89c87","#7f9a5a"],
  ripple: "A", lane: {speed: .8, len: 26},
  light: {sky:[0xfffaf2,0xd9c9a8,1.6], sun:[0xfff0da,2.1]},
  build({place,w,h,vehicle,strip}) {
    for(let x=-6;x<w+6;x++)place(x===Math.floor(w/2)?"wall-doorway":"wall",x+.5,-.85,1.05,x===Math.floor(w/2)?Math.PI/2:0);
    for(let x=-5;x<w+6;x+=4.5){
      place("tower-square",x,-1.05,1.5,0); place("tower-square-top-roof",x,-1.05,1.5,0,1.96);
      place("banner-red",x+1.05,-.32,.42,0,.25);
    }
    for(let x=-6,i=0;x<w+7;x+=1.4,i++)place(i%2?"tree-large":"tree-high-round",x,-2.45,1.25,i);
    for(let x=-6;x<w+6;x+=1)place("road",x+.5,h+1.5,1.0,0);
    strip(h+2.25,h+3.4,"#4a8fb4");
    ["cart","cart-high","cart"].forEach((c,i)=>vehicle(place(c,0,h+1.5,1.25,Math.PI/2,0),i*8.5));
    for(const side of [-1,1]){
      const xw=side<0?-.55:w+.55;
      for(let y=0;y<h;y++)place("wall",xw,y+.5,1.0,Math.PI/2);
      for(let y=2;y<h;y+=5){place("tower-hexagon-base",xw,y,1.3,0);place("tower-hexagon-roof",xw,y,1.4,0,1.85);}
      for(let y=0,i=0;y<h+2;y+=1.6,i++){
        place(i%2?"tree-large":"tree-small",side<0?-1.9:w+1.9,y,1.15,i);
        place(i%3?"tree-high-round":"tree-large",side<0?-3.3-(i%2)*.6:w+3.3+(i%2)*.6,y+.7,1.35,i);
        if(i%4===2)place("rocks-large",side<0?-4.6:w+4.6,y,1.2,i);
      }
    }
  },
  wall({place},x,y){
    place("wall-half",x+.5,y+.5,1.0,0);
    if((x+y)%4===0)place("lantern",x+.5,y+.5,.18,0,.64);
  },
  station({place},id,x,y){ if(id==="E") place("banner-green",x+1.0,y+.5,.4,0); if(id==="C") place("rocks-small",x+1.0,y+.9,.45); },
};

const space = {
  name: "Moon Base",
  models: ["space/hangar_largeA","space/hangar_roundGlass","space/hangar_smallA","space/satelliteDish_large",
    "space/satelliteDish","space/machine_generatorLarge","space/machine_barrel","space/rover","space/rock_crystalsLargeA","space/rock_crystals",
    "space/rock_largeA","space/rock_largeB","space/rocks_smallA","space/crater","space/craterLarge","space/turret_double",
    "space/craft_speederA","space/craft_cargoA","space/craft_racer","space/terrain_roadStraight","space/barrels","space/meteor"],
  landmarks: { A:["Dish","satelliteDish_large",1.25,-.6], B:["Generator","machine_generatorLarge",1.05,0], C:["Rover","rover",.8,.8],
    D:["Crystals","rock_crystalsLargeA",1.0,0], E:["Turret","turret_double",1.0,.6], F:["Dome","hangar_roundGlass",1.6,0] },
  paving: ["#c3c4c9","#bdbec4","#c8c9ce","#b8b9bf","#8f939e","#a39c92"],
  lane: {speed: 1.6, len: 30}, headlights: true,
  light: {sky:[0xeef0ff,0x8c8578,1.5], sun:[0xffffff,2.4]},
  night: {sky:[0x6d78b8,.75], sun:[0x8aa0f0,.8]},
  build({place,w,h,vehicle}) {
    for(let x=-5,i=0;x<w+7;x+=3.2,i++){
      place(i%2?"hangar_smallA":"hangar_largeA",x,-1.6,2.9,0);
      if(i%2)place("satelliteDish",x+1.6,-.55,.8,i);
    }
    for(let x=-6;x<w+6;x++)place("terrain_roadStraight",x+.5,h+1.65,1.0,Math.PI/2);
    [["craft_speederA",1.6],["craft_cargoA",1.4],["craft_racer",1.3]].forEach(([c,s],i)=>vehicle(place(c,0,h+1.6,s,Math.PI/2,.35),i*10));
    for(let x=-5;x<w+5;x+=2.3)place(x%3<1?"craterLarge":"crater",x,h+2.8,1.0,x);
    for(const side of [-1,1]){
      const x=side<0?-.95:w+.95;
      for(let y=0,i=0;y<h+1;y+=2,i++){
        place(["rock_largeA","machine_barrel","rock_largeB","barrels"][i%4],x,y,i%4===1?.6:.85,i);
        if(i%3===0)place("satelliteDish",side<0?-1.9:w+1.9,y+1,.8,i);
      }
      for(let y=-.5,i=0;y<h+2;y+=1.4,i++){
        place(["craterLarge","crater","rocks_smallA","meteor"][i%4],side<0?-2.6-(i%3)*.7:w+2.6+(i%3)*.7,y,i%4===3?.7:1.1,i);
        if(i%3===1)place("hangar_smallA",side<0?-4.4:w+4.4,y,1.6,0);
      }
    }
  },
  wall({place},x,y){
    const k=(x*3+y*7)%4;
    place(k%2?"rock_largeB":"rock_largeA",x+.5,y+.5,1.0,(x+y)*.9);
    if(k===1)place("rock_crystals",x+.5,y+.5,.55,x,.3);
    if(k===3)place("machine_barrel",x+.5,y+.5,.4,0,.32);
  },
  station({place},id,x,y){ if(id==="B") place("machine_barrel",x+1.0,y+.8,.38); if(id==="E") place("barrels",x+.05,y+1.0,.45); },
};

export const THEMES = {city, harbor, winter, haunted, castle, space};
let current = city;
export const stationTitle = id => current.landmarks[id][0];
export const themeName = () => current.name;

const cache = new Map();
const loader = new T.GLTFLoader();
async function load(path) {
  if (!cache.has(path)) cache.set(path, loader.loadAsync("assets/"+path+".glb").then(gltf => {
    const box = new T.Box3().setFromObject(gltf.scene,true);
    return {...gltf, size:box.getSize(new T.Vector3()), center:box.getCenter(new T.Vector3())};
  }));
  return cache.get(path);
}
let lastRenderer = null;

export async function createPlaza(geo, cell, themeId="city") {
  const theme = THEMES[themeId] || city;
  const models = {};
  await Promise.all([...theme.models, ...shared].map(async p => { models[p.split("/")[1]] = await load(p); }));
  current = theme;
  if (lastRenderer) { lastRenderer.dispose(); lastRenderer.forceContextLoss(); }
  const {width:w,height:h} = geo;
  const padX = w > 15 ? 5 : 5.5, padY = 3;
  const width = w+2*padX, height = h+2*padY;
  const renderer = lastRenderer = new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:"low-power"});
  renderer.setSize(width*cell,height*cell,false);
  const scene = new T.Scene();
  // The orthographic projection keeps one simulation cell aligned with one overlay cell.
  const pitch = Math.PI/4.25, depth = 1/Math.sin(pitch);
  const camera = new T.OrthographicCamera(-width/2,width/2,height/2,-height/2,.1,120);
  camera.position.set(w/2,40*Math.sin(pitch),h*depth/2+40*Math.cos(pitch));
  camera.lookAt(w/2,0,h*depth/2);
  const L = theme.light || {sky:[0xfffaff,0xffd5ba,1.65], sun:[0xfff0dc,2.15]};
  const N = theme.night || {sky:[0x809add,.86], sun:[0x7399ef,.85]};
  const sky = new T.HemisphereLight(L.sky[0],L.sky[1],L.sky[2]);
  const sun = new T.DirectionalLight(L.sun[0],L.sun[1]);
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
    if(!models[name]) throw new Error("model not loaded: "+name);
    const {scene:source,center,size} = models[name];
    const obj = source.clone();
    const scale = span/Math.max(size.x,size.z);
    obj.scale.set(scale,scale,scale);
    if(stretch) obj.scale.set(span/size.x,stretch[0]/size.y,stretch[1]*depth/size.z);
    obj.rotation.y=angle;
    const offset=center.clone();
    offset.y-=size.y/2;
    obj.position.set(x,base,z*depth).sub(offset.multiply(obj.scale).applyQuaternion(obj.quaternion));
    obj.traverse(m=>{if(m.isMesh){m.castShadow=true;m.receiveShadow=!/^(tree|plant|palm|pine)/.test(name);}});
    scene.add(obj);
    return obj;
  }
  // ground: one flat tile per cell (decorative ring: edge colour, plaza rim: inset colour)
  const paving = theme.paving.map(color => new T.MeshStandardMaterial({color,roughness:1}));
  const recolor=(obj,mat)=>{obj.traverse(m=>{if(m.isMesh){m.material=mat;m.castShadow=false;m.receiveShadow=true;}});return obj;};
  for(let y=-3;y<h+3;y++) for(let x=-6;x<w+6;x++){
    const edge = x<0||x>=w||y<0||y>=h;
    const inset = x===0||x===w-1||y===0||y===h-1;
    recolor(place("tile-high",x+.5,y+.5,.991,0,-.12,[.12,.991]),paving[edge?5:inset?4:(x*7+y*13+x*y)%4]);
  }
  function strip(y0,y1,color){  // flat water / grass band across the whole width
    return recolor(place("tile-high",w/2,(y0+y1)/2,w+14,0,0,[.025,y1-y0]),new T.MeshStandardMaterial({color,roughness:.35,metalness:.05}));
  }
  const vehicles=[];
  const vehicle=(obj,off=vehicles.length*7)=>{vehicles.push({obj,off});return obj;};
  const kit={place,w,h,geo,depth,vehicle,strip};
  theme.build(kit);
  for(const [x,y] of geo.walls) theme.wall(kit,x,y);
  for(const [id,[x,y]] of Object.entries(geo.stations)){
    const [,model,span,angle] = theme.landmarks[id];
    place(model,x+.5,y+.5,span,angle);
    if(theme.station) theme.station(kit,id,x,y);
  }
  // Cache the lit scene. Draw pedestrians separately so no landmark can hide a player.
  vehicles.forEach(v=>v.obj.visible=false);
  renderer.render(scene,camera);
  const background=document.createElement("canvas");
  background.width=width*cell; background.height=height*cell;
  background.getContext("2d").drawImage(renderer.domElement,0,0);
  const night=background.cloneNode();
  const dark=night.getContext("2d");
  sky.color.set(N.sky[0]);sky.groundColor.set(0x3a3030);sky.intensity=N.sky[1];
  sun.color.set(N.sun[0]);sun.intensity=N.sun[1];
  renderer.render(scene,camera);
  dark.drawImage(renderer.domElement,0,0);
  // Bake subtle surface detail into both caches, leaving the animated layer untouched.
  const texture={city:"rectangular_paving",castle:"cobblestone_02"}[themeId];
  if(texture){
    const image=new Image();
    image.src="assets/polyhaven/"+texture+".jpg";
    try {
      await image.decode();
      for(const surface of [background,night]){
        const ctx=surface.getContext("2d");
        ctx.save();
        ctx.globalCompositeOperation="soft-light";
        ctx.globalAlpha=.42;
        for(let y=0;y<h;y+=6)for(let x=0;x<w;x+=5)
          ctx.drawImage(image,(padX+x)*cell,(padY+y)*cell,5*cell,6*cell);
        ctx.restore();
      }
    } catch(error){ console.warn("Paving detail unavailable",error); }
  }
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
  sky.color.set(L.sky[0]);sky.groundColor.set(L.sky[1]);sky.intensity=L.sky[2];
  sun.color.set(L.sun[0]);sun.intensity=L.sun[1];
  scene.clear();
  for(const v of vehicles){v.obj.visible=true;scene.add(v.obj);}
  renderer.shadowMap.enabled=false;
  sun.castShadow=false;
  sun.shadow.dispose();
  scene.add(sky,sun,sun.target);
  const actors=characters.map(p=>{
    const {scene:body,animations,size}=models[p.split("/")[1]];
    body.scale.setScalar(1.42/size.y);
    const mixer=new T.AnimationMixer(body);
    const clip=n=>mixer.clipAction(animations.find(a=>a.name===n)).play();
    const walk=clip("walk");
    scene.add(body);
    const idle=clip("idle");
    // social gestures (visual only): wave on meeting, nod / shake while chatting
    const acts={};
    for(const n of ["interact-right","interact-left","emote-yes","emote-no"])
      if(animations.some(a=>a.name===n))acts[n]=clip(n);
    return {body,mixer,walk,idle,acts};
  });
  const reduced=matchMedia("(prefers-reduced-motion: reduce)");
  const lane=theme.lane||{speed:1.28,len:vehicles.length*7};
  function ambient(ctx,now,isNight){
    const time=reduced.matches?0:now/1000;
    ctx.save();
    ctx.lineWidth=2;
    if(theme.ripple){
      const [x,y]=geo.stations[theme.ripple];
      for(let i=0;i<3;i++){
        const t=(time*.63+i/3)%1;
        ctx.strokeStyle="rgba(163,248,255,"+(1-t)+")";
        ctx.beginPath();ctx.ellipse((x+.5)*cell,(y+.47)*cell,cell*(.1+t*.62),cell*(.08+t*.4),0,0,Math.PI*2);ctx.stroke();
      }
    }
    if(theme.glow){  // flickering lantern light around the bonfire and crypt
      for(const id of ["F","A"]){
        const [x,y]=geo.stations[id], f=.75+.25*Math.sin(time*9+x)*Math.sin(time*5.3+y);
        const g=ctx.createRadialGradient((x+.5)*cell,(y+.5)*cell,0,(x+.5)*cell,(y+.5)*cell,cell*1.6);
        g.addColorStop(0,`rgba(255,170,70,${.32*f})`);g.addColorStop(1,"rgba(255,140,40,0)");
        ctx.fillStyle=g;ctx.fillRect((x-1.1)*cell,(y-1.1)*cell,3.2*cell,3.2*cell);
      }
    }
    vehicles.forEach(({obj,off})=>{
      const x=((time*lane.speed+off)%lane.len)-4;
      obj.position.x=x;
      if(isNight && theme.headlights){
        const y=(h+1.58)*cell;
        const beam=ctx.createLinearGradient(x*cell,y,(x+3)*cell,y);
        beam.addColorStop(0,"#fff6aeb0");beam.addColorStop(1,"#ffd68900");
        ctx.fillStyle=beam;
        ctx.beginPath();ctx.moveTo(x*cell,y);ctx.lineTo((x+3)*cell,y-cell*.65);ctx.lineTo((x+3)*cell,y+cell*.65);ctx.fill();
      }
    });
    ctx.restore();
  }
  /* Pose every runner. walkW: walk/idle blend 0..1, odo: distance walked in cells (drives the walk cycle so the feet
     match the speed), gest[i]: {clip, at} gesture started at time `at` (ms) or null. */
  function crowd(ctx,count,at,dir,walkW,odo,now,gest){
    actors.forEach(({body,mixer,walk,idle,acts},i)=>{
      body.visible=i<count;
      if(!body.visible)return;
      const [x,y]=at(i);
      body.position.set(x+.5,0,(y+.89)*depth);
      body.rotation.y=dir[i];
      const g=gest&&gest[i], ga=g&&acts[g.clip];
      let gw=0;
      for(const a of Object.values(acts))a.setEffectiveWeight(0);
      if(ga && !reduced.matches){
        const d=ga.getClip().duration, t=(now-g.at)/1000;
        if(t>=0 && t<d){gw=Math.max(0,Math.min(1,t/.18,(d-t)/.25));ga.time=t;ga.setEffectiveWeight(gw);}
      }
      const w=Math.max(0,Math.min(1,walkW[i]))*(1-gw);
      walk.setEffectiveWeight(w);
      walk.time=((odo[i]%1)+1)%1*walk.getClip().duration;
      idle.setEffectiveWeight(Math.max(0,1-gw-w));
      idle.time=reduced.matches?0:(now*.001+i)%idle.getClip().duration;
      mixer.update(0);
      ctx.fillStyle="rgba(62,39,24,.23)";
      ctx.beginPath();ctx.ellipse((x+.55)*cell,(y+.87)*cell,.32*cell,.13*cell,0,0,Math.PI*2);ctx.fill();
    });
    renderer.render(scene,camera);
    ctx.drawImage(renderer.domElement,-padX*cell,-padY*cell);
  }
  return {background,night,ambient,crowd,padX,padY,fullPad:padX,name:theme.name};
}
