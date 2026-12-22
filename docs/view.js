export function createView(board, map, cell, render) {
  const ctx=map.getContext("2d");
  const pointers=new Map();
  let center, manual=false, view, gesture, suppress=false, magnification=1;
  function fit(geo){
    // Fit the full landscape grid with room for heads, station signs and the plaza rim.
    const wide=document.body.classList.contains("full") && innerWidth>innerHeight;
    board.width=cell*(geo.width+(wide?6:3));
    board.height=cell*(geo.height+4);
    pointers.clear();
  }
  function reset(geo){
    center=[geo.width/2,geo.height/2];
    manual=false;
    pointers.clear();
    magnification=1;
    map.width=geo.width*20;
    map.height=geo.height*20;
    map.hidden=false;
  }
  function point(e){
    const r=board.getBoundingClientRect();
    return [view.x+(e.clientX-r.left)*view.w/r.width,view.y+(e.clientY-r.top)*view.h/r.height];
  }
  function frame(geo,st,at,selected,zoom){
    const scale=magnification*(zoom?.scale??1);
    const w=board.width/cell/scale,h=board.height/cell/scale;
    const slot=st.me?.slot??selected;
    if(magnification>1 && !manual && st.positions[slot]) center=at(slot).map(v=>v+.5);
    const [cx,cy]=zoom?zoom.point.map(v=>v+.5):center;
    // Constrain each axis to the original frame, including during cinematic zoom.
    const limit=(size,span,full,focus)=>{
      const travel=Math.max(0,(Math.min(full/cell,size+4)-span)/2);
      return Math.max(-travel,Math.min(travel,focus-size/2))+(size-span)/2;
    };
    const x=limit(geo.width,w,board.width,cx);
    const y=limit(geo.height,h,board.height,cy);
    view={x,y,w,h,scale};
    if(!zoom)center=[x+w/2,y+h/2];

    ctx.setTransform(20,0,0,20,0,0);
    ctx.fillStyle="#102333";
    ctx.fillRect(0,0,geo.width,geo.height);
    ctx.fillStyle="#526574";
    for(const [a,b] of geo.walls)ctx.fillRect(a,b,1,1);
    ctx.fillStyle="#75f7ce30";
    ctx.fillRect(x,y,w,h);
    ctx.strokeStyle="#75f7ce";
    ctx.lineWidth=.18;
    const left=Math.max(.1,x), top=Math.max(.1,y);
    ctx.strokeRect(left,top,Math.min(geo.width-.1,x+w)-left,Math.min(geo.height-.1,y+h)-top);
    ctx.fillStyle="#ffb664";
    for(const [a,b] of Object.values(geo.stations))ctx.fillRect(a+.08,b+.08,.84,.84);
    // Fade the inset when a runner passes underneath it.
    const rect=board.getBoundingClientRect(), inset=map.getBoundingClientRect();
    let covered=false;
    st.positions.forEach((_,i)=>{
      const [a,b]=at(i);
      const px=rect.left+(a+.5-x)*rect.width/w, py=rect.top+(b+.5-y)*rect.height/h;
      if(px+rect.width/w*.6>inset.left && px-rect.width/w*.6<inset.right &&
         py-rect.height/h<inset.bottom && py+rect.height/h*.5>inset.top)covered=true;
      ctx.beginPath();
      ctx.arc(a+.5,b+.5,i===slot ? .52 : .37,0,Math.PI*2);
      ctx.strokeStyle="#102333";
      ctx.stroke();
      ctx.fillStyle=i===slot?"#ffdf52":"#fff";
      ctx.fill();
    });
    map.classList.toggle("occluded",covered);
    return view;
  }
  function pan(x,y){
    manual=true;
    center=[x,y];
    render();
  }
  function zoomAt(anchor,clientX,clientY,value){
    const r=board.getBoundingClientRect();
    magnification=Math.max(1,Math.min(4,value));
    // Keep the same world point under the cursor or moving pinch midpoint.
    pan(anchor[0]-( (clientX-r.left)/r.width-.5)*board.width/cell/magnification,
        anchor[1]-( (clientY-r.top)/r.height-.5)*board.height/cell/magnification);
  }
  board.addEventListener("wheel",e=>{
    if(!view || !e.deltaY)return;
    e.preventDefault();
    const pixels=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?board.clientHeight:1);
    zoomAt(point(e),e.clientX,e.clientY,magnification*Math.exp(-pixels*.002));
  },{passive:false});

  function contacts(){
    const [a,b]=pointers.values();
    if(!b)return {clientX:a.clientX,clientY:a.clientY,distance:1};
    return {clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2,
      distance:Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY))};
  }
  function rebase(){
    if(!pointers.size){gesture=null;return;}
    const mid=contacts();
    gesture={...mid,anchor:point(mid),start:magnification};
  }
  board.onpointerdown=e=>{
    if(!view || pointers.size>=2)return;
    suppress=pointers.size>0;
    if(e.button!==0)return;
    pointers.set(e.pointerId,e);
    board.setPointerCapture(e.pointerId);
    rebase();
  };
  board.onpointermove=e=>{
    if(!pointers.has(e.pointerId))return;
    pointers.set(e.pointerId,e);
    const mid=contacts();
    if(!suppress && Math.hypot(mid.clientX-gesture.clientX,mid.clientY-gesture.clientY)<6)return;
    suppress=true;
    zoomAt(gesture.anchor,mid.clientX,mid.clientY,gesture.start*mid.distance/gesture.distance);
  };
  board.onpointerup=board.onpointercancel=board.onlostpointercapture=e=>{
    if(pointers.delete(e.pointerId))rebase();
  };
  for(const type of ["click","contextmenu"]){
    board.addEventListener(type,e=>{
      if(suppress){e.preventDefault();e.stopImmediatePropagation();}
    },true);
  }
  function navigate(e){
    const r=map.getBoundingClientRect();
    if(magnification===1)magnification=2;
    pan((e.clientX-r.left)*map.width/20/r.width,(e.clientY-r.top)*map.height/20/r.height);
  }
  map.onpointerdown=e=>{
    if(!view || e.button!==0 || !e.isPrimary)return;
    e.preventDefault();
    map.blur();
    map.setPointerCapture(e.pointerId);
    navigate(e);
  };
  map.onpointermove=e=>{
    if(map.hasPointerCapture(e.pointerId))navigate(e);
  };
  map.onkeydown=e=>{
    const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
    if(!delta && e.key!=="Enter")return;
    e.stopPropagation();
    e.preventDefault();
    if(delta)pan(center[0]+delta[0],center[1]+delta[1]);
    else {manual=false;render();}
  };
  return {fit,reset,point,frame,follow(){manual=false;},last(){return view;}};
}
