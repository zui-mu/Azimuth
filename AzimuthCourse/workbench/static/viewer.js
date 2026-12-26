const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)
const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x]
const add=(a,b,k=1)=>a.map((x,i)=>x+k*b[i])
const mul=(a,k)=>a.map(x=>x*k)
const unit=a=>mul(a,1/(Math.hypot(...a)||1))
export function matrix({R,t,K,width:w,height:h}){
 const [x,y,z]=R.map((r,i)=>[...r,t[i]])
 const rows=[add(mul(x,2*K[0][0]/w),z,2*K[0][2]/w-1),
 add(mul(y,-2*K[1][1]/h),z,1-2*K[1][2]/h),
 add(mul(z,100.01/99.99),[0,0,0,-2/99.99]),z]
 return rows[0].flatMap((_,i)=>rows.map(r=>r[i]))
}
export function viewer(canvas){
 const gl=canvas.getContext('webgl',{antialias:true,alpha:false})
 if(!gl){document.querySelector('#problem').hidden=false;document.querySelector('#problem').textContent='WebGL 不可用，请查看左侧投影或离线报告';return ()=>{}}
 const program=gl.createProgram()
 function shader(type,source){
  const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s)
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s))
  gl.attachShader(program,s)
 }
 shader(gl.VERTEX_SHADER,`attribute vec3 p,n;uniform mat4 vp;varying vec3 N;void main(){N=n;gl_Position=vp*vec4(p,1.);gl_PointSize=5.;}`)
 shader(gl.FRAGMENT_SHADER,`precision mediump float;varying vec3 N;uniform vec4 tint;uniform bool lit;
 void main(){vec3 c=tint.rgb;if(lit){vec3 n=normalize(N);float light=.52+.52*max(dot(n,normalize(vec3(.4,.65,.9))),0.)+.24*max(dot(n,normalize(vec3(-1.,-.6,.7))),0.);
 c=c*light+vec3(.13)*pow(max(dot(n,normalize(vec3(.6,.2,1.))),0.),10.);} gl_FragColor=vec4(c,tint.a);}`)
 gl.linkProgram(program);gl.useProgram(program)
 const loc=k=>gl.getUniformLocation(program,k)
 const buffers=[],cache=new Map()
 function mesh(v,faces,flat=false){
  let a=[],lines=[],pts=[],norm=[]
  for(const f of faces)for(let k=2;k<f.length;k++){
   const tri=[f[0],f[k-1],f[k]], [x,y,z]=tri.map(i=>v[i])
   const n=cross(add(y,x,-1),add(z,x,-1))
   const ids=tri.map(i=>{
    let j=flat?pts.length:i;pts[j]=v[i];norm[j]=add(norm[j]||[0,0,0],n);return j
   })
   a.push(...ids);lines.push(ids[0],ids[1],ids[1],ids[2],ids[2],ids[0])
  }
  return {v:pts,n:norm.map(unit),a,lines}
 }
 function draw(m,c,mode=gl.TRIANGLES){
  if(!m.buf){
   const buffer=(arr,type=gl.ARRAY_BUFFER)=>{
    const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(type,b);gl.bufferData(type,arr,gl.STATIC_DRAW);return b
   }
   m.buf=[buffer(new Float32Array(m.v.flat())),buffer(new Float32Array((m.n||m.v).flat())),
    ...[m.a,m.lines].map(x=>x&&buffer(new Uint16Array(x),gl.ELEMENT_ARRAY_BUFFER))]
  }
  ;['p','n'].forEach((k,i)=>{const j=gl.getAttribLocation(program,k);gl.bindBuffer(gl.ARRAY_BUFFER,m.buf[i]);gl.enableVertexAttribArray(j);gl.vertexAttribPointer(j,3,gl.FLOAT,false,0,0)})
  gl.uniform4fv(loc('tint'),c);gl.uniform1i(loc('lit'),mode===gl.TRIANGLES)
  const arr=mode===gl.LINES?m.lines:m.a
  if(arr){gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,m.buf[mode===gl.LINES?3:2]);gl.drawElements(mode,arr.length,gl.UNSIGNED_SHORT,0)}
  else gl.drawArrays(mode,0,m.v.length)
 }
 let input,tiles,cam,focus,yaw,pitch,d,grid,cad,drag,right,down,base,overlay
 // Color only components whose registered box corners match the actual OBJ vertices.
 function components(data){
  const pieces=[]
  const remaining=new Set(data.faces)
  for(const [i,box] of (data.boxes||[]).entries()){
   const verts=data.verts.slice(i*8,i*8+8)
   const faces=data.faces.slice(i*6,i*6+6)
   const match=verts.length===8 && verts.every(v=>v.every((x,k)=>
    Math.min(Math.abs(x-box.min[k]),Math.abs(x-box.max[k]))<=1e-6))
   if(!match||faces.length!==6||faces.some(f=>f.some(j=>Math.floor(j/8)!==i)))continue
   pieces.push({name:box.name,mesh:mesh(data.verts,faces,true),verts})
   faces.forEach(f=>remaining.delete(f))
  }
  if(remaining.size)pieces.push({mesh:mesh(data.verts,remaining,true)})
  return pieces
 }
 function drawChair(list,glass){
  if(!on('chair'))return
  for(const piece of cad){
   const hit=piece.name && list.some(x=>x.hits.includes(piece.name))
   draw(piece.mesh,[...(hit?[1,.23,.15]:[.82,.74,.63]),glass?(hit?.48:.21):1])
  }
 }
 const on=id=>document.getElementById(id).classList.contains('on')
 function paint(){
  if(!input)return
  const w=canvas.width=Math.round(canvas.clientWidth*devicePixelRatio),h=canvas.height=Math.round(canvas.clientHeight*devicePixelRatio)
  if(!w||!h)return
  gl.clearColor(.129,.166,.207,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.enable(gl.DEPTH_TEST)
  const f=[-Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),-Math.sin(pitch)]
  right=unit(cross(f,[0,0,1]));down=cross(f,right)
  const R=[right,down,f],eye=add(focus,f,-d)
  tiles.forEach((list,i)=>{
   const tw=w/tiles.length, scale=h*1.05
   let camera=input.cameras[cam-5]||{R,t:R.map(r=>-dot(eye,r)),K:[[scale,0,tw/2],[0,scale,h/2]],width:tw,height:h}
   const axis=document.querySelector('#axis svg')
   for(let j=0;j<3;j++){
    const dx=camera.R[0][j],dy=camera.R[1][j]
    axis.querySelectorAll('path')[j].setAttribute('d','M39 38l'+(dx*25)+' '+(dy*25))
    const label=axis.querySelectorAll('text')[j]
    label.setAttribute('x',35+dx*32);label.setAttribute('y',42+dy*31)
   }
   const s=Math.min(tw/camera.width,h/camera.height),ww=s*camera.width,hh=s*camera.height
   gl.viewport(i*tw+(tw-ww)/2,(h-hh)/2,ww,hh)
   const vp=new Float32Array(matrix(camera))
   gl.uniformMatrix4fv(loc('vp'),false,vp)
   if(overlay && tiles.length===1)overlay.paint(vp,gl.getParameter(gl.VIEWPORT),w,h)
   if(on('grid'))draw(grid,[.34,.45,.55,.37],gl.LINES)
   if(!on('glass'))drawChair(list,false)
   if(input.frusta&&on('frusta'))draw(input.frusta,[.65,.78,.86,1],gl.LINES)
   for(const {stage,faces,first,ghost} of list){
    if(!cache.has(stage)){
     const parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,15,15,15]
     for(let j=25;j<55;j++)parents.push((j-25)%3?j-1:j<40?20:21)
     cache.set(stage,[mesh(stage.v,faces),{v:stage.j,lines:parents.flatMap((p,j)=>p<0?[]:[p,j])}])
    }
    const [body,bones]=cache.get(stage)
    if(ghost)gl.disable(gl.DEPTH_TEST)
    if(on('human'))draw(body,[...first?[1,.58,.26]:input.general?[.26,.79,.61]:[.35,.79,.95],ghost?.19:1])
    if(on('wire'))draw(body,[.03,.12,.16,.66],gl.LINES)
    if(on('bones')){gl.disable(gl.DEPTH_TEST);draw(bones,input.general?[.2,.58,1,1]:[1,.83,.32,1],gl.LINES);draw(bones,input.general?[.5,.79,1,1]:[1,.94,.55,1],gl.POINTS)}
    gl.enable(gl.DEPTH_TEST)
   }
   if(input.evidence&&on('observed')){
    gl.disable(gl.DEPTH_TEST)
    const obs=input.evidence
    draw(obs.lines,[1,.55,.08,1],gl.LINES)
    draw(obs.dots,[1,.69,.12,1],gl.POINTS)
    if(obs.low.v.length)draw(obs.low,[1,.19,.22,1],gl.POINTS)
    gl.enable(gl.DEPTH_TEST)
   }
   if(on('chair')&&on('glass')){gl.depthMask(false);drawChair(list,true);gl.depthMask(true)}
  })
 }
 canvas.oncontextmenu=e=>e.preventDefault()
 canvas.onpointerdown=e=>{
  if(drag||!e.isPrimary)return
  canvas.setPointerCapture(e.pointerId)
  drag={id:e.pointerId,button:e.button,x:e.clientX,y:e.clientY,moved:false}
 }
 canvas.onpointerup=e=>{
  if(drag?.id!==e.pointerId)return
  const a=drag
  drag=null
  if(a.button===0&&!a.moved&&Math.hypot(e.clientX-a.x,e.clientY-a.y)<=4){
   const r=canvas.getBoundingClientRect()
   overlay?.pick(e.clientX-r.left,e.clientY-r.top)
  }
 }
 canvas.onpointercancel=canvas.onlostpointercapture=e=>{if(drag?.id===e.pointerId)drag=null}
 function free(){cam=0;document.getElementById('camera').selectedIndex=0}
 canvas.onpointermove=e=>{
  if(!drag){overlay?.hover(e.offsetX,e.offsetY);return}
  if(drag.id!==e.pointerId)return
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y
  if(overlay&&!drag.moved&&Math.hypot(dx,dy)<=4)return
  drag.x=e.clientX;drag.y=e.clientY;drag.moved=true
  free()
  if(drag.button===0){yaw+=dx*.01;pitch=Math.max(-1.56,Math.min(1.56,pitch+dy*.01))}
  else focus=add(add(focus,right,-dx*d/canvas.clientHeight),down,-dy*d/canvas.clientHeight)
  paint()
 }
 canvas.onwheel=e=>{e.preventDefault();if(drag)drag.moved=true;free();d=Math.max(.18,Math.min(16,d*Math.exp(e.deltaY*.001)));paint()}
 new ResizeObserver(paint).observe(canvas)
 return (data,views,index,reset,tool=null)=>{
  if(tool!==overlay||data!==input)drag=null
  overlay=tool
  if(input!==data||base!==views[0][0]?.faces&&views.length===1){
   buffers.splice(0).forEach(b=>gl.deleteBuffer(b));cache.clear();input=data;base=views[0][0]?.faces
   cad=components(data)
   const z=data.floor;grid={v:[]}
   for(let i=-30;i<=30;i++)grid.v.push([i/10,-3,z],[i/10,3,z],[-3,i/10,z],[3,i/10,z])
  }
  tiles=views;cam=index
  if(reset||!focus){
   const mode=document.getElementById('focus').value
   const body=views.flat().flatMap(x=>x.stage.v)
   const limb={left:[20,...Array.from({length:15},(_,i)=>25+i)],right:[21,...Array.from({length:15},(_,i)=>40+i)],feet:[7,8,10,11]}[mode]
   let pts=data.verts.concat(body)
   if(mode==='body'&&body.length)pts=body
   if(mode==='seat')pts=cad.find(p=>p.name==='seat')?.verts||data.verts
   if(limb&&body.length)pts=views.flat().flatMap(x=>limb.map(j=>x.stage.j[j]))
   focus=[0,1,2].map(k=>{const vals=pts.map(p=>p[k]);return (Math.min(...vals)+Math.max(...vals))/2})
   yaw=[mode==='left'?-.9:mode==='right'?.9:-.63,0,1.57,Math.PI,0][cam]??-.63
   pitch=cam===4?Math.PI/2:cam?.04:limb?.46:.31
   // Fit both axes, including depth, across every synchronized viewport.
   const aspect=canvas.clientWidth/(Math.max(canvas.clientHeight,1)*tiles.length)
   const f=[-Math.sin(yaw)*Math.cos(pitch),-Math.cos(yaw)*Math.cos(pitch),-Math.sin(pitch)]
   const rx=unit(cross(f,[0,0,1])),ry=cross(f,rx)
   d=limb?.53:.3
   for(const p of pts){
    const delta=add(p,focus,-1)
    const size=Math.max(Math.abs(dot(delta,rx))/aspect,Math.abs(dot(delta,ry)))
    d=Math.max(d,2.65*size-dot(delta,f)+(limb?.18:.05))
   }
  }
  paint()
 }
}
