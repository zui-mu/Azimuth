import {viewer} from './viewer.js'
const $=id=>document.getElementById(id),dialog=document.querySelector('dialog'),draw=viewer(document.querySelector('canvas'))
const esc=x=>String(x??'未评价').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const row=(a,b,c='')=>'<div class="row">'+esc(a)+'<b class="'+c+'">'+esc(b)+'</b></div>'
const n=(x,u='')=>Number.isFinite(x)?x.toFixed(2)+u:'未评价',mm=x=>n(x,' mm')
function modal(title,html){$('title').textContent=title;$('content').innerHTML=html;dialog.showModal()}
$('close').onclick=()=>dialog.close()
function error(e){modal('操作未完成',esc(e.message||e))}
window.onunhandledrejection=e=>error(e.reason)
async function api(op,a={}){
 const r=await fetch('/api',{method:'POST',headers:{'X-Session':document.querySelector('[name=session]').content,'Content-Type':'application/json'},body:JSON.stringify({op,...a})})
 const x=await r.json();if(!r.ok)throw Error(x.error);return x
}
let data,input,profile='P3',key,results=[],current,tab=0,pending,historyView=false,loading=false
const active=j=>['validating','running','cancelling'].includes(j.state)
const stateLabel=s=>({PASS:'通过',FAIL:'失败',NOT_EVALUATED:'未评价',INVALID:'记录无效'})[s]||'记录无效'
const decisionLabel=s=>({lower:'下肢精修',upper:'上肢精修','lower+upper':'上下肢联合精修',v1:'保留初始预测','lower+v1_arm_resolve+upper':'联合精修并重算手臂'})[s]||s
const component=k=>({seat:'座面',backrest:'靠背',armrest_left:'左扶手',armrest_right:'右扶手'})[k]||k
let exiting=false
const labels=['加载资源','视觉证据','模型预测','初始姿态','约束搜索 / IK','保存结果']
function setProfile(m){
 profile=m
 for(const b of $('alg').children)b.classList.toggle('on',b.textContent===m)
 $('models').innerHTML='<p>'+({P3:'推荐 · A + B 双候选',A:'原始四模型基线',D300:'独立单候选对照'})[m]+'</p>'+row('局部校准','Local 540')+row('姿态预测',m==='D300'?'D300 300':'Regression A 900')+(m==='P3'?row('增强姿态','Regression B 1200'):'')+row('接触意图','Gate 240')+row('腕部目标','Decoder 30')
 controls()
}
function controls(){
 const busy=active(data.job)||loading||!!pending
 for(const id of ['case','custom','history','compare','go','example'])$(id).disabled=busy
 for(const b of $('alg').children)b.disabled=busy
 $('stop').disabled=!['validating','running'].includes(data.job.state)
 const ok=data.profiles[profile]==='OK'&&!(data.job.mode==='check'&&active(data.job))
 $('ready').textContent=ok?'●　环境就绪':data.profiles[profile]?'●　资产异常':'检查环境'
 $('ready').className=ok?'good':'warn'
 $('cpu').textContent='CPU  /  '+profile
 $('go').disabled||=!ok||!input
 $('compare').disabled||=!input||['A','D300','P3'].some(m=>data.profiles[m]!=='OK')
 $('export').disabled=busy||!current?.owned||!data.blender
 $('export').textContent=!data.blender?'请配置 Blender':current?.exported?'再次导出':'导出 Blender'
 $('readback').innerHTML=current?.blender_status?row('Blender 回读',stateLabel(current.blender_status),current.blender_status==='PASS'?'good':'bad'):''
 $('focus').disabled=!input
 for(const option of $('focus').options)option.disabled=!current&&!['seat','scene'].includes(option.value)
 $('blend').disabled=!current?.exported
 $('folder').disabled=$('html').disabled=$('stage').disabled=!current
 $('html').disabled||=current?.evidence!=='sealed'
 $('stage').lastElementChild.disabled=results.length<2
 $('photoMode').disabled=!current
}
function photos(){
 const k=$('photoMode').value
 $('photos').replaceChildren()
 input.cameras.forEach((c,i)=>{
  const img=new Image(),b=document.createElement('button')
  img.src=k==='rgb'?c.rgb:current.pictures[i][k]
  b.append(img,c.width+'×'+c.height);b.title=c.id+' · 点击放大并同步视角'
  b.onclick=()=>{$('camera').selectedIndex=i+5;render(true);modal(c.id+'　'+$('photoMode').selectedOptions[0].text,'<img src="'+img.src+'">')}
  $('photos').append(b);$('camera').options[i+5].text=c.id
 })
}
function render(reset=false){
 if(!input)return
 const kind=$('stage').value, pre='pre_selected',post='post_selected'
 function item(r,s,ghost=false){
  const first=s!==post,c=r.candidate,branch=(s===pre?c.pre:c.post)?.[0]||r.profile
  const hits=first?[]:Object.keys(r.geometry.intersecting_triangles_by_component).filter(k=>r.geometry.intersecting_triangles_by_component[k]>0)
  return {stage:r.stages[s],faces:r.faces,first,ghost,hits,selected:r===current,seconds:r.seconds,title:r.profile+'　'+({pre_selected:'首摆',post_selected:'最终',post_selected_before:'精修前'})[s]+' · '+branch}
 }
 $('pair').hidden=kind!=='multi'
 const visible=results.filter(x=>$('pair').value==='all'||$('pair').value.split(',').includes(x.profile))
 const tiles=!current?[[]]:kind==='multi'?visible.map(r=>[item(r,post)]):kind==='split'?[[item(current,pre)],[item(current,post)]]:kind==='overlay'?[[item(current,post),item(current,pre,true)]]:[[item(current,kind)]]
 $('space').classList.toggle('multi',kind==='multi')
 const hits=[...new Set(tiles.flat().flatMap(t=>t.hits))]
 $('alarm').hidden=!hits.length
 $('alarm').textContent='组件级相交 · '+hits.map(component).join('、')
 $('tags').innerHTML=tiles.map(t=>'<div>'+(t.length?t.map(x=>'<b class="'+(x.first?'warn':kind==='multi'&&x.selected?'selected':'')+'">'+esc(x.title)+(kind==='multi'?'<small>'+n(x.seconds,' s')+'</small>':'')+'</b>').join(' '):'<b>家具预览</b>')+'</div>').join('')
 $('hud').textContent=current?'10,475 顶点   /   20,908 面   /   55 关节':'生成后显示真实人体'
 draw(input,tiles,$('camera').selectedIndex,reset)
}
async function choose(k){
 key=k;current=input=null;results=[];historyView=false
 const c=data.cases[k];$('name').textContent=c.title+'  ·  '+k;$('note').textContent=c.error||c.note
 $('case').replaceChildren(...Object.entries(data.cases).map(([id,x])=>new Option(x.title+' · '+id+(x.error?'（不可用）':''),id,false,k===id)))
 $('pair').value='all';$('focus').value='scene';$('alarm').hidden=$('pair').hidden=true;$('stage').value='post_selected';$('camera').selectedIndex=0;$('photoMode').value='rgb'
 $('photos').replaceChildren();$('cad').textContent='';$('space').querySelector('canvas').style.visibility='hidden';$('tags').innerHTML='';$('hud').textContent=''
 controls();analyse()
 if(c.error)return
 const x=await api('input',{key:k});if(key!==k)return
 input=x;$('space').querySelector('canvas').style.visibility='visible'
 $('cad').innerHTML=row('家具',x.furniture)+row('人体','SMPL-X · 中性')+row('标定与配准','已校验','good')
 photos();render(true);controls()
}
const hands={rail:'扶手',thigh:'大腿',free:'悬空'}
const route=['扶手','大腿','悬空']
const titles={body:'身体相交风险',environment:'环境与下肢异常',missing:'未满足手部接触',px:'投影残差'}
const guards={no_triangle_intersections:'家具无三角面相交',no_enclosed_components:'无包裹',sampled_penetration_within_tol:'采样穿入合规',seat_gap_in_window:'座面间隙合规',ground_penetration_within_tol:'地面合规'}
const issues=r=>Object.keys(guards).filter(k=>r.checks?.[k]===false)
function analyse(){
 for(const [i,b] of [...$('tabs').children].entries())b.classList.toggle('on',i===tab)
 const r=current
 if(!r){$('analysis').innerHTML='<h3>等待生成</h3><p>选择标定三图和模型方案，生成后查看候选、接触与几何检查。</p>'+row('01','视觉检测与多视角融合')+row('02','四模型预测与逆运动学')+row('03','约束搜索与几何精修')+'<h3>评价边界</h3><p>工作台不读取参考答案。运行完成不代表通过独立评分或完整物理认证。</p>';return}
 const c=r.candidate,g=r.geometry,f=issues(r),a=c.pre?.[0]||r.profile,b=c.post?.[0]||r.profile
 let html='<div class="summary '+(r.geometry_status==='PASS'?'':r.geometry_status==='NOT_EVALUATED'?'warn':'bad')+'">'+(historyView?'历史记录':'实时结果')+'　'+r.profile+'　'+n(r.seconds,' s')+'<br>运行完成 · '+'当前几何检查'+stateLabel(r.geometry_status)+'</div>'
 if(f.length)html+='<p class="bad">未通过项　'+f.map(k=>guards[k]).join('、')+'</p>'
 if(!tab){
  html+=row('独立首摆 → 最终',a+' → '+b,c.branch_changed?'warn':'')+row('几何精修',r.refined?'已采用':'未采用')+row('搜索结果',decisionLabel(r.chosen))+row('回退原因',r.fallback==='no_candidate_accepted_better_than_baseline'?'无候选优于初始预测':r.fallback||'未记录')+row('投影残差',n(r.px,' px'))+'<h3>手部意图　/　执行路线</h3>'
  ;['left','right'].forEach((k,i)=>html+=row(i?'右手':'左手',(hands[r.hands[k]]||r.hands[k]||'未评价')+' → '+(route[r.applied[i]]||'未评价')))
  for(const k of ['left','right'])html+=row((k==='left'?'左':'右')+'手语义条件',r.semantic?.[k]==null?'未单列':r.semantic[k]?'满足':'未满足')
  html+=row('未满足语义接触',c.post_scores?.[b==='A'?0:1]?.missing??'未评价')+row('最大采样穿入',mm(g.maximum_sampled_penetration_mm))+row('独立参考评分','未评价')+row('完整物理认证','未认证')
 }else if(tab===1){
  if(!c.post_scores)html+=row('单候选',r.profile)
  else for(const k of ['pre','post']){
   const [win,reason]=c[k],scores=c[k+'_scores'],x=win==='A'?0:1
   html+='<h3>'+(k==='pre'?'独立首摆':'最终选择')+'　→ '+win+'</h3><table><tr><th>优先级 ↓</th><th>A</th><th>B</th></tr>'+Object.entries(titles).map(([j,t])=>'<tr class="'+(j===reason?'warn':'')+'"><td>'+t+'</td>'+scores.map(s=>'<td>'+esc(j==='px'?n(s[j],' px'):typeof s[j]==='boolean'?(s[j]?'存在':'不存在'):s[j])+'</td>').join('')+'</tr>').join('')+'</table><p>'+(scores[x].px>scores[1-x].px?'虽然 '+(x?'A':'B')+' 的视觉残差更低，':'')+(reason==='missing'?win+' 满足了更多手部接触要求，按优先级胜出。':titles[reason]?win+' 的“'+titles[reason]+'”更低，优先胜出。':'同分优先 B。')+'</p>'
  }
  html+='<p>从上到下逐项比较，无异常优先，数值越小越好。仅检查当前覆盖的身体区域。</p>'
 }else if(tab===2){
  for(const [k,t] of Object.entries(guards)){
   const v=r.checks?.[k]
   html+=row(t,['PASS','FAIL'].includes(r.geometry_status)&&typeof v==='boolean'?(v?'通过':'失败'):stateLabel(r.geometry_status),v===false?'bad':v===true&&r.geometry_status!=='INVALID'?'good':'')
  }
  for(const k of ['left','right']){
   const side=k==='left'?'左':'右'
   html+=row(side+'座面间隙',mm(g.seat_gap_mm[k]))+row(side+'跟 / 前掌 mm',n(g.feet_gap_mm[k].heel)+' / '+n(g.feet_gap_mm[k].forefoot))
  }
  html+=row('最大采样穿入',mm(g.maximum_sampled_penetration_mm))+row('穿地',mm(g.ground_penetration_mm))+row('最大关节变化',n(r.motion.joint_max_deg,' deg'))
  for(const [k,v] of Object.entries(g.intersecting_triangles_by_component))if(v)html+=row(component(k)+' · 组件级相交',v+' 三角面','bad')
  html+='<p>仅精修器局部检查，未做完整全身自交和静力认证。</p>'
 }else{
  const t=c.cost?.total
  for(const [k,v] of Object.entries(t?{Local:c.cost.shared.local,Regression:t.regression,Gate:t.gate,Decoder:t.decoder,IK:t.ik,生成:t.generated,精查:t.exact}:{...r.calls,...r.search}))html+=row(k,v)
  for(const [k,v] of Object.entries(r.times))if(typeof v==='number')html+=row(k.replace('正在',''),n(v/1000,' s'))
 }
 if(results.length>1){
  html='<table><tr><th>方案</th><th>秒</th><th>路线</th><th>几何</th><th>分支</th><th>回归</th></tr>'+results.map((x,i)=>'<tr><td><button class="'+(x===current?'on':'')+'" data-i="'+i+'">'+esc(x.profile)+'</button></td><td>'+n(x.seconds)+'</td><td>'+x.applied.map(y=>route[y]).join('/')+'</td><td>'+stateLabel(x.geometry_status)+'</td><td>'+esc(x.candidate.post?.[0]||x.profile)+'</td><td>'+esc(x.candidate.cost?.total?.regression??x.calls['regress900.pt']??'—')+'</td></tr>').join('')+'</table>'+html
 }
 $('analysis').innerHTML=(r.evidence==='sealed'?'':'<p class="warn">旧记录 · 无独立完成凭据，仅供查看</p>')+html
 for(const b of $('analysis').querySelectorAll('button'))b.onclick=()=>{current=results[b.dataset.i];if(!$('pair').value.split(',').includes(current.profile))$('pair').value='all';analyse();photos();controls();render(true)}
}
async function show(ids,h=false){
 loading=true;controls()
 try{
  const arr=await Promise.all(ids.map(async rid=>({...await api('scene',{rid}),rid})))
  if(arr.length>1&&arr.some(x=>x.evidence!=='sealed'||!x.contract||JSON.stringify(x.contract)!==JSON.stringify(arr[0].contract)||x.identity!==arr[0].identity||x.candidate.registry!==arr[0].candidate.registry))throw Error('缺少完成凭据，或输入及运行契约不同')
  await choose(arr[0].key);if(input?.identity!==arr[0].identity)throw Error('输入已变化');results=arr;current=arr.at(-1);historyView=h;setProfile(current.profile)
  if(arr.length>1)$('stage').value='multi'
  tab=0;photos();analyse();render(true)
 }finally{loading=false;controls()}
}
async function start(mode){if(pending||loading||active(data.job))return;pending='starting';controls();try{pending=await api('start',{key,mode,rid:mode==='export'?current.rid:null})}catch(e){pending=null;error(e)}}
async function poll(){
 try{
  const first=!data;data=await api('status')
  if(first){const j=data.job;if(active(j))pending=j.id;setProfile(active(j)&&j.mode!=='check'&&['A','P3','D300'].includes(j.current)?j.current:profile);await choose(active(j)&&j.key||'fresh_rest')}
  const j=data.job
  $('state').textContent=({idle:'就绪',validating:'预检中',cancelling:'正在取消',running:'执行中',completed:'完成',failed:'失败',cancelled:'已取消',complete:'完成'})[j.state]
  const last=j.lines.filter(l=>/^\[[1-6]\/6\]/.test(l)).at(-1)||''
  $('stageText').textContent=(j.key?(data.cases[j.key]?.title||'')+'　':'')+(j.mode==='check'?'资产预检':j.mode==='export'?'Blender 导出':(j.current||'')+'　'+last).slice(0,64)
  $('time').textContent=j.start?n((j.end||Date.now()/1000)-j.start,' s'):''
  const step=Number(last.match(/([1-6])\/6/)?.[1])
  const costs=j.lines.filter(x=>/^\[[1-6]\/6\]/.test(x)&&x.includes(' ms)')).slice(-6)
  $('steps').innerHTML=labels.map((t,i)=>'<span class="'+(step>i+1||step&&j.state==='complete'?'good':step===i+1?'active':'')+'">0'+(i+1)+'　'+t+' '+esc(costs.findLast(x=>x.startsWith('['+(i+1)+'/'))?.match(/[\d.]+ ms/)?.[0]||'')+'</span>').join('')
  document.querySelector('pre').textContent=j.lines.join('\n')+(j.error||'')
  if(pending&&pending===j.id&&!active(j)){
   pending=null
   if(j.state==='failed')error(j.error)
   if(['complete','completed'].includes(j.state)&&j.done.length)await show(j.done,j.mode==='export'&&historyView)
  }
  controls()
 }catch(e){if(!exiting){$('state').textContent='连接或加载异常';error(e)}}
 if(!exiting)setTimeout(poll,600)
}
for(const b of $('alg').children)b.onclick=()=>setProfile(b.textContent)
for(const [i,b] of [...$('tabs').children].entries())b.onclick=()=>{tab=i;analyse()}
$('case').onchange=e=>choose(e.target.value)
$('example').onclick=()=>choose('fresh_rest')
$('photoMode').onchange=photos
$('go').onclick=()=>start(profile);$('compare').onclick=()=>start('all');$('stop').onclick=()=>api('cancel')
$('export').onclick=()=>start('export')
for(const what of ['folder','html','blend'])$(what).onclick=()=>api('open',{what,rid:current.rid})
$('format').onclick=()=>modal('姿态与网格','result.npz · 家具系米制顶点和关节，+X 乘坐者右，+Y 前，+Z 上。55 × 3 原生轴角 rad，平移沿原生轴。独立首摆切换分支时读取 pre_selected.npz。')
$('help').onclick=()=>modal('使用帮助','三张同姿态标定 PNG + 相机、配准和扶手椅。点击缩略图放大并切换相机。左键旋转，右键平移，滚轮缩放。<h3>历史实验 · 不计入实时结果</h3>按 A / D300 / P3 排列。公开开发严格通过 52 / 108、81 / 108、84 / 108。独立 V2 严格通过 26 / 72、44 / 72、49 / 72。对应 22 关节平均位置误差 28.85、19.38、21.86 mm。仅适用于原协议标定扶手椅案例，严格通过按该协议的动作与几何联合要求统计。')
$('settings').onclick=()=>{modal('本地环境',Object.entries(data.profiles).map(([k,v])=>row(k,v)).join('')+row('Blender',data.blender?'已配置':'未配置')+'<button id="pick">选择 Blender</button> <button id="verify">重新预检</button>');$('pick').onclick=async()=>{if(await api('blender')){dialog.close();data=await api('status');controls();$('settings').click()}};$('verify').onclick=()=>{dialog.close();start('check')}}
$('history').onclick=()=>{modal('历史结果 · 只读',Object.entries(data.history).sort((a,b)=>b[1].at-a[1].at).map(([id,x])=>'<button class="wide" data-id="'+esc(id)+'">'+esc(x.key)+'　'+esc(x.profile)+(x.evidence==='sealed'?'':'　旧记录 · 无独立完成凭据')+'　几何'+stateLabel(x.geometry_status)+'　'+new Date(x.at*1000).toLocaleString()+'</button>').join('')||'暂无结果');for(const b of $('content').children)b.onclick=()=>{dialog.close();show([b.dataset.id],true)}
 for(const [rid,reason] of Object.entries(data.invalid_history||{}))$('content').insertAdjacentHTML('beforeend',row('已隔离 · '+rid.slice(0,8),reason,'bad'))
 const grouped=Object.create(null)
 for(const [rid,x] of Object.entries(data.history)){
  if(x.evidence!=='sealed'||!x.contract)continue
  const group=grouped[JSON.stringify([x.identity,x.contract])]??={}
  if(!group[x.profile]||data.history[group[x.profile]].at<x.at)group[x.profile]=rid
 }
 for(const g of Object.values(grouped))if(g.A&&g.D300&&g.P3){
  const button=document.createElement('button')
  button.className='wide';button.textContent='同输入历史对照 · '+data.history[g.P3].key
  button.onclick=()=>{dialog.close();show([g.A,g.D300,g.P3],true)}
  $('content').prepend(button)
 }
}
$('custom').onclick=()=>{
 modal('导入标定三图','输入目录需含 cameras.json、registration.json 和 images 下三张 PNG。仅支持米制扶手椅。<p>视图目录</p><input id="views" type="file" webkitdirectory><p>家具描述 JSON</p><input id="desc" type="file" accept=".json"><p>对应网格 OBJ</p><input id="obj" type="file" accept=".obj"><button id="send">导入并校验</button>')
 $('send').onclick=async()=>{
  const files={}
  async function put(k,f){if(!f)throw Error('缺少 '+k);files[k]=await new Promise((resolve,reject)=>{let r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(f)})}
  for(const f of $('views').files)if(/^(cameras|registration)\.json$|\.png$/i.test(f.name)){
   if(files[f.name])throw Error('重复的输入文件名')
   await put(f.name,f)
  }
  for(const k of ['cameras.json','registration.json'])if(!files[k])throw Error('缺少 '+k)
  await put('furniture.json',$('desc').files[0]);await put('furniture.obj',$('obj').files[0])
  const k=await api('import',{files});data=await api('status');dialog.close();await choose(k)
 }
}
$('camera').onchange=()=>render(true);$('stage').onchange=()=>render(true)
$('pair').onchange=()=>{
 const pair=$('pair').value
 if(pair!=='all'&&!pair.split(',').includes(current.profile)){
  current=results.find(x=>x.profile===pair.split(',')[0]);analyse();photos();controls()
 }
 render(true)
}
$('focus').onchange=()=>{$('camera').selectedIndex=0;render(true)}
$('reset').onclick=()=>{$('focus').value='scene';$('camera').selectedIndex=0;render(true)}
$('demo').onclick=()=>{tab=0;analyse();$('demo').classList.toggle('on',document.body.classList.toggle('demo'));render(true)}
$('exit').onclick=async()=>{
 if(active(data.job)&&!confirm('退出将停止当前任务，确认继续？'))return
 exiting=true
 try{await api('exit');document.body.innerHTML='<div class="summary">工作台已退出，可以关闭此页。</div>'}
 catch(e){exiting=false;error(e);poll()}
}
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('scene').requestFullscreen()
for(const b of $('layers').children)b.onclick=()=>{b.classList.toggle('on');render()}
$('logs').onclick=()=>document.querySelector('pre').toggleAttribute('hidden')
for(const k of ['l','r']){
 const bar=$(k+'bar'),size=v=>document.documentElement.style.setProperty('--'+k,v+'px')
 $('fold'+k).onclick=()=>size($(k==='l'?'left':'right').offsetWidth?0:280)
 bar.onpointerdown=e=>bar.setPointerCapture(e.pointerId)
 bar.onpointermove=e=>{if(bar.hasPointerCapture(e.pointerId))size(Math.max(210,Math.min(innerWidth*.35,k==='l'?e.clientX:innerWidth-e.clientX)))}
}
import {generalStudio} from './general.js'
const isGeneral=location.hash!=='#chair'&&(location.hash==='#general'||(await api('general-list')).length>0)
for(const [id,hash] of [['general','#general'],['specialist','#chair']]){
 $(id).onclick=()=>{location.hash=hash;location.reload()}
 $(id).classList.toggle('on',isGeneral===(id==='general'))
}
if(isGeneral)generalStudio({$,api,modal,draw,esc,error,row,n,mm,active})
else poll()
