import {measurementTool} from './measurement.js'
// Uses Studio's existing authenticated transport, shell, view controls and WebGL renderer.
export async function generalStudio({$,api,modal,draw,esc,error,row,n,mm,active}){
 let input,tab=0,key,request=0,busy=false,working=false,task,loading=false
 const measure=measurementTool({$,row,esc},()=>render())
 const hint=document.createElement('span')
 hint.id='measureHint'
 $('measure').after(hint)
 measure.bind(null,'完成重建后可用')
 const names={T7:'最终人体',initial_pose:'根方向初始化',T4:'原始分支',C2:'CP2 可靠度',C3:'CP2 保护三角化',C4:'CP2 髋部重权',T5:'纯三图选优',fitted_pose:'纠偏前',split:'初始化 / 拟合 / 最终',multi:'原始 / CP2',overlay:'半透明对照'}
 const stages=['检测与定位','三维三角化','CP2 校准','整身拟合','候选仲裁','几何检查']
 const options=(id,o)=>$(id).replaceChildren(...Object.entries(o).map(([k,v])=>new Option(v,k)))
 for(const id of ['history','settings','example','custom','compare','html','alg','format'])$(id).hidden=true
 $('alg').style.display='none'
 $('observed').hidden=$('frusta').hidden=false
 $('cpu').textContent='CPU  /  General'
 $('go').textContent='▶　从三图重建'
 $('models').innerHTML='<h3>通用人体动作重建</h3>'+row('视觉检测','YOLOX · DWPose')+row('三维骨架','Body12 · 左右一致性')+row('自训练校准','CP2 · 963 参数')+row('人体拟合','SMPL-X · L-BFGS')+row('几何纠偏','有限候选 · 自动')
 $('help').onclick=()=>modal('通用模式','用 gui.py --general-cases 指定包含 job.json 的自定义案例或多案例目录。橙色为三角化，红色为低可信观测，蓝色为拟合骨架，绿色为最终人体。没有参考答案时不评价绝对误差。')
 options('stage',names)
 const policy=document.createElement('select')
 policy.setAttribute('aria-label','三图选支策略')
 policy.add(new Option('旧版共同代价','legacy'))
 policy.add(new Option('CP2 优先 · 几何保护','cp2_guarded_v1'))
 policy.add(new Option('CP2 空间纠偏 · 实验','cp2_recovery_v2'))
 $('case').after(policy)
 policy.add(new Option('CP2 多视角证据选择 · 实验','cp2_evidence_v3'))
 const spatial=c=>['cp2_recovery_v2','cp2_evidence_v3'].includes(c.actual_policy)
 const cpStage=x=>spatial(x.choice)?(x.choice.selected_stage==='C3'?'C3':'C2'):x.choice.actual_policy==='cp2_guarded_v1'?'C3':'C4'
 options('photoMode',{rgb:'原始标定 RGB',kp:'DWPose 关键点 · 绿左蓝右'})
 $('layers').style.flexWrap='wrap'
 function showPhotos(){
   if(!input)return
   $('photos').replaceChildren()
   input.cameras.forEach((c,i)=>{
     const img=new Image(),b=document.createElement('button')
     img.src=$('photoMode').value==='kp'&&input.photos[i]||c.rgb
     b.append(img,c.width+'×'+c.height)
     b.onclick=()=>{$('camera').selectedIndex=i+5;render(true);modal('标定视角 '+(i+1),'<img src="'+img.src+'">')}
     $('photos').append(b)
   })
 }
 function render(reset=false){
   if(!input)return
   const stage=$('stage').value
   const item=(k,ghost=false)=>({stage:input.stages[k],faces:input.bodyFaces,first:k!=='T7',ghost,hits:[],title:names[k]})
   const tiles=!input.run?[[]]:stage==='split'?['initial_pose','fitted_pose','T7'].map(k=>[item(k)]):
       stage==='overlay'?[[item('T7'),item('initial_pose',true)]]:stage==='multi'?[[item('T4')],[item(cpStage(input))]]:[[item(stage)]]
   $('tags').innerHTML=tiles.map(t=>'<div><b>'+t.map(x=>x.title).join(' + ')+'</b></div>').join('')
   $('hud').textContent=input.run?'橙 最终选支观测　红 低可信　蓝 拟合　·　55 关节 / 10,475 顶点':'输入预览　·　人体尚未求解'
   $('space').classList.toggle('multi',tiles.length>1)
   measure.bind(stage==='T7'&&input.run?input:null,input.run?'请返回最终人体测量':'完成重建后可用')
   draw(input,tiles,$('camera').selectedIndex,reset,measure.layer())
 }
 function inspect(){
   const s=input?.run
   if(!s){$('analysis').innerHTML='<h3>等待重建</h3>请选择标定三图案例，点击左侧按钮执行检测、校准和求解。';return}
   const a=input.after,b=input.before,o=input.observations.selected||{},c=input.choice
   const pair=k=>b[k]+' → '+a[k]
   $('analysis').innerHTML=[
     '<h3>三图重建完成</h3>'+row('检出人体',s.detected+' / 3')+row('有效二维点',s.n2+' / 36')+row('恢复关节',s.n3+' / 12')+row('CP2 前向',c.model_forward_count+' 次')+row('三图选择',c.scores_plain==='cp2'?'CP2':'原始')+row('最终选择',s.branch==='cp2'?'CP2 校准':'保留原始')+row('轮廓增强',s.contour?'已使用':'关闭或不足')+row('平均回投',n(s.pixel,' 工作 px'))+row('三维拟合残差',mm(s.residual_mm))+row(spatial(c)?'整体纠偏':'局部纠偏',s.changed?'已接受':'保留原姿')+row('家具相交对',pair('pairs'))+row('实际采用',c.selected_stage+' · '+(s.branch==='cp2'?'CP2':'原始'))+row('物理认证','未认证','warn')+row('总用时',n(s.elapsed,' s')),
     '<h3>原始 / 校准</h3>'+(c.decision?.common?row('原始 / 校准 / 最终','T4 / '+Object.keys(c.decision.common).filter(k=>k!=='T4').join('、')+' / '+c.selected_stage)+row('相对同纠偏原始',c.changed_from_corrected_raw==null?'原始不可用':c.changed_from_corrected_raw?'有变化':'相同')+row('选择原因',esc(c.decision.reason))+row('骨架可靠性',esc(c.skeleton_reliability))+row('几何状态',esc(c.geometry_status)):'')+row('实际来源',c.selected_stage||'旧版')+row('空间修正',c.spatial_applied===undefined?'未启用':c.spatial_applied?'已上移':'未上移')+row('实际上移',c.spatial_shift_mm?mm(c.spatial_shift_mm[2]):'—')+row('位移依据',esc(c.recovery?.[c.selected_stage]?.reason||'—'))+row('自交判定',esc(a.self_assessment||'未分类'))+row('远端阻断',a.blocking??'—')+row('原始代价',c.raw_score==null?'—':n(c.raw_score))+row('校准代价',c.calibrated_score==null?'—':n(c.calibrated_score))+row('CP2 改点',c.calibrated_joint_count)+row('确认采用',c.accepted_corrections)+row('身份交换',o.swaps)+row('异常骨段',o.anomalies)+row('原始 IoU',n(c.iou.raw))+row('校准 IoU',n(c.iou.cp2))+row('选支依据',s.contour?'可见轮廓':c.actual_policy||'共同观测')+row('拟合来源',c.selected_stage||(s.branch==='raw'?'T4':'C4'))+row('回退原因',esc(c.fallback_reason||'无')),
     '<h3>纠偏前 → 纠偏后</h3>'+row('地面穿入',n(b.ground_mm)+' → '+mm(a.ground_mm))+row('CAD 深度',n(b.depth_mm)+' → '+mm(a.depth_mm))+row('相交对数',pair('pairs'))+row('内部顶点',pair('inside'))+row('自交横穿对',a.strict_self.length)+row('关节先验',a.limits.status)+row('承重及静力','未检查','warn')+'不含真值，图像残差不等同于绝对关节误差。',
     '<h3>运行记录</h3>'+row('视觉及准备',n(s.detect_s,' s'))+row(spatial(c)?'选后复核':'几何',n(s.geometry_s,' s'))+row('拟合迭代',s.iterations)+row('模型更新',0)+row('总耗时',n(s.elapsed,' s'))+Object.entries(s.asset_hash).map(([k,v])=>row(k,v.slice(0,9))).join('')
   ][tab]
   $('problem').hidden=true
   $('alarm').hidden=!(s.n3<12||a.pairs||a.strict_self.length||a.ground_mm>.0001)
   $('alarm').textContent=(s.n3<12?'存在缺测 · ':'')+'几何需复核　/　未认证'
 }
 function invalidate(reason){
   request++
   measure.bind(null,reason)
   $('alarm').hidden=true
   $('export').disabled=$('folder').disabled=$('blend').disabled=true
   $('stage').value='T7'
   $('stage').disabled=$('photoMode').disabled=true
   if(input){
     // Keep only a matching photo + furniture preview during a new job.
     const {cameras,verts,faces,floor,frusta}=input
     input={cameras,verts,faces,floor,frusta,general:true,photos:[]}
     showPhotos();inspect();render(true)
     measure.bind(null,reason)
   }
 }
 async function load(expected){
   invalidate('正在核对结果')
   input=null
   $('space').style.visibility='hidden'
   $('photos').replaceChildren()
   $('name').textContent=$('cad').textContent=''
   inspect()
   const id=request
   key=$('case').value
   if(!key)return
   $('go').disabled=true
   loading=true
   let x
   try{x=await api('general-scene',{key,expected})}
   catch(e){
     if(id!==request)return
     measure.bind(null,'结果不可用')
     $('note').textContent='加载失败，请检查当前任务'
     error(e);return
   }finally{if(id===request)loading=false}
   if(id!==request)return
   input=x;input.general=true
   $('space').style.visibility=''
   $('name').textContent=key
   $('cad').textContent='家具 '+x.faces.length+' 面　·　地面 '+n(x.floor,' m')
   $('note').textContent='已登记案例 · 三视角同步标定'
   const fr=[]
   for(const c of x.cameras){
      const o=[0,1,2].map(j=>-c.R.reduce((s,r,i)=>s+r[j]*c.t[i],0))
      const points=[[1,1],[-1,1],[-1,-1],[1,-1]].map(([a,b])=>o.map((v,j)=>v+.38*c.R[2][j]+.18*a*c.R[0][j]+.11*b*c.R[1][j]))
      points.forEach((p,i)=>fr.push(o,p,p,points[(i+1)%4]))
   }
   x.frusta={v:fr}
   if(x.run){
     const q=x.observations.selected
     if(q)x.evidence={lines:{v:x.edges.filter(([a,b])=>q.ok[a]&&q.ok[b]).flatMap(([a,b])=>[q.p[a],q.p[b]])},dots:{v:q.p.filter((p,j)=>q.ok[j])},low:{v:q.p.filter((p,j)=>q.ok[j]&&q.low[j])}}
     $('stage').querySelectorAll('option').forEach(opt=>opt.disabled=!(opt.value in x.stages)&&!['split','overlay'].includes(opt.value)&&!(opt.value==='multi'&&x.stages.T4&&x.stages[cpStage(x)]))
   }
   $('stage').value='T7'
   $('stage').disabled=$('photoMode').disabled=!x.run
   $('go').disabled=busy||working
   $('export').disabled=$('folder').disabled=!x.run
   $('blend').disabled=true
   $('alarm').hidden=true
   showPhotos();inspect();render(true)
 }
 const controls=()=>{
   const blocked=busy||working||!!task
   $('go').disabled=blocked||loading||!key
   $('case').disabled=blocked
   $('specialist').disabled=policy.disabled=blocked
   $('stop').disabled=!busy
   $('export').disabled=blocked||!input?.run
 }
 async function issue(op){
   if(busy||working||loading||task)return
   working=true;controls()
   if(op==='start')invalidate('重建中')
   try{
     const rid=await api('general-'+op,{key,selection_policy:policy.value})
     task={rid,op,key}
   }catch(e){
     invalidate('任务失败')
     error(e)
   }finally{working=false;controls()}
 }
 $('go').onclick=()=>issue('start');$('export').onclick=()=>issue('export')
 $('folder').onclick=()=>api('general-open',{key});$('blend').onclick=()=>api('general-open',{key,blend:true})
 $('stop').onclick=()=>api('cancel')
 $('case').onchange=()=>load()
 $('demo').onclick=()=>{
   $('demo').classList.toggle('on',document.body.classList.toggle('demo'))
   render(true)
 }
 $('photoMode').onchange=showPhotos
 for(const b of $('layers').children)b.onclick=()=>{b.classList.toggle('on');render()}
 for(const b of [$('camera'),$('focus'),$('stage')])b.onchange=()=>render(true)
 $('reset').onclick=()=>{$('camera').selectedIndex=$('focus').selectedIndex=0;render(true)}
 $('exit').onclick=async()=>{if(!busy||confirm('结束当前任务并关闭？')){await api('exit');location.replace('about:blank')}}
 for(const [i,b] of [...$('tabs').children].entries())b.onclick=()=>{tab=i;for(const t of $('tabs').children)t.classList.toggle('on',t===b);inspect()}
 $('tabs').children[1].textContent='选支'
 const keys=await api('general-list')
 $('case').replaceChildren(...keys.map(k=>new Option(k,k)))
 if(keys.length)await load()
 else {$('note').textContent='请配置 --general-cases 案例目录';$('help').click()}
 async function poll(){
  try{
    const status=await api('status'),j=status.job
    busy=active(j)
    controls()
    $('ready').textContent=busy?'计算中':'通用模式'
    const relevant=j.mode==='general'&&j.key===key&&!input?.run
    $('state').textContent=busy?'运行中':relevant&&j.state==='failed'?'失败':relevant&&j.state==='cancelled'?'已取消':input?.run?'完成':'就绪'
    $('stageText').textContent=j.mode==='general'&&j.key===key?j.lines.at(-1)||'准备输入':'本地 CPU'
    $('time').textContent=j.start&&j.key===key?n((j.end||Date.now()/1000)-j.start,' s'):''
    document.querySelector('pre').textContent=j.lines.join('\n')
    const step=j.lines.filter(x=>/^(YOLOX|Body12|CP2|SMPL|contour|geometry|complete)/.test(x)).length
    $('steps').innerHTML=stages.map((t,i)=>'<span class="'+(step>i+1?'good':step===i+1?'active':'')+'">0'+(i+1)+'　'+t+'</span>').join('')
    if(task?.rid===j.id&&task&&!busy){
      const finished=task
      task=null
      if(j.state!=='complete'||!j.done.includes(finished.rid)){
        invalidate(j.state==='cancelled'?'已取消':'任务失败')
        if(j.state!=='cancelled')error(Error(j.error||'任务未完成'))
      }else if(finished.key===key){
        if(finished.op==='start')await load(finished.rid)
        else $('blend').disabled=false
      }
      controls()
    }
  }catch(e){invalidate('连接异常');error(e);return}
  setTimeout(poll,550)
 }
 poll()
}
