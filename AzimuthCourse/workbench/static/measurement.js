// One selection shared by the canvas and the accessible controls. The angle and
// arc come from the same 3D construction, never from two screen-space lines.
function projector(canvas, vp, [left, bottom, width, height], w, h) {
  const rect=canvas.getBoundingClientRect()
  const clip=([x,y,z])=>[0,1,2,3].map(i=>vp[i]*x+vp[4+i]*y+vp[8+i]*z+vp[12+i])
  const xy=([x,y,,t])=>[(left+(1+x/t)*width/2)*rect.width/w,
                        (h-bottom-(1+y/t)*height/2)*rect.height/h]
  function point(p) {
    const a=clip(p)
    if(a[3]>0 && a.slice(0,3).every(v=>Math.abs(v)<=a[3]))return xy(a)
    return null
  }
  // Homogeneous frustum clipping also covers bones with one end behind the camera.
  function segment(p,q) {
    const a=clip(p), b=clip(q)
    let lo=0,hi=1
    for(let i=0;i<3;i++)for(const s of [-1,1]){
      const f=a[3]+s*a[i],g=b[3]+s*b[i]
      if(f<0&&g<0)return ''
      if(f<0)lo=Math.max(lo,f/(f-g))
      if(g<0)hi=Math.min(hi,f/(f-g))
    }
    if(lo>hi)return ''
    const at=t=>xy(a.map((x,i)=>x+t*(b[i]-x)))
    return 'M'+at(lo)+'L'+at(hi)
  }
  return {point,segment,rect}
}

const label=m=>m.points[1].name
const value=m=>m.degrees===null?'无法计算':m.display?m.degrees.toFixed(1)+'°':'—'
const names={legacy:'旧版共同代价',legacy_contour:'可见轮廓',cp2_guarded_v1:'CP2 几何保护',
             cp2_recovery_v2:'CP2 空间纠偏 · 实验',cp2_evidence_v3:'CP2 证据选择 · 实验',raw_only:'原始观测'}
function details(m,x,row,esc){
  const good=m.status==='supported', tips=[]
  const swapped=m.points.filter(p=>p.remapped).map(p=>p.name)
  const blocked=m.points.filter(p=>p.occluded).map(p=>p.name)
  if(m.missing.length)tips.push('模型补全，缺少'+m.missing.join('、')+'观测')
  if(m.low.length)tips.push(m.low.join('、')+'观测可信度低')
  if(m.unknown)tips.push('本侧观测依据不全，可靠性未知')
  if(m.conflict)tips.push('左右身份冲突，暂停读数')
  if(swapped.length)tips.push(swapped.join('、')+'曾左右重分配，请核对')
  if(m.identity==='uncertain')tips.push('本侧肢体身份未确认')
  if(blocked.length)tips.push(blocked.join('、')+'部分支持射线受家具遮挡')
  const {choice:c,after:a}=x
  const risk=[]
  if(a.pairs||a.inside||a.wrapped)risk.push('家具相交')
  if(a.ground_mm>.0001)risk.push('穿地')
  if(a.blocking)risk.push('自交阻断')
  else if(a.self_assessment==='UNCERTAIN'||(!a.self_assessment&&a.strict_self.length))risk.push('自交待核')
  const extra=m.degrees===null||m.display?'':'<details><summary>查看拟合详情</summary>拟合几何角 '+m.degrees.toFixed(1)+'° · 观测不足，仅供排查</details>'
  return '<div class="angle-main"><div>'+label(m)+' · 屈曲角<p>伸直为 0°</p></div>'+
    '<strong class="'+(good?'':'warn')+'">'+value(m)+'</strong></div>'+
    '<div class="measure-support" aria-label="各关节支持视角数">支持视角 '+m.points.map(p=>'<span>'+p.name+' <b class="'+(!p.valid||p.low?'warn':'')+'">'+(p.views===null?'未知':p.views+'/3')+'</b></span>').join('')+'</div>'+
    '<div class="measure-risk '+(good&&!tips.length?'good':'warn')+'">'+
    (good?'多视角支持':'')+(good&&tips.length?' · ':'')+tips.join(' · ')+'</div>'+extra+
    row('采用分支',c.selected_stage+' · '+(x.run.branch==='cp2'?'CP2 校准':'原始观测'))+
    row('实际策略',names[c.actual_policy]||c.actual_policy)+
    row('几何检查',risk.join(' / ')||esc(c.geometry_status||'见几何页'),risk.length?'warn':'')+
    '<p>人体自身左右 · 静态估计，仅供教学</p>'
}

// Keep labels away from selected bones, joint markers and each other.
function badge(key,anchor,text,width,{width:w,height:h},occupied,samples,primary){
  const [x,y]=anchor
  for(const radius of [23,48,86,135,186]){
    for(const [dx,dy] of [[1,0],[-1,0],[0,-1],[0,1],[1,-1],[-1,1],[-1,-1],[1,1]]){
      const cx=x+dx*(radius+width/2),cy=y+dy*(radius+9)
      const l=cx-width/2,r=l+width,t=cy-13,b=cy+13
      if(l<4||r>w-4||t<8||b>h-48)continue
      if(occupied.some(o=>o.l<r&&o.r>l&&o.t<b&&o.b>t))continue
      if(samples.some(([a,b])=>Math.abs(cx-a)<width/2+10&&Math.abs(cy-b)<21))continue
      occupied.push({l,r,t,b,key})
      return '<g class="badge '+(primary?'chosen':'')+'"><path d="M'+x+','+y+'L'+cx+','+cy+'"/>'+
        '<rect x="'+l+'" y="'+t+'" width="'+width+'" height="26" rx="6"/>'+
        '<text x="'+cx+'" y="'+(cy+5)+'">'+text+'</text></g>'
    }
    if(!primary)break
  }
  return ''
}

export function measurementTool({$,row,esc},redraw){
  const canvas=document.querySelector('canvas'), svg=$('guides'), toggle=$('measure'), menu=$('pickList')
  let input, active=false, selected=null, hits=[], boxes=[]
  toggle.hidden=false
  function reset(){
    selected=null
    svg.replaceChildren()
    hits=[];boxes=[]
    menu.hidden=true
    menu.replaceChildren()
    canvas.style.cursor=''
  }
  function sync(){
    const visible=active&&!!input
    toggle.classList.toggle('on',visible)
    toggle.setAttribute('aria-pressed',String(visible))
    $('goniometer').hidden=!visible
    $('reading').innerHTML=selected?details(input.measurements[selected],input,row,esc):
      visible?'<p>点选人体上的标记或上方按钮。按人体自身区分左右，遮挡处也会显示标记。</p>':''
    $('unpick').disabled=!selected
    for(const b of $('joints').children){
      b.classList.toggle('on',b.value===selected)
      b.setAttribute('aria-pressed',String(b.value===selected))
    }
  }
  function choose(key){
    if(!active||!input)return
    reset()
    selected=key
    sync()
    redraw()
  }
  function button(key){
    const b=document.createElement('button')
    b.textContent=label(input.measurements[key]); b.value=key
    b.onclick=()=>choose(key)
    return b
  }
  function bind(data,reason){
    if(input!==data){
      reset()
      active=false
      input=data
      $('joints').replaceChildren(...Object.keys(data?.measurements||{}).map(button))
      sync()
    }
    toggle.disabled=!data
    toggle.title=reason||'在最终人体上点选膝或肘'
    if(!data&&reason) $('measureHint').textContent=reason
    else $('measureHint').textContent=''
  }
  toggle.onclick=()=>{reset();active=!active;sync();redraw()}
  $('unpick').onclick=()=>choose(null)
  window.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&active&&!document.querySelector('dialog[open]'))choose(null)
  })
  function near(x,y){
    const tag=boxes.find(b=>x>=b.l&&x<=b.r&&y>=b.t&&y<=b.b)
    return hits.filter(({key,p})=>tag?tag.key===key:Math.hypot(p[0]-x,p[1]-y)<=15)
  }
  const overlay={
    hover(x,y){canvas.style.cursor=near(x,y).length?'pointer':'grab'},
    pick(x,y){
      const group=near(x,y)
      if(group.length===1)return choose(group[0].key)
      menu.hidden=!group.length
      if(group.length){
        menu.replaceChildren('投影重叠，请选择',...group.map(o=>button(o.key)))
        menu.style.left=Math.max(0,Math.min(canvas.clientWidth-menu.offsetWidth,x+16))+'px'
        menu.style.top=Math.max(0,Math.min(canvas.clientHeight-menu.offsetHeight,y+16))+'px'
      }
    },
    paint(...args){
      if(!active||!input)return
      menu.hidden=true
      const {point,segment,rect}=projector(canvas,...args)
      const joints=input.stages.T7.j
      hits=[]
      for(const [key,m] of Object.entries(input.measurements)){
        const p=point(joints[m.ids[1]])
        if(p)hits.push({key,m,p})
      }
      boxes=[]
      const samples=hits.map(o=>o.p)
      let path='',labels='',markers=''
      const m=input.measurements[selected]
      if(m){
        const [a,b,c]=m.ids.map(i=>joints[i])
        for(const end of [a,c])for(let k=0;k<=32;k++){
          const p=point(end.map((v,i)=>v+(b[i]-v)*k/32))
          if(p)samples.push(p)
        }
        const line=segment(a,b)+segment(b,c)
        path='<path class="shadow" d="'+line+'"/><path class="segments" d="'+line+'"/>'
        for(const p of [point(a),point(c)])if(p)path+='<circle class="end" cx="'+p[0]+'" cy="'+p[1]+'" r="5"/>'
        if(m.arc.length){
          let curve=''
          m.arc.forEach((a,i)=>{
            const p=point(a)
            if(p)samples.push(p)
            if(i)curve+=segment(m.arc[i-1],a)
          })
          const ext=m.arc[0].map((x,i)=>b[i]+1.35*(x-b[i]))
          path+='<path class="extension" d="'+segment(b,ext)+'"/><path class="curve" d="'+curve+'"/>'
        }
      }
      const order=[...hits].sort((a,b)=>Number(b.key===selected)-Number(a.key===selected))
      for(const {key,m,p} of order){
        const chosen=key===selected
        const text=label(m)+(chosen?'  '+value(m):'')
        labels+=badge(key,p,text,chosen?110:46,rect,boxes,samples,chosen)
        markers='<g data-joint="'+key+'" class="target '+(chosen?'chosen':'')+'" transform="translate('+p+')">'+
          '<circle r="'+(chosen?11:8)+'"/><circle r="3"/></g>'+markers
      }
      svg.innerHTML=path+labels+markers
      $('measureHint').textContent=selected&&!hits.some(h=>h.key===selected)?'关节在画外 · 请重置取景':''
    }
  }
  return {bind,layer:()=>active&&input?overlay:null}
}
