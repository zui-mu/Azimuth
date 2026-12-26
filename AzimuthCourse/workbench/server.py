import json
import os
import secrets
import shutil
from .integrity import verify, seal
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .data import digest, CASES, ROOT, import_input, inspect_case, paths, read, scene

BUSY = ('validating','running','cancelling')
PROFILES = ('P3', 'A', 'D300')


class Studio:
    def __init__(self, assets, folder, blender):
        self.assets, self.folder, self.blender = assets, folder, blender
        self.inputs = folder / 'imports'
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.proc = None
        self.job = dict(state='idle', lines=[], done=[])
        self.closing = False
        self.thread = None
        self.invalid = {}
        self.profiles = {}
        self.cases = {}
        for k in [*CASES, *(p.name for p in self.inputs.glob('user_*/ready') for p in [p.parent])]:
            self.register(k)
        self.history = {}
        for p in folder.glob('*.json'):
            if re.fullmatch('[0-9a-f]{32}',p.stem):
                try:
                    self.history[p.stem] = self.checked(p.stem)
                except Exception:
                    self.invalid[p.stem]='记录不完整或身份冲突，已隔离'

    def checked(self,rid):
        if not re.fullmatch('[0-9a-f]{32}',rid):
            raise ValueError('记录编号无效')
        index=self.folder/(rid+'.json')
        p=self.folder/rid
        if index.resolve()!=index or p.resolve()!=p:
            raise ValueError('历史目录不允许跳转')
        entry=read(index)
        views,cad=paths(entry['key'],self.assets,self.inputs)
        return verify(p,entry,views,cad)

    def verified(self,rid):
        if rid not in self.history:
            raise ValueError('未登记的运行')
        try:
            entry=self.checked(rid)
            if entry!=self.history[rid]:
                raise ValueError('索引已改变')
            return entry
        except Exception as exc:
            with self.lock:
                self.invalid[rid]='历史结果损坏或身份冲突'
                self.history.pop(rid,None)
            raise ValueError('结果验证失败，已隔离该条记录') from exc

    def exported(self,rid):
        p=self.folder/rid
        mark=self.folder/'exports'/rid/'latest.json'
        if mark.exists():
            item=read(mark)
            if not re.fullmatch('[0-9a-f]{32}',item['id']):
                raise ValueError('导出编号错误')
            out=mark.parent/item['id']/'blender'
        else:
            out=p/'blender'
        if not (out/'verification.json').exists():
            return None
        record=read(out/'verification.json')
        if (record['status']!='PASS' or record['run_identity']['result_npz_sha256']!=digest(p/'result.npz')
                or not (out/'interaction.blend').is_file()):
            return None
        if mark.exists() and digest(out/'interaction.blend')!=item['sha256']:
            return None
        return out

    def register(self, key):
        err = ''
        try:
            v, c = paths(key, self.assets, self.inputs)
            inspect_case(v,c)
        except Exception as e:
            err = '输入不可用 · ' + str(e)
        self.cases[key] = dict(title=CASES.get(key, ('自定义 '+key[-5:],''))[0],
                               note=CASES.get(key, ('','仅本机导入'))[1],error=err,
                               source='course' if key in CASES else 'import',public=key in CASES and key!='switch')

    def info(self, key):
        return inspect_case(*paths(key,self.assets,self.inputs))

    def status(self):
        with self.lock:
            return dict(invalid_history=self.invalid.copy(),cases=self.cases.copy(),history=self.history.copy(),profiles=self.profiles.copy(),
                        blender=bool(self.blender and self.blender.is_file()),
                        job={**self.job,'lines':self.job['lines'][-24:],'done':self.job['done'][:]})

    def stop(self):
        with self.lock:
            if self.job['state'] in BUSY:
                self.job['cancel']=True
                self.job['state']='cancelling'
                if self.job['mode']=='check':
                    self.profiles.clear()
                if self.proc and self.proc.poll() is None:
                    if os.name=='nt':
                        subprocess.run(['taskkill','/T','/F','/PID',str(self.proc.pid)],capture_output=True)
                    else:
                        import signal
                        os.killpg(self.proc.pid,signal.SIGTERM)

    def start(self, key, mode, export=None):
        with self.lock:
            if self.closing or self.job['state'] in BUSY:
                raise ValueError('正在执行另一任务')
            if mode not in (*PROFILES,'all','check','export'):
                raise ValueError('未知策略')
            if mode!='export' and export is not None:
                raise ValueError('无效导出请求')
            if mode=='export':
                entry=self.verified(export)
                if entry['evidence']!='sealed' or not self.blender or not self.blender.is_file():
                    raise ValueError('需完整完成记录及可用 Blender')
                key=entry['key']
            elif mode=='check':
                self.profiles.clear()
            elif mode!='check' and (key not in self.cases or self.cases[key]['error']):
                raise ValueError('请先选择有效案例')
            self.job=dict(state='validating' if mode=='check' else 'running',mode=mode,key=key,start=time.time(),lines=[],done=[],cancel=False,id=uuid.uuid4().hex)
            self.thread=threading.Thread(target=self.worker,args=(self.job,export))
            self.thread.start()
            return self.job['id']

    def execute(self,j,args):
        env={k:v for k,v in os.environ.items() if not k.upper().startswith(('AZIMUTH','PYTHON'))}
        env.update(PYTHONUTF8='1',TMP=str(self.folder),TEMP=str(self.folder),
                   BLENDER_USER_CONFIG=str(self.folder/'blconfig'))
        with self.lock:
            if j['cancel']:
                raise ValueError('已取消')
            self.proc=p=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'main.py'),'--asset-mode','standalone',
                                          '--asset-root',str(self.assets),*map(str,args)],env=env,cwd=ROOT,
                                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',
                                         errors='replace',start_new_session=os.name!='nt')
        tail=[]
        with (self.folder/(j['id']+'.log')).open('a',encoding='utf8') as log:
            for line in p.stdout:
                log.write(line)
                log.flush()
                if not line.startswith('{'):
                    if line.startswith(('Traceback','  File ')):continue
                    tail.append(line.strip()[:400])
                    j['lines'].append(tail[-1])
        if p.wait():
            raise ValueError('运行失败，请核对授权资产、模型摘要及输入。'+ ' '.join(tail[-2:]))
        if j['cancel']:
            raise ValueError('已取消')

    def worker(self,j,export):
        try:
            if export:
                src=self.folder/export
                target=self.folder/'exports'/export/j['id']
                if not target.resolve().is_relative_to(self.folder):raise ValueError('导出路径无效')
                target.mkdir(parents=True)
                for name in ('run.json','result.npz','decision.json','metrics.json','prediction_summary.json','pre_selected.npz','summary.json'):
                    if (src/name).is_file():shutil.copyfile(src/name,target/name)
                self.verified(export)
                self.execute(j,['--export-result',target,'--blender',self.blender])
                out=target/'blender'
                check=read(out/'verification.json')
                if check['status']!='PASS' or check['run_identity']['result_npz_sha256']!=digest(src/'result.npz'):
                    raise ValueError('独立回读失败')
                mark=dict(id=j['id'],sha256=digest(out/'interaction.blend'))
                with self.lock:
                    if not j['cancel']:
                        tmp=target/'latest.tmp'
                        tmp.write_text(json.dumps(mark),encoding='utf8')
                        tmp.replace(target.parent/'latest.json')
                        j['done'].append(export)
            elif j['mode']=='check':
                for m in PROFILES:
                    if j['cancel']:break
                    j['current']=m
                    try:
                        self.execute(j,['--verify-profile',m])
                        status='OK'
                    except Exception as exc:
                        status=str(exc)
                    with self.lock:
                        if not j['cancel']:self.profiles[m]=status
                if not j['cancel'] and any(self.profiles.get(m)!='OK' for m in PROFILES):
                    raise ValueError('部分模型预检失败，请查看设置')
            else:
                for m in (('A','D300','P3') if j['mode']=='all' else (j['mode'],)):
                    if self.profiles.get(m)!='OK':
                        raise ValueError('方案未通过预检 '+self.profiles.get(m,''))
                    j['current']=m
                    key=j['key']
                    before=self.info(key)['identity']
                    v,c=paths(key,self.assets,self.inputs)
                    rid=uuid.uuid4().hex
                    start=time.time()
                    p=self.folder/rid
                    self.execute(j,['--candidate',m,'--views',v,'--furniture',c,'--output',p])
                    result=scene(p)
                    if before!=self.info(key)['identity'] or not (p/'report.html').exists():
                        raise ValueError('输入变化或输出不完整')
                    entry=dict(key=key,profile=m,identity=before,at=start,seconds=time.time()-start,
                               changed=result['candidate'].get('branch_changed',False))
                    with self.lock:
                        if j['cancel']:break
                        verified=seal(p,entry,v,c)
                        tmp=self.folder/(rid+'.tmp')
                        tmp.write_text(json.dumps(verified),encoding='utf8')
                        tmp.rename(tmp.with_suffix('.json'))
                        self.history[rid]=verified
                        j['done'].append(rid)
        except Exception as e:
            j['error']=str(e)
        finally:
            with self.lock:
                j['end']=time.time()
                j['state']='cancelled' if j['cancel'] else 'failed' if 'error' in j else 'complete'

    def api(self, a):
        op=a['op']
        if op.startswith('general-'):
            from .general import api
            return api(self,a)
        if op=='status':return self.status()
        if op=='input':return self.info(a['key'])
        if op=='start':return self.start(a.get('key'),a['mode'],a.get('rid'))
        if op=='cancel':return self.stop()
        if op=='import':
            key=import_input(a['files'],self.inputs)
            self.register(key)
            return key
        if op=='blender':
            # Native trusted picker. The browser cannot submit an executable path.
            exe=subprocess.check_output([sys.executable,'-B','-c',
                'from tkinter import filedialog;print(filedialog.askopenfilename(filetypes=[("Blender","blender.exe")]))'],
                env=dict(os.environ,PYTHONUTF8='1'),encoding='utf8').strip()
            if exe and Path(exe).name.lower()=='blender.exe':
                self.blender=Path(exe)
            return bool(self.blender)
        rid=a['rid']
        entry=self.verified(rid)
        p=self.folder/rid
        try:
            out=self.exported(rid)
        except Exception:
            out=None
        if op=='scene':
            return {**entry,**scene(p),'owned':entry['evidence']=='sealed',
                    'exported':bool(out),'blender_status':'PASS' if out else None}
        if op=='open':
            if a['what']=='blend' and not out:raise ValueError('缺少有效回读')
            if a['what']=='html' and entry['evidence']!='sealed':raise ValueError('旧报告缺少完成凭据')
            target={'folder':p,'html':p/'report.html','blend':out/'interaction.blend' if out else None}[a['what']]
            if not target.exists() or not target.resolve().is_relative_to(self.folder):
                raise ValueError('目标尚未生成')
            os.startfile(target)
            return True
        raise ValueError('未知请求')


def serve(studio, port, auto):
    token=secrets.token_hex(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass

        def reply(self,data,mime='application/json',code=200):
            self.send_response(code)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            mime={'/':'text/html','/general.js':'text/javascript','/measurement.js':'text/javascript','/app.js':'text/javascript','/viewer.js':'text/javascript','/styles.css':'text/css'}
            if self.headers.get('Host')!=host or self.path not in mime:return self.send_error(404)
            raw=(ROOT/'workbench/static'/ (self.path[1:] or 'index.html')).read_bytes()
            self.reply(raw.replace(b'__SESSION__',token.encode()),mime[self.path])

        def do_POST(self):
            if (self.path!='/api' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host
                    or self.headers.get('X-Session')!=token):return self.send_error(403)
            try:
                size=int(self.headers['Content-Length'])
                if not 0<size<=23000000:raise ValueError('请求过大')
                payload=json.loads(self.rfile.read(size))
                if payload.get('op')=='exit':
                    with studio.lock:studio.closing=True
                    self.reply(b'true')
                    threading.Thread(target=self.server.shutdown).start()
                    return
                answer=studio.api(payload)
                self.reply(json.dumps(answer,allow_nan=False).encode())
            except Exception as e:
                self.reply(json.dumps(dict(error='请核对输入、标定、米制家具与本机资产 · '+str(e))).encode(),code=400)
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        print('http://'+host,flush=True)
        studio.start(None,'check')
        if auto:webbrowser.open('http://'+host)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:
            studio.stop()
            if studio.thread:studio.thread.join()
