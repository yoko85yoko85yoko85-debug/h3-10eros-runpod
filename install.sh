#!/usr/bin/env bash
# 10Eros-Max Turbo-hybrid beta5 (TenStrip) + Qwen3-VL32B, downloaded from upstream; no custom image. Turbo is baked in, no Turbo LoRA.
set -euo pipefail
# Template CUDA13.2 pip constraints apply to its own venv, not this isolated one.
# Only this script's environment is changed; Jupyter and the template are untouched.
unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_EXTRA_INDEX_URL PIP_INDEX_URL PYTHONPATH
export PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
H3_POD_DIR="${H3_POD_DIR:-/opt/h3-10eros}"
H3_PORT="${H3_PORT:-8188}"
H3_NO_START="${H3_NO_START:-0}"
if [[ "${1:-}" == "--help" ]]; then
  echo 'Usage: bash install.sh; optional H3_POD_DIR=/opt/h3-10eros H3_PORT=8188 H3_NO_START=1'
  echo 'Requires Linux x86_64, root, Python3.11-3.13, NVIDIA24GB+, CUDA13-compatible driver, at least80GB free on container disk.'
  exit 0
fi
[[ $(id -u) == 0 ]] || { echo 'Run in the Pod Jupyter Terminal as root (or sudo bash this script).'; exit 1; }
command -v python3 >/dev/null || { echo 'Select a PyTorch/ComfyUI Pod template with Python3.11-3.13.'; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU was not detected; do not use a CPU Pod.'; exit 1; }
export H3_POD_DIR H3_PORT H3_NO_START
python3 - <<'PREFLIGHT'
import os,pathlib,re,shutil,subprocess,sys,platform
if not (3,11)<=sys.version_info[:2]<=(3,13):raise SystemExit('Python3.11-3.13 is required. Existing Jupyter Python is not modified.')
if platform.system()!='Linux' or platform.machine() not in ('x86_64','amd64'):raise SystemExit('Linux x86_64 Pod is required.')
if not shutil.which('apt-get'):raise SystemExit('Use a Debian/Ubuntu based PyTorch Pod template.')
if not os.environ['H3_PORT'].isdigit() or not 1024<=int(os.environ['H3_PORT'])<=65535:raise SystemExit('H3_PORT must be1024-65535.')
text=subprocess.check_output(['nvidia-smi'],text=True)
m=re.search(r'CUDA Version:\s*(\d+)\.(\d+)',text)
if not m or int(m[1])<13:raise SystemExit('This host driver does not report CUDA13 support. Choose a GPU host/template supporting CUDA13; no host driver will be changed by this script.')
root=pathlib.Path(os.environ['H3_POD_DIR']).resolve()
if root in (pathlib.Path('/'),pathlib.Path('/opt'),pathlib.Path('/workspace'),pathlib.Path('/root')):raise SystemExit('Use a dedicated installation directory, not a system root.')
if root.exists() and any(root.iterdir()) and not (root/'.h3-10eros-managed').exists():raise SystemExit('Installation directory already contains unmanaged files; choose a different H3_POD_DIR.')
root.mkdir(parents=True,exist_ok=True)
if shutil.disk_usage(root).free<80*1024**3 and not (root/'.h3-10eros-managed').exists():raise SystemExit('At least80GiB free is required for first installation (150GB container disk recommended).')
(root/'.h3-10eros-managed').touch()
print('Install location:',root,'; free GiB:',round(shutil.disk_usage(root).free/1024**3,1))
PREFLIGHT
mkdir -p "$H3_POD_DIR/tmp" "$H3_POD_DIR/cache/hf"
export H3_POD_DIR H3_PORT H3_NO_START HF_HOME="$H3_POD_DIR/cache/hf" TMPDIR="$H3_POD_DIR/tmp"
exec 9>"$H3_POD_DIR/install.lock"
flock -n 9 || { echo 'Another H3 install is already running.'; exit 1; }
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ffmpeg python3-venv build-essential libgomp1
if [[ ! -x "$H3_POD_DIR/venv/bin/python" ]]; then python3 -m venv "$H3_POD_DIR/venv"; fi
PYTHON="$H3_POD_DIR/venv/bin/python"
if [[ ! -d "$H3_POD_DIR/ComfyUI/.git" ]]; then
  git init "$H3_POD_DIR/ComfyUI"
  git -C "$H3_POD_DIR/ComfyUI" remote add origin https://github.com/Comfy-Org/ComfyUI.git
fi
COMFY_REV=da8bd08e48deee74d9f6c3bc00aed365b00ec209
if [[ $(git -C "$H3_POD_DIR/ComfyUI" rev-parse HEAD 2>/dev/null || true) != "$COMFY_REV" ]]; then
  if [[ -n $(git -C "$H3_POD_DIR/ComfyUI" status --porcelain --untracked-files=no) ]]; then echo 'ComfyUI has tracked local edits; not overwriting them.'; exit 1; fi
  git -C "$H3_POD_DIR/ComfyUI" fetch --depth 1 origin "$COMFY_REV"
  git -C "$H3_POD_DIR/ComfyUI" checkout --detach "$COMFY_REV"
fi
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchvision==0.26.0
printf '%s\n' 'torch==2.11.0' 'torchvision==0.26.0' > "$H3_POD_DIR/torch-constraints.txt"
"$PYTHON" -m pip install -c "$H3_POD_DIR/torch-constraints.txt" -r "$H3_POD_DIR/ComfyUI/requirements.txt" huggingface-hub==0.36.0
"$PYTHON" - <<'CHECKGPU'
import torch
if not torch.cuda.is_available():raise SystemExit('CUDA initialization failed; models have NOT been downloaded.')
p=torch.cuda.get_device_properties(0)
if p.total_memory<22*1024**3:raise SystemExit('Use a24GB-class GPU or larger for this original H3 setup.')
print('GPU:',p.name,'VRAM GiB:',round(p.total_memory/1024**3,2),'torch:',torch.__version__)
CHECKGPU

REFMOD_DIR="$H3_POD_DIR/ComfyUI/custom_nodes/ComfyUI-H3-RefMods-Lab"
REFMOD_REV=fe7d60e229f910731aa1f1ce4fef71f788586b26
REFMOD_URL=https://github.com/entert-ai/ComfyUI-H3-RefMods-Lab.git
if [[ ! -e "$REFMOD_DIR" ]]; then
  git init "$REFMOD_DIR"
  git -C "$REFMOD_DIR" remote add origin "$REFMOD_URL"
fi
if [[ ! -d "$REFMOD_DIR/.git" ]] || [[ $(git -C "$REFMOD_DIR" remote get-url origin) != "$REFMOD_URL" ]]; then
  echo "Unexpected RefMods Lab directory or origin: $REFMOD_DIR" >&2
  exit 1
fi
if [[ $(git -C "$REFMOD_DIR" rev-parse HEAD 2>/dev/null || true) != "$REFMOD_REV" ]]; then
  if [[ -n $(git -C "$REFMOD_DIR" status --porcelain --untracked-files=no) ]]; then
    echo "RefMods Lab has tracked local edits: $REFMOD_DIR" >&2
    exit 1
  fi
  git -C "$REFMOD_DIR" fetch --depth 1 origin "$REFMOD_REV"
  git -C "$REFMOD_DIR" checkout --detach "$REFMOD_REV"
fi
"$PYTHON" -m pip install -c "$H3_POD_DIR/torch-constraints.txt" -r "$REFMOD_DIR/requirements.txt"

cat > "$H3_POD_DIR/models.json" <<'H3_EMBED_MODELS_JSON'
{
  "files": [
    {
      "repo": "TenStrip/10Eros-Max",
      "revision": "8a198588c8870ab0d613b3492a3150d091c8c2dd",
      "hf_path": "10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors",
      "path": "diffusion_models/10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors",
      "size": 13997668774,
      "sha256": "a8067999c65594b462d581c02b8a0573dd42d9812a14c586150a947c13388f2e"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
      "size": 15687142551,
      "sha256": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "vae/minimax_h3_audio_vae_fp32.safetensors",
      "size": 605254808,
      "sha256": "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "vae/minimax_h3_video_vae_fp16.safetensors",
      "size": 5207808496,
      "sha256": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
    }
  ]
}

H3_EMBED_MODELS_JSON

cat > "$H3_POD_DIR/workflow.py" <<'H3_EMBED_WORKFLOW_PY'
"""Build an editable UI graph and matching API graph using only core nodes."""
import json
from pathlib import Path

MODEL='10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors'
# Turbo is baked into 10Eros-Max: no LoraLoaderModelOnly node, 8 steps, no Turbo LoRA.
CLIP='qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
VAE='minimax_h3_video_vae_fp16.safetensors'
AUDIO='minimax_h3_audio_vae_fp32.safetensors'

SIZE_NOTE="""| megapixels | Aspect | Output (multiple=32) |
|---|---|---|
| 0.2 | 16:9 | 608 x 352 |
| 0.3 | 16:9 | 736 x 416 |
| 0.4 | 16:9 | 864 x 480 |
| 0.5 | 16:9 | 960 x 544 |
| 0.6 | 16:9 | 1056 x 608 |
| 0.7 | 16:9 | 1152 x 640 |
| 0.8 | 16:9 | 1216 x 672 |
| 0.9 | 16:9 | 1280 x 736 |
| 0.98 | 16:9 | 1344 x 768 (official 768p) |"""

def build():
    prompt='A ceramic mug on a wooden table. The camera moves slowly closer. Soft room ambience, no dialogue, no music.'
    specs=[
     (1,'UNETLoader',{'unet_name':MODEL,'weight_dtype':'default'},['MODEL'],[MODEL,'default'],[0,0]),
     (3,'CLIPLoader',{'clip_name':CLIP,'type':'minimax','device':'default'},['CLIP'],[CLIP,'minimax','default'],[0,220]),
     (4,'VAELoader',{'vae_name':VAE},['VAE'],[VAE],[0,430]),
     (5,'VAELoader',{'vae_name':AUDIO},['VAE'],[AUDIO],[0,560]),
     (6,'LoadImage',{'image':'h3-10eros-example.png'},['IMAGE','MASK'],['h3-10eros-example.png','image'],[0,720]),
     (17,'ImageScaleToTotalPixels',{'image':[6,0],'upscale_method':'nearest-exact','megapixels':0.4,'resolution_steps':32},['IMAGE'],['nearest-exact',0.4,32],[370,240]),
     (18,'GetImageSize',{'image':[17,0]},['INT','INT','INT'],[],[370,900]),
     (7,'MiniMaxH3ImageToVideo',{'clip':[3,0],'vae':[4,0],'prompt':prompt,'width':[18,0],'height':[18,1],'length':[20,1],'first_frame':[17,0]},['CONDITIONING','LATENT'],[prompt,864,480,243],[740,240]),
     (19,'PrimitiveFloat',{'value':10.0},['FLOAT'],[10.0],[0,1080]),
     (20,'ComfyMathExpression',{'expression':'max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17','values.a':[19,0]},['FLOAT','INT','BOOL'],['max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17'],[370,1080]),
     (8,'BasicGuider',{'model':[1,0],'conditioning':[7,0]},['GUIDER'],[],[1150,0]),
     (9,'RandomNoise',{'noise_seed':42},['NOISE'],[42,'fixed'],[740,0]),
     (10,'KSamplerSelect',{'sampler_name':'res_multistep'},['SAMPLER'],['res_multistep'],[1150,160]),
     (11,'BasicScheduler',{'model':[1,0],'scheduler':'simple','steps':8,'denoise':1.0},['SIGMAS'],['simple',8,1.0],[1150,290]),
     (12,'SamplerCustomAdvanced',{'noise':[9,0],'guider':[8,0],'sampler':[10,0],'sigmas':[11,0],'latent_image':[7,1]},['LATENT','LATENT'],[],[1500,180]),
     (13,'VAEDecode',{'samples':[12,0],'vae':[4,0]},['IMAGE'],[],[1840,180]),
     (14,'VAEDecodeAudio',{'samples':[12,0],'vae':[5,0]},['AUDIO'],[],[1840,360]),
     (15,'CreateVideo',{'images':[13,0],'audio':[14,0],'fps':24.0},['VIDEO'],[24.0,'auto','sRGB','auto','none'],[2190,180]),
     (16,'SaveVideo',{'video':[15,0],'filename_prefix':'H3-10Eros/video','format':'auto','codec':'auto'},['VIDEO'],['H3-10Eros/video','auto','auto','auto'],[2540,180]),
    ]
    api={str(i):{'class_type':t,'inputs':inputs} for i,t,inputs,_,_,_ in specs}
    nodes=[];byid={};links=[]
    for order,(i,t,inputs,outputs,widgets,pos) in enumerate(specs):
        n={'id':i,'type':t,'pos':pos,'size':[330,350 if i in (6,7,16) else 160],
          'flags':{},'order':order,'mode':0,'inputs':[],
          'outputs':[{'name':x,'type':x,'links':[],'slot_index':j} for j,x in enumerate(outputs)],
          'properties':{'Node name for S&R':t},'widgets_values':widgets}
        byid[i]=n;nodes.append(n)
    for i,_,inputs,_,_,_ in specs:
        for name,v in inputs.items():
            if not isinstance(v,list):continue
            upstream,slot=v;typ=byid[upstream]['outputs'][slot]['type'];lid=len(links)+1
            targetslot=len(byid[i]['inputs']);links.append([lid,upstream,slot,i,targetslot,typ])
            byid[i]['inputs'].append({'name':name,'type':typ,'link':lid})
            byid[upstream]['outputs'][slot]['links'].append(lid)
    nodes.append({'id':21,'type':'MarkdownNote','pos':[0,900],'size':[330,380],'flags':{},'order':len(nodes),'mode':0,'inputs':[],'outputs':[],'title':'Note: Size Settings Reference','properties':{},'widgets_values':[SIZE_NOTE],'widgets_values_named':{'text':SIZE_NOTE},'color':'#222','bgcolor':'#000'})
    return {'last_node_id':21,'last_link_id':len(links),'nodes':nodes,'links':links,'groups':[],
       'config':{},'extra':{'ds':{'scale':0.45,'offset':[30,100]}},'version':0.4},api

def write(root):
    root=Path(root);ui,api=build()
    dest=root/'ComfyUI/user/default/workflows';dest.mkdir(parents=True,exist_ok=True)
    (dest/'H3-10Eros-I2V.json').write_text(json.dumps(ui,ensure_ascii=False,indent=2))
    (root/'H3-10Eros-I2V-API.json').write_text(json.dumps(api,ensure_ascii=False,indent=2))

if __name__=='__main__':
    import sys
    write(sys.argv[1])

H3_EMBED_WORKFLOW_PY

cat > "$H3_POD_DIR/manage.py" <<'H3_EMBED_MANAGE_PY'
"""Restart only an idle ComfyUI on the requested port, preserving other services."""
import argparse,json,os,signal,socket,subprocess,time,urllib.request,urllib.error
from pathlib import Path


def process_table(proc=Path('/proc')):
    result={}
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0');args=[a.decode(errors='replace') for a in args if a]
            cwd=os.readlink(p/'cwd');ppid=int(next(x for x in (p/'status').read_text().splitlines() if x.startswith('PPid:')).split()[1])
            result[int(p.name)]=(args,cwd,ppid)
        except (OSError,ValueError,StopIteration):pass
    return result


def is_comfy(args,cwd):
    if not args:return False
    return any(Path(a).name=='main.py' for a in args[1:]) and ('comfy' in cwd.lower() or any('comfy' in a.lower() for a in args))


def port_of(args):
    try:
        if '--port' in args:return int(args[args.index('--port')+1])
        return int(next(a.split('=',1)[1] for a in args if a.startswith('--port='))) if any(a.startswith('--port=') for a in args) else 8188
    except (ValueError,IndexError):return None


def ancestors(pid,table):
    result=set()
    while pid in table and pid not in result:
        result.add(pid);pid=table[pid][2]
    return result


def check_idle(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/queue',timeout=5) as r:d=json.load(r)
    except Exception:raise RuntimeError('Cannot confirm existing ComfyUI is idle; it was NOT stopped. Check its queue and retry.')
    if not isinstance(d.get('queue_running'),list) or not isinstance(d.get('queue_pending'),list):raise RuntimeError('Unrecognized ComfyUI queue response; no service was stopped.')
    if d.get('queue_running') or d.get('queue_pending'):
        raise RuntimeError('ComfyUI has running/queued work; it was NOT stopped. Finish it before retrying.')


def is_runpod_template():
    start=Path('/start.sh')
    return Path('/opt/comfyui-auth-proxy/auth_proxy.py').is_file() and start.is_file() and 'COMFYUI_INTERNAL_PORT=18188' in start.read_text()


def connection_config(public_port):
    if public_port==8188 and is_runpod_template():return 18188,'127.0.0.1',True
    return public_port,'0.0.0.0',False


def check_proxy(public_port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{public_port}/',timeout=5) as r:pass
    except urllib.error.HTTPError as e:
        if e.code==401:return
        raise RuntimeError('Template password proxy is not ready; no service was stopped.')
    except Exception:
        raise RuntimeError('Template password proxy is unavailable. Set COMFYUI_PASSWORD in Pod settings and let template startup complete. No service was stopped.')
    raise RuntimeError('Expected the template password proxy on public8188. Refusing to bypass it.')


def wait_for_port(listen,port,seconds=15):
    # Match aiohttp's listener semantics. Without SO_REUSEADDR, TIME_WAIT
    # connections from the old server can look like a live port owner.
    deadline=time.monotonic()+seconds
    while True:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                probe.bind((listen,port))
                return
            except OSError:
                if time.monotonic()>=deadline:
                    raise RuntimeError('A live listener still occupies port '+str(port)+'. No unrelated service was stopped. Run: ss -ltnp | grep '+str(port)) from None
        time.sleep(1)


def restart(root,port):
    public_port=port;port,listen,preserve_proxy=connection_config(public_port)
    if preserve_proxy:check_proxy(public_port)
    table=process_table();pids=[pid for pid,(args,cwd,_) in table.items() if is_comfy(args,cwd) and port_of(args)==port]
    if len(pids)>1:raise RuntimeError('Multiple ComfyUI processes on the selected port; no service was stopped.')
    if pids:
        pid=pids[0]
        if pid==1:raise RuntimeError('ComfyUI is container PID1; it was not stopped to avoid stopping the Pod. Use H3_PORT=8189 and expose that port instead.')
        check_idle(port);owned=ancestors(pid,table);supervised=False
        try:
            r=subprocess.run(['supervisorctl','status'],capture_output=True,text=True,timeout=15)
            for line in r.stdout.splitlines():
                words=line.split()
                if len(words)>3 and words[1]=='RUNNING' and words[2]=='pid':
                    parent=int(words[3].rstrip(','))
                    if parent in owned:
                        if 'comfy' not in words[0].lower() or any(parent in ancestors(child,table) and any('jupyter' in arg.lower() or 'filebrowser' in arg.lower() for arg in entry[0]) for child,entry in table.items()):
                            raise RuntimeError('ComfyUI is controlled by a shared/unknown service; no service was stopped.')
                        subprocess.run(['supervisorctl','stop',words[0]],check=True,timeout=60);supervised=True;break
        except FileNotFoundError:pass
        if not supervised:os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            try:os.kill(pid,0)
            except ProcessLookupError:break
            time.sleep(1)
    # Refuse to kill a respawned process or an unrelated listener.
    wait_for_port(listen,port)
    env=os.environ.copy();env.update(HF_HOME=str(root/'cache/hf'),PYTHONUNBUFFERED='1')
    command=[str(root/'venv/bin/python'),str(root/'ComfyUI/main.py'),'--listen',listen,'--port',str(port),
             '--disable-all-custom-nodes','--whitelist-custom-nodes','ComfyUI-H3-RefMods-Lab','--disable-auto-launch']
    log=root/'comfyui.log'
    with log.open('ab',buffering=0) as f:
        process=subprocess.Popen(command,cwd=root/'ComfyUI',env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'comfyui.pid').write_text(str(process.pid))
    for _ in range(180):
        if process.poll() is not None:raise RuntimeError('ComfyUI exited. See '+str(log))
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/object_info',timeout=3) as r:info=json.load(r)
            graph=json.loads((root/'H3-10Eros-I2V-API.json').read_text())
            missing={n['class_type'] for n in graph.values()}-set(info)
            if missing:raise RuntimeError('Missing core nodes: '+', '.join(sorted(missing)))
            required = {'H3RefModLabCreate', 'H3RefModLabCreateAudio', 'H3RefModLabCombineV2',
                        'H3RefModLabSave', 'H3RefModLabLoad', 'H3RefModLabTextEncode'}
            if required - set(info):
                raise RuntimeError('Missing RefMods Lab nodes: '+', '.join(sorted(required - set(info))))
            for n in graph.values():
                schema=info[n['class_type']]['input']
                for key,value in n['inputs'].items():
                    if isinstance(value,list):continue
                    spec=schema.get('required',{}).get(key) or schema.get('optional',{}).get(key)
                    if spec and isinstance(spec[0],list) and value not in spec[0]:
                        raise RuntimeError('Unavailable model/option: '+str(value))
            print('READY: ComfyUI on public port '+str(public_port)+'; H3 core nodes and selected model filenames verified. GPU generation remains untested on this Pod.',flush=True)
            return
        except (urllib.error.URLError,TimeoutError,ConnectionError):time.sleep(1)
    raise RuntimeError('ComfyUI did not become ready within 180s; see '+str(log))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8188);a=p.parse_args()
    if not 1024<=a.port<=65535:raise SystemExit('Invalid port')
    restart(a.root,a.port)

H3_EMBED_MANAGE_PY

cat > "$H3_POD_DIR/setup.py" <<'H3_EMBED_SETUP_PY'
"""Download verified original H3 Turbo8 assets; no image extraction or generation."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from huggingface_hub import hf_hub_download
from workflow import write
ROOT=Path(sys.argv[1]);COMFY=ROOT/'ComfyUI'
MANIFEST=json.loads((ROOT/'models.json').read_text())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def matches(path,spec):
    if not path.is_file() or path.stat().st_size!=spec['size']:return False
    marker=ROOT/'verified'/ (spec['sha256']+'.json')
    fingerprint={'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    if marker.exists() and json.loads(marker.read_text())==fingerprint:return True
    if digest(path)!=spec['sha256']:return False
    marker.parent.mkdir(parents=True,exist_ok=True);marker.write_text(json.dumps(fingerprint));return True


def main():
    missing=sum(spec['size'] for spec in MANIFEST['files'] if not (COMFY/'models'/spec['path']).is_file())
    if shutil.disk_usage(ROOT).free < missing+8*1024**3:raise RuntimeError('Insufficient container disk space for remaining model downloads plus8GiB headroom.')
    for spec in MANIFEST['files']:
        path=COMFY/'models'/spec['path']
        if matches(path,spec):print('Reuse verified: '+spec['path'],flush=True);continue
        print('Downloading '+spec['path']+' ('+str(round(spec['size']/1e9,2))+' GB)',flush=True)
        downloaded=Path(hf_hub_download(repo_id=spec['repo'],filename=spec.get('hf_path',spec['path']),revision=spec['revision'],local_dir=COMFY/'models',force_download=path.exists()))
        if downloaded.resolve()!=path.resolve():
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():path.unlink()
            downloaded.replace(path);downloaded=path
        if not matches(downloaded,spec):raise RuntimeError('Model integrity mismatch: '+spec['path'])
        print('SHA256 OK: '+spec['path'],flush=True)
    write(ROOT)
    from PIL import Image,ImageDraw
    example=COMFY/'input/h3-10eros-example.png';example.parent.mkdir(parents=True,exist_ok=True)
    if not example.exists():
        im=Image.new('RGB',(640,384),(190,204,210));d=ImageDraw.Draw(im);d.rectangle((0,250,640,384),fill=(144,105,72));d.rounded_rectangle((255,120,370,275),radius=20,fill=(231,223,202));d.ellipse((348,150,408,235),outline=(231,223,202),width=13);im.save(example)
    print('DOWNLOAD_COMPLETE: models and UI/API workflows installed. No GPU generation has been submitted.',flush=True)

if __name__=='__main__':main()

H3_EMBED_SETUP_PY

"$PYTHON" "$H3_POD_DIR/setup.py" "$H3_POD_DIR"
"$PYTHON" - "$H3_POD_DIR" <<'INSTALL_REFMOD_WORKFLOWS'
import base64, gzip, json, sys
from pathlib import Path
root = Path(sys.argv[1]) / 'ComfyUI'
dest = root / 'user/default/workflows'
dest.mkdir(parents=True, exist_ok=True)
workflows = json.loads(gzip.decompress(base64.b64decode(
    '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'
)))
for name, workflow in workflows.items():
    path = dest / name
    try:
        with path.open('x', encoding='utf-8') as f:
            json.dump(workflow, f, ensure_ascii=False, indent=2)
    except FileExistsError:
        print('Keeping existing workflow:', path)
print('RefMods and R2V workflows available in', dest)
INSTALL_REFMOD_WORKFLOWS
cat > "$H3_POD_DIR/restart-comfyui.sh" <<'RESTART'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/venv/bin/python" "$HERE/manage.py" --root "$HERE" --port "${H3_PORT:-8188}"
RESTART
chmod +x "$H3_POD_DIR/restart-comfyui.sh"
if [[ "$H3_NO_START" != 1 ]]; then
  "$H3_POD_DIR/restart-comfyui.sh"
else
  echo "Install complete. To start/restart only ComfyUI: bash $H3_POD_DIR/restart-comfyui.sh"
fi
printf '\nOpen the Pod HTTP service on port %s. In ComfyUI Workflows, open H3-10Eros-I2V.json.\n' "$H3_PORT"
echo 'Models: 35.50GB; output videos: '"$H3_POD_DIR/ComfyUI/output"
echo 'ComfyUI log: '"$H3_POD_DIR/comfyui.log"
echo 'Container disk is deleted when the Pod is terminated. Jupyter/FileBrowser were not restarted.'
