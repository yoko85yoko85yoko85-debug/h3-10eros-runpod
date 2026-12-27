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
            required = {'H3RefModLabCreate', 'H3RefModLabCreateVideo', 'H3RefModLabCreateAudio', 'H3RefModLabCombineV2',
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
