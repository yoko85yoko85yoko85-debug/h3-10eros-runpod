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

# Alternative RefMod implementation (Luisacaotica, compressed latents); file format is
# incompatible with the Lab pack above, both are kept so they can be compared.
REFMODB_DIR="$H3_POD_DIR/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3Mod"
REFMODB_REV=54f93eb6569fe35c9303e9bceb1c8b66c5722bbf
REFMODB_URL=https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod.git
if [[ ! -e "$REFMODB_DIR" ]]; then
  git init "$REFMODB_DIR"
  git -C "$REFMODB_DIR" remote add origin "$REFMODB_URL"
fi
if [[ ! -d "$REFMODB_DIR/.git" ]] || [[ $(git -C "$REFMODB_DIR" remote get-url origin) != "$REFMODB_URL" ]]; then
  echo "Unexpected MiniMaxH3Mod directory or origin: $REFMODB_DIR" >&2
  exit 1
fi
if [[ $(git -C "$REFMODB_DIR" rev-parse HEAD 2>/dev/null || true) != "$REFMODB_REV" ]]; then
  if [[ -n $(git -C "$REFMODB_DIR" status --porcelain --untracked-files=no) ]]; then
    echo "MiniMaxH3Mod has tracked local edits: $REFMODB_DIR" >&2
    exit 1
  fi
  git -C "$REFMODB_DIR" fetch --depth 1 origin "$REFMODB_REV"
  git -C "$REFMODB_DIR" checkout --detach "$REFMODB_REV"
fi
"$PYTHON" -m pip install -c "$H3_POD_DIR/torch-constraints.txt" -r "$REFMODB_DIR/requirements.txt"


# Japanese -> English prompt conversion node (OpenRouter/Gemini, key from env var only).
LLM_NODE_DIR="$H3_POD_DIR/ComfyUI/custom_nodes/ComfyUI-LLM-Prompt-JP"
mkdir -p "$LLM_NODE_DIR"
cat > "$LLM_NODE_DIR/__init__.py" <<'H3_EMBED_LLM_NODE_PY'
"""ComfyUI-LLM-Prompt-JP

日本語の短い指示を、LLM（OpenRouter / Gemini）で英語の詳しい
動画生成プロンプトに変換するカスタムノード。

APIキーはワークフローJSONに書かない。環境変数から読む:
  OPENROUTER_API_KEY / GEMINI_API_KEY
（生成動画のメタデータにワークフローが埋め込まれるため）
"""

import json
import os
import urllib.error
import urllib.request

DEFAULT_SYSTEM_PROMPT = """You convert a short Japanese instruction into a detailed English prompt for a video generation model (MiniMax H3 FL2VA: first-frame-to-video).

The attached image, if any, is the fixed first frame of the video. Describe the motion starting from exactly that pose, framing, clothing and scene. Keep the person's face, body, clothing and the background consistent with the image unless the instruction explicitly changes them (for example undressing). Do not invent a different outfit, location or camera angle.

Rules:
- Output ONLY the English prompt in exactly this structure, with a blank line between sections. No explanations, no extra headings, no quotation marks around the whole prompt:

<One detailed paragraph: subject, appearance as in the image, action/motion in sequence, then camera. End the paragraph with: Natural motion, realistic style.>

overall_soundscape: <ambient sounds, voices and dialogue lines if given, as a comma-separated list>

non_diegetic_music: N/A

- Describe motion concretely and in sequence, fitting the requested duration if given. Cut wasted transit.
- Camera: keep it fixed unless instructed otherwise. Always include wording that there is no zoom in and no zoom out, and no cutaway.
- If a man is present but not the actor, state explicitly that he remains completely still and motionless.
- Music: non_diegetic_music is always exactly N/A. Never add background music.
- Keep every detail from the Japanese instruction; do not add new characters or events."""


# 無料モデルの共有枠が429の時に順に試す代替（画像対応モデル）
FALLBACK_MODELS = [
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "particle-ai/particle-1:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]

# 画像対応モデルが全滅/拒否した時に、画像なしで試すテキストモデル
TEXT_FALLBACK_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "recursive/flint-v1.1:free",
    "prime-intellect/intellect-4:free",
    "z-ai/glm-5.3:free",
    "liquid/lfm-3-1.7b:free",
    "scaledown/toolcall:free",
]

REFUSAL_MARKERS = (
    "i can't", "i cannot", "i can not", "i'm not able", "i am not able",
    "i'm unable", "i am unable", "unable to generate", "unable to create",
    "申し訳", "できません", "お手伝いできません",
)


def _looks_like_refusal(text):
    low = text.strip().lower()
    return any(m in low for m in REFUSAL_MARKERS)


def _endpoint_and_key(api):
    if api == "Gemini":
        # Gemini の OpenAI 互換エンドポイント
        return (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            os.environ.get("GEMINI_API_KEY", "").strip(),
            "GEMINI_API_KEY",
        )
    return (
        "https://openrouter.ai/api/v1/chat/completions",
        os.environ.get("OPENROUTER_API_KEY", "").strip(),
        "OPENROUTER_API_KEY",
    )


def _extract_text(data):
    try:
        return (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def convert_prompt(api, model, japanese, system_prompt, temperature, timeout=120, image_data_url=None):
    """LLM を呼んで英語プロンプト文字列を返す。失敗時は RuntimeError。"""
    url, key, env_name = _endpoint_and_key(api)
    if not key:
        raise RuntimeError(
            f"環境変数 {env_name} が設定されていません。"
            "ComfyUI 起動前に export してください（ワークフローには書かない）。"
        )
    if not japanese.strip():
        raise RuntimeError("「日本語の指示」が空です。")
    if not model.strip():
        raise RuntimeError("「モデル名」が空です。")

    user_content = japanese
    if image_data_url:
        user_content = [
            {"type": "text", "text": japanese},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    attempts = [(model.strip(), True)]
    if api == "OpenRouter":
        attempts += [(m, True) for m in FALLBACK_MODELS if m != model.strip()]
        attempts += [(m, False) for m in TEXT_FALLBACK_MODELS]
    data = None
    last_error = None
    for attempt_model, use_image in attempts:
        content = user_content if use_image else japanese.strip()
        payload = {
            "model": attempt_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": float(temperature),
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text_out = _extract_text(data)
            if not text_out or _looks_like_refusal(text_out):
                print(f"[LLMプロンプト変換] {attempt_model} が拒否しました。次のモデルを試します")
                last_error = RuntimeError(f"全モデルが拒否/失敗しました。最後の応答: {text_out[:200]}")
                data = None
                continue
            if attempt_model != model.strip():
                print(f"[LLMプロンプト変換] {model.strip()} の代わりに {attempt_model} で変換しました")
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last_error = RuntimeError(f"{api} API エラー HTTP {e.code} ({attempt_model}): {body}")
            if e.code not in (429, 500, 502, 503, 504):
                raise last_error from e
            print(f"[LLMプロンプト変換] {attempt_model} は{e.code}（混雑/一時障害）。次のモデルを試します")
        except urllib.error.URLError as e:
            raise RuntimeError(f"{api} API に接続できません: {e.reason}") from e
    if data is None:
        raise last_error

    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"{api} の応答形式が想定と違います: {str(data)[:500]}") from e
    text = (text or "").strip()
    if not text:
        raise RuntimeError(
            f"{api} が空の応答を返しました（フィルタで拒否された可能性があります）。"
            "モデルを変えるか、指示の表現を弱めてください。"
        )
    return text



def image_tensor_to_data_url(image, max_edge=768):
    """ComfyUI IMAGE テンソル [B,H,W,C] の先頭フレームを JPEG data URL にする。"""
    import base64
    import io

    import numpy as np
    from PIL import Image

    arr = image[0].detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image[0])
    arr = (np.clip(arr, 0.0, 1.0) * 255).astype("uint8")
    img = Image.fromarray(arr).convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class JapaneseLLMPrompt:
    """日本語の指示 → 英語プロンプト（LLM変換）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api": (["OpenRouter", "Gemini"], {"default": "OpenRouter"}),
                "model": (
                    "STRING",
                    {
                        "default": "google/gemma-4-31b-it:free",
                        "tooltip": "OpenRouterは末尾:freeが無料。既定は画像が読めるGemma 4（FL2VA用）。"
                        "画像なしなら z-ai/glm-5.3:free や openrouter/free も可。"
                        "Geminiの場合は gemini-2.5-flash-lite 等のモデル名。",
                    },
                ),
                "japanese": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "水着の女性がプールサイドでゆっくり脱ぐ、カメラ固定、BGMなし、10秒",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": DEFAULT_SYSTEM_PROMPT},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {"tooltip": "FL2VAの開始フレーム画像。つなぐとLLMが画像を見てプロンプトを書く（画像対応モデル必須）。"},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("英語プロンプト",)
    FUNCTION = "run"
    CATEGORY = "LLMプロンプト変換"

    def run(self, api, model, japanese, system_prompt, temperature, image=None):
        data_url = image_tensor_to_data_url(image) if image is not None else None
        text = convert_prompt(api, model, japanese, system_prompt, temperature, image_data_url=data_url)
        # プレビュー用にコンソールにも出す
        print(f"[LLMプロンプト変換] {api} / {model}\n{text}")
        return {"ui": {"text": [text]}, "result": (text,)}

    @classmethod
    def IS_CHANGED(cls, api, model, japanese, system_prompt, temperature, image=None):
        # 同じ指示でも毎回変換し直す（LLM応答は毎回変わるためキャッシュしない）
        return float("nan")


NODE_CLASS_MAPPINGS = {"JapaneseLLMPrompt": JapaneseLLMPrompt}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JapaneseLLMPrompt": "日本語→英語プロンプト（LLM変換）"
}
H3_EMBED_LLM_NODE_PY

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
             '--disable-all-custom-nodes','--whitelist-custom-nodes','ComfyUI-H3-RefMods-Lab','ComfyUI-MiniMaxH3Mod','ComfyUI-LLM-Prompt-JP','--disable-auto-launch']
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
                        'H3RefModLabSave', 'H3RefModLabLoad', 'H3RefModLabTextEncode',
                        'MiniMaxH3RefModExtract', 'MiniMaxH3RefModFolderLoader',
                        'MiniMaxH3RefModsLoader', 'MiniMaxH3RefModApply', 'JapaneseLLMPrompt'}
            if required - set(info):
                raise RuntimeError('Missing RefMod nodes: '+', '.join(sorted(required - set(info))))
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

# FL2VA + LLM prompt conversion workflow (existing copy is preserved).
"$PYTHON" - "$H3_POD_DIR" <<'INSTALL_LLM_WORKFLOW'
import base64, gzip, sys
from pathlib import Path
dest = Path(sys.argv[1]) / 'ComfyUI/user/default/workflows'
dest.mkdir(parents=True, exist_ok=True)
path = dest / 'H3-beta5-FL2VA-LLM-Prompt.json'
data = gzip.decompress(base64.b64decode(
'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\nKit5pGOTuz74L+YiuRyfRQAA'
))
try:
    with path.open('xb') as f:
        f.write(data)
    print('Installed workflow:', path)
except FileExistsError:
    print('Keeping existing workflow:', path)
INSTALL_LLM_WORKFLOW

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
