#!/usr/bin/env bash
# ============================================================================
# MOSS-Image 一键部署（AMD ROCm / gfx1100）
#
#   bash setup_moss.sh              # 完整安装
#   bash setup_moss.sh --models     # 只补模型
#   bash setup_moss.sh --check      # 只体检
#
# 存储：/workspace/moss-model 持久（19.68 GiB），主模型 9.47 GiB 放 /root
# 实测可行路径：tarball（git clone 在这台机器不通）
# ============================================================================
set -uo pipefail

MODE="full"
for a in "$@"; do
  case "$a" in
    --models) MODE="models" ;;
    --check)  MODE="check" ;;
  esac
done

PY=${PY:-/opt/venv/bin/python}
COMFY=${COMFY:-/root/ComfyUI}
PERSIST=${PERSIST:-/workspace/moss-model}
LOG=${LOG:-/root/comfy.log}
PORT=${PORT:-8188}

c_g(){ printf '\033[32m%s\033[0m\n' "$*"; }
c_y(){ printf '\033[33m%s\033[0m\n' "$*"; }
c_r(){ printf '\033[31m%s\033[0m\n' "$*"; }
ok(){  c_g   "  OK   $*"; }
no(){  c_y   "  --   $*"; }
ng(){  c_r   "  FAIL $*"; }
step(){ printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
die(){ printf '\n\033[31m[中止] %s\033[0m\n' "$*" >&2; exit 1; }

hc(){ curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
      "http://127.0.0.1:$PORT$1" 2>/dev/null || echo 000; }
pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1 && RUNNING=1 || RUNNING=0

# ============================================================================
step "0. 体检"
# ============================================================================
[ -x "$PY" ] || die "找不到 $PY"
$PY - <<'PYEOF' || die "torch/ROCm 不可用"
import sys
import torch
hip = getattr(torch.version, "hip", None)
if not torch.cuda.is_available() or not hip:
    print("  FAIL torch 认不到 ROCm GPU"); sys.exit(1)
p = torch.cuda.get_device_properties(0)
print("  OK   torch %s | rocm %s" % (torch.__version__, hip))
print("  OK   %s | %d MB | %s" % (p.name, p.total_memory//1024//1024,
                                  getattr(p,"gcnArchName","?")))
PYEOF

AVAIL=$(df -BG --output=avail /workspace 2>/dev/null | tail -1 | tr -dc '0-9')
AVAIL=${AVAIL:-0}

# 动态算「还需要多少」：总需求 - 已完整下载的部分
# 否则已经下过 18G 编码器的情况下，会被误判成空间不足
NEED_TOTAL=20720   # MiB，持久区 19.68 GiB
HAVE_MIB=0
check_have(){
  local f="$1" want="$2"
  if [ -f "$f" ]; then
    local got
    got=$(stat -Lc%s "$f" 2>/dev/null || echo 0)
    [ "$got" = "$want" ] && HAVE_MIB=$((HAVE_MIB + want/1048576))
  fi
}
check_have "$PERSIST/text_encoders/qwen3.5_9b_bf16.safetensors"        19306312328
check_have "$PERSIST/vae/flux2-vae.safetensors"                         336211292
check_have "$PERSIST/loras/moss_image_edit_lora_rank_64_bf16.safetensors" 297382216
check_have "$PERSIST/loras/moss_image_sft_4step_v2.0.safetensors"      1189176752

NEED_MIB=$(( (NEED_TOTAL - HAVE_MIB) < 0 ? 0 : NEED_TOTAL - HAVE_MIB ))
NEED_G=$(( NEED_MIB / 1024 + 1 ))   # 向上取整

if [ "$HAVE_MIB" -gt 0 ]; then
  echo "  /workspace 已下 $((HAVE_MIB/1024))G，还差 ${NEED_G}G，可用 ${AVAIL}G"
else
  echo "  /workspace 可用 ${AVAIL}G / 需要 ${NEED_G}G"
fi

if [ "$AVAIL" -lt "$NEED_G" ]; then
  ng "/workspace 空间不足"
  df -h /workspace | sed 's/^/     /'
  if [ "$MODE" != "check" ]; then
    cat <<'XEOF'

     两个选择：
     A) 清空后重下：rm -rf /workspace/*  （重新下 18G，慢）
     B) 只保留已有文件，把剩余模型放 /root（快，但重启会丢）
        设置环境变量再跑：
          PERSIST=/root/moss-model bash /root/setup_moss.sh --models

XEOF
    die "先处理空间"
  fi
fi
ok "空间检查通过"

if [ "$MODE" = "check" ]; then
  step "状态"
  [ "$RUNNING" = 1 ] && ok "ComfyUI 在跑 ($(hc /system_stats))" || no "ComfyUI 未运行"
  [ -f "$COMFY/main.py" ] && ok "ComfyUI 已装" || no "ComfyUI 未装"
  for f in "$PERSIST/text_encoders/qwen3.5_9b_bf16.safetensors" \
           "$PERSIST/vae/flux2-vae.safetensors" \
           "$PERSIST/loras/moss_image_sft_4step_v2.0.safetensors" \
           "$COMFY/models/diffusion_models/moss_image_sft_bf16.safetensors"; do
    [ -e "$f" ] && ok "$(basename "$f")" || no "$(basename "$f") 缺失"
  done
  exit 0
fi

# ============================================================================
if [ "$MODE" = "full" ]; then
step "1. 装 ComfyUI（tarball，git 不通）"
# ============================================================================
if [ -f "$COMFY/main.py" ]; then
  ok "已存在 $COMFY"
else
  rm -rf "$COMFY" /tmp/cu.tgz /tmp/ComfyUI-master
  got=0
  for u in \
    "https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/refs/heads/master" \
    "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz" \
    "https://ghproxy.net/https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz"
  do
    c_y "  下载 $u"
    if curl -fL --max-time 600 -o /tmp/cu.tgz "$u" 2>&1 | tail -1; then
      if tar xzf /tmp/cu.tgz -C /tmp 2>/dev/null && [ -d /tmp/ComfyUI-master ]; then
        mv /tmp/ComfyUI-master "$COMFY" && [ -f "$COMFY/main.py" ] && { got=1; break; }
      fi
    fi
  done
  rm -f /tmp/cu.tgz
  [ "$got" = 1 ] || die "ComfyUI 下载失败"
  ok "ComfyUI 就绪（无 .git）"
fi

step "2. 依赖"
c_y "  requirements.txt"
$PY -m pip install -q -r "$COMFY/requirements.txt" 2>&1 | tail -3
$PY -m pip install -q "huggingface-hub<2.0" 2>&1 | tail -2
$PY -c "import transformers, huggingface_hub;print('  OK   transformers',transformers.__version__,'| hub',huggingface_hub.__version__)" \
  || die "transformers 导入失败"

step "3. 启动脚本"
cat > "$COMFY/start.sh" <<'XEOF'
#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1 && { echo "已在运行"; exit 0; }
exec /opt/venv/bin/python -u main.py --listen 0.0.0.0 --port 8188 \
  --disable-pinned-memory --disable-async-offload --reserve-vram 1 "$@"
XEOF
chmod +x "$COMFY/start.sh"
ok "$COMFY/start.sh"
fi

# ============================================================================
step "4. 目录与软链"
# ============================================================================
mkdir -p "$PERSIST"/{text_encoders,vae,loras}
mkdir -p "$COMFY/models"/{diffusion_models,text_encoders,vae,loras}

link_dir(){
  local name="$1" tgt="$PERSIST/$1" cur="$COMFY/models/$1"
  mkdir -p "$tgt"
  if [ -L "$cur" ] && [ "$(readlink "$cur")" = "$tgt" ]; then ok "$name 已链"; return 0; fi
  if [ -L "$cur" ]; then rm -f "$cur"
  elif [ -d "$cur" ]; then
    find "$cur" -maxdepth 1 -type f \
      \( -name "*.safetensors" -o -name "*.gguf" -o -name "*.pt" \) \
      -exec mv -n {} "$tgt/" \; 2>/dev/null
    left=$(find "$cur" -maxdepth 1 -type f -size +1M 2>/dev/null | wc -l)
    [ "$left" -gt 0 ] && { ng "$name 有 $left 个大文件未迁移"; return 1; }
    rm -rf "$cur"
  fi
  [ -e "$cur" ] && rm -rf "$cur"
  ln -s "$tgt" "$cur"
  [ -L "$cur" ] || { ng "$name 建链失败"; return 1; }
  ok "$name -> $tgt"
}

for d in text_encoders vae loras; do link_dir "$d" || die "$d 失败"; done

# ============================================================================
step "5. 下载模型"
# ============================================================================
$PY -u - "$PERSIST" "$COMFY/models" <<'PYEOF'
import os, sys, time, threading
os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
from huggingface_hub import hf_hub_download

P, M = sys.argv[1], sys.argv[2]
JOBS = [
 ("Comfy-Org/MOSS-Image","text_encoders/qwen3.5_9b_bf16.safetensors",
  P+"/text_encoders",19306312328,"文本编码器"),
 ("Comfy-Org/MOSS-Image","vae/flux2-vae.safetensors",
  P+"/vae",336211292,"VAE"),
 ("Comfy-Org/MOSS-Image","loras/moss_image_edit_lora_rank_64_bf16.safetensors",
  P+"/loras",297382216,"图生图LoRA"),
 ("akhaliq/MOSS-Image-SFT-4-steps","moss_image_sft_4step_v2.0.safetensors",
  P+"/loras",1189176752,"4步LoRA"),
 ("Comfy-Org/MOSS-Image","diffusion_models/moss_image_sft_bf16.safetensors",
  M+"/diffusion_models",10164655808,"主模型"),
]

def human(n):
    for u in ("B","KB","MB","GB"):
        if n<1024: return "%.1f %s"%(n,u)
        n/=1024
    return "%.1f TB"%n

tot=0; okn=0
for i,(repo,remote,d,want,label) in enumerate(JOBS,1):
    os.makedirs(d,exist_ok=True)
    dst=os.path.join(d,os.path.basename(remote))
    print("\n[%d/%d] %-10s %.2f GiB"%(i,len(JOBS),label,want/2**30),flush=True)
    if os.path.exists(dst) and os.path.getsize(dst)==want:
        print("   已完整"); tot+=want; okn+=1; continue
    if os.path.exists(dst): os.remove(dst)
    stop=[False]
    def watch():
        while not stop[0]:
            try: sz=os.path.getsize(dst) if os.path.exists(dst) else 0
            except OSError: sz=0
            pct=sz/want*100 if want else 0
            f=int(28*pct/100)
            sys.stdout.write("\r   %s %5.1f%% %s/%s   "%("█"*f+"░"*(28-f),pct,human(sz),human(want)))
            sys.stdout.flush(); time.sleep(1)
    t=threading.Thread(target=watch,daemon=True); t.start()
    try:
        p=hf_hub_download(repo,remote,local_dir=d)
        if os.path.abspath(p)!=os.path.abspath(dst): os.replace(p,dst)
        stop[0]=True; t.join(timeout=2)
        got=os.path.getsize(dst)
        print("\r   %-60s ✅ %s"%("",human(got)))
        if got==want: tot+=got; okn+=1
    except Exception as e:
        stop[0]=True; t.join(timeout=2)
        print("\r   %-60s ❌ %r"%("",e))

print("\n%d/%d 个文件，%.2f GiB"%(okn,len(JOBS),tot/2**30))
PYEOF

# ============================================================================
step "6. 装工作台"
# ============================================================================
# 工作台源码随脚本走：脚本所在目录里有 dsh_console_moss/ 就拷进去，
# 没有就跳过（核心流程不受影响）
WORKSRC=""
for cand in "$(dirname "$0")/dsh_console_moss" \
            "/workspace/dsh_console_moss" \
            "/root/dsh_console_moss"; do
  [ -f "$cand/__init__.py" ] && { WORKSRC="$cand"; break; }
done

if [ -n "$WORKSRC" ]; then
  ok "找到工作台源码: $WORKSRC"
  # 复制到持久盘（不放 /root，重启不丢）
  PERSIST_CONSOLE=/workspace/dsh_console_moss
  mkdir -p "$PERSIST_CONSOLE"
  cp -f "$WORKSRC/__init__.py" "$PERSIST_CONSOLE/" 2>/dev/null
  cp -f "$WORKSRC/ui.html"     "$PERSIST_CONSOLE/" 2>/dev/null
  [ -f "$WORKSRC/README.md" ] && cp -f "$WORKSRC/README.md" "$PERSIST_CONSOLE/" 2>/dev/null

  # 软链进 custom_nodes
  mkdir -p "$COMFY/custom_nodes"
  rm -rf "$COMFY/custom_nodes/dsh_console_moss"
  ln -s "$PERSIST_CONSOLE" "$COMFY/custom_nodes/dsh_console_moss"
  rm -rf "$PERSIST_CONSOLE/__pycache__" \
         "$COMFY/custom_nodes/dsh_console_moss/__pycache__" 2>/dev/null

  if [ -f "$PERSIST_CONSOLE/__init__.py" ] && [ -f "$PERSIST_CONSOLE/ui.html" ]; then
    ok "工作台已挂载 → $PERSIST_CONSOLE"
  else
    ng "工作台文件不全（缺 __init__.py 或 ui.html）"
  fi
else
  no "没找到 dsh_console_moss/，跳过工作台"
  echo "    把 dsh_console_moss 目录放到脚本同层，或在 /workspace 下"
fi

# ============================================================================
step "7. 启动验证"
# ============================================================================
[ "$RUNNING" = 1 ] && { pkill -f "main.py" 2>/dev/null; sleep 3; }
rm -rf "$COMFY"/custom_nodes/*/__pycache__ "$COMFY"/__pycache__ 2>/dev/null

cd "$COMFY"
nohup ./start.sh >> "$LOG" 2>&1 &
for i in $(seq 1 180); do [ "$(hc /system_stats)" = "200" ] && break; sleep 1; done

if [ "$(hc /system_stats)" = "200" ]; then
  ok "服务就绪"
else
  ng "未就绪"; tail -25 "$LOG" | sed 's/^/     /'; die "启动失败"
fi

$PY - "$PORT" <<'PYEOF'
import json,sys,urllib.request
oi=json.load(urllib.request.urlopen("http://127.0.0.1:%s/object_info"%sys.argv[1],timeout=30))
print("  节点数:",len(oi))
miss=[n for n in ["UNETLoader","CLIPLoader","VAELoader","LoraLoaderModelOnly",
                  "KSampler","SaveImage","ImageScale","VAEEncode"] if n not in oi]
print("  "+("OK   核心节点齐全" if not miss else "FAIL 缺: "+",".join(miss)))
PYEOF

grep -E "Total VRAM|ComfyUI version|DSH Console" "$LOG" | tail -4 | sed 's/^/  /'

# ============================================================================
step "8. 隧道"
# ============================================================================
TUNNEL=${TUNNEL_BIN:-/root/.local/bin/rc-tunnel}
export PATH="/root/.local/bin:$PATH"
URL=""

if [ ! -x "$TUNNEL" ]; then
  no "rc-tunnel 不存在，跳过"
  [ -f /var/run/secrets/frp-self-service/install ] && {
    c_y "  尝试安装"
    sh /var/run/secrets/frp-self-service/install 2>&1 | tail -2
    hash -r 2>/dev/null || true
  }
fi

if [ -x "$TUNNEL" ]; then
  c_y "  停旧隧道"
  timeout 30 "$TUNNEL" stop >/dev/null 2>&1 || true
  sleep 2

  c_y "  建新隧道"
  for i in 1 2 3; do
    timeout 90 "$TUNNEL" expose --port "$PORT" >/dev/null 2>&1 || true
    sleep 4
    URL=$(timeout 25 "$TUNNEL" status 2>/dev/null | grep -oE 'https://[^ ]+' | head -1)
    [ -n "$URL" ] && break
    c_y "    第 $i 次没拿到域名，等 8 秒"
    sleep 8
  done

  if [ -n "$URL" ]; then
    ok "隧道就绪"
  else
    ng "隧道未拿到域名（服务本身没问题，可稍后手动起）"
  fi
else
  no "无隧道工具"
fi

# ============================================================================
step "完成"
# ============================================================================
echo
for f in "$PERSIST/text_encoders/qwen3.5_9b_bf16.safetensors" \
         "$PERSIST/vae/flux2-vae.safetensors" \
         "$PERSIST/loras/moss_image_edit_lora_rank_64_bf16.safetensors" \
         "$PERSIST/loras/moss_image_sft_4step_v2.0.safetensors" \
         "$COMFY/models/diffusion_models/moss_image_sft_bf16.safetensors"; do
  [ -e "$f" ] && printf '  %8.2f GiB  %s\n' \
    "$(awk -v b=$(stat -Lc%s "$f") 'BEGIN{print b/1073741824}')" "$(basename "$f")" \
    || printf '  缺失       %s\n' "$(basename "$f")"
done
echo
df -h /workspace /root 2>/dev/null | sed 's/^/  /'

if [ -n "$URL" ]; then
  echo
  c_g "  ┌────────────────────────────────────────────────┐"
  c_g "  │  ComfyUI : $URL"
  c_g "  │  工作台  : $URL/dsh"
  c_g "  └────────────────────────────────────────────────┘"
else
  echo
  echo "  隧道没起来，手动："
  echo "    export PATH=\"/root/.local/bin:\$PATH\""
  echo "    rc-tunnel expose --port $PORT && rc-tunnel status"
fi

cat <<'USAGE'

工作流参数（手动搭时用）：
  UNETLoader           moss_image_sft_bf16.safetensors
  CLIPLoader           qwen3.5_9b_bf16.safetensors  type=moss_image
  VAELoader            flux2-vae.safetensors
  LoraLoaderModelOnly  moss_image_sft_4step_v2.0.safetensors  (1.0)
  KSampler             steps=4  cfg=1.0  sampler=euler
  EmptyLatentImage     1024x1024

图生图再加 LoraLoaderModelOnly: moss_image_edit_lora_rank_64_bf16.safetensors
USAGE
