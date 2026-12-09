#!/usr/bin/env bash
# ============================================================================
# start.sh — 启动 ComfyUI + 开隧道 + 打印访问地址
#
#   ./start.sh              启动（已在跑则只开隧道）
#   ./start.sh --no-tunnel  只启动，不开隧道
#   ./start.sh --stop       停止
#   ./start.sh --status     看状态
#
# 部署脚本会生成 /root/ComfyUI/start.sh（纯启动）。这个文件多一层：加隧道。
# ============================================================================
set -uo pipefail

COMFY=${COMFY:-/root/ComfyUI}
PY=${PY:-/opt/venv/bin/python}
LOG=${LOG:-/root/comfy.log}
PORT=${PORT:-8188}
TUNNEL=${TUNNEL_BIN:-/root/.local/bin/rc-tunnel}

export PATH="/root/.local/bin:$PATH"

c_g(){ printf '\033[32m%s\033[0m\n' "$*"; }
c_y(){ printf '\033[33m%s\033[0m\n' "$*"; }
c_r(){ printf '\033[31m%s\033[0m\n' "$*"; }
ok(){  c_g "  OK   $*"; }
ng(){  c_r "  FAIL $*"; }
step(){ printf '\n\033[36m== %s ==\033[0m\n' "$*"; }

DO_TUNNEL=1
case "${1:-}" in
  --no-tunnel) DO_TUNNEL=0 ;;
  --stop)
    step "停止"
    if pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1; then
      pkill -f 'venv/bin/python.*main\.py' 2>/dev/null
      sleep 3
      pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1 && {
        pkill -9 -f 'venv/bin/python.*main\.py' 2>/dev/null; sleep 1; }
      ok "已停止"
    else
      c_y "  本来就没在跑"
    fi
    exit 0
    ;;
  --status)
    step "状态"
    if pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1; then
      ok "ComfyUI 在跑"
      curl -s -o /dev/null -w "  system_stats = %{http_code}\n" \
        --max-time 5 "http://127.0.0.1:$PORT/system_stats" || true
    else
      c_y "  ComfyUI 未运行"
    fi
    if [ -x "$TUNNEL" ]; then
      step "隧道"
      timeout 20 "$TUNNEL" status 2>&1 | sed 's/^/  /'
    fi
    exit 0
    ;;
esac

hc(){ curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
      "http://127.0.0.1:$PORT$1" 2>/dev/null || echo 000; }

# ---------------------------------------------------------------- 启动
step "ComfyUI"
if [ "$(hc /system_stats)" = "200" ]; then
  ok "已在运行（:$PORT）"
else
  if pgrep -f 'venv/bin/python.*main\.py' >/dev/null 2>&1; then
    c_y "  进程在但端口不通，重启"
    pkill -f 'venv/bin/python.*main\.py' 2>/dev/null
    sleep 3
  fi

  [ -f "$COMFY/main.py" ] || {
    ng "ComfyUI 未安装：$COMFY/main.py 不存在"
    echo "     先跑部署：bash setup_moss.sh"
    exit 1
  }

  rm -rf "$COMFY"/custom_nodes/*/__pycache__ "$COMFY"/__pycache__ 2>/dev/null
  cd "$COMFY" || exit 1

  nohup "$PY" -u main.py \
    --listen 0.0.0.0 --port "$PORT" \
    --disable-pinned-memory \
    --disable-async-offload \
    --reserve-vram 1 >> "$LOG" 2>&1 &
  echo $! > /root/comfy.pid
  c_y "  PID $(cat /root/comfy.pid)，等待就绪..."

  for i in $(seq 1 180); do
    [ "$(hc /system_stats)" = "200" ] && break
    sleep 1
  done

  if [ "$(hc /system_stats)" != "200" ]; then
    ng "180 秒未就绪"
    tail -25 "$LOG" 2>/dev/null | sed 's/^/     /'
    exit 1
  fi
  ok "就绪（:$PORT）"
fi

grep -E "Total VRAM|ComfyUI version" "$LOG" 2>/dev/null | tail -2 | sed 's/^/  /'

# ---------------------------------------------------------------- 隧道
URL=""
if [ "$DO_TUNNEL" = 1 ]; then
  step "隧道"
  if [ ! -x "$TUNNEL" ]; then
    if [ -f /var/run/secrets/frp-self-service/install ]; then
      c_y "  尝试安装 rc-tunnel"
      sh /var/run/secrets/frp-self-service/install 2>&1 | tail -2
      hash -r 2>/dev/null || true
    fi
  fi

  if [ -x "$TUNNEL" ]; then
    timeout 30 "$TUNNEL" stop >/dev/null 2>&1 || true
    sleep 2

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
      ng "隧道未拿到域名（服务本身正常，可稍后手动起）"
      timeout 20 "$TUNNEL" status 2>&1 | sed 's/^/     /'
    fi
  else
    c_y "  rc-tunnel 不可用，跳过"
  fi
fi

# ---------------------------------------------------------------- 结果
if [ -n "$URL" ]; then
  echo
  c_g "  ┌────────────────────────────────────────────────┐"
  c_g "  │  ComfyUI : $URL"
  c_g "  │  工作台  : $URL/dsh"
  c_g "  └────────────────────────────────────────────────┘"
else
  echo
  echo "  ComfyUI 本地地址: http://127.0.0.1:$PORT"
  echo "  开隧道: export PATH=\"/root/.local/bin:\$PATH\" && rc-tunnel expose --port $PORT"
fi
echo
