# -*- coding: utf-8 -*-
"""
DSH Console · MOSS-Image 工作台
挂在 ComfyUI 的 PromptServer 路由上，访问 /dsh

节点签名来源：运行中服务的 /object_info 实测（非源码推测）
  UNETLoader           unet_name, weight_dtype        -> MODEL
  CLIPLoader           clip_name, type, device?        -> CLIP
  VAELoader            vae_name                        -> VAE
  LoraLoaderModelOnly  model, lora_name, strength      -> MODEL
  CLIPTextEncode       text, clip                      -> CONDITIONING
  KSampler             model, seed, steps, cfg, sampler_name, scheduler,
                       positive, negative, latent_image, denoise -> LATENT
  EmptyLatentImage     width, height, batch_size       -> LATENT
  VAEDecode            samples, vae                    -> IMAGE
  SaveImage            images, filename_prefix         -> IMAGE
"""

import asyncio
import json
import os
import queue
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from aiohttp import web

try:
    import server
except Exception:
    server = None

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path("/workspace")
OUT_DIR = WORKSPACE / "moss_out"
IMG_DIR = OUT_DIR / "img"
STATE_FILE = ROOT / "jobs.json"
MAX_JOBS = 200

for _d in (OUT_DIR, IMG_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

MODEL_EXTS = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".sft")


# ---------------------------------------------------------------- 基础

def _port():
    try:
        return int(server.PromptServer.instance.port)
    except Exception:
        return 8188


def _http_json(path, payload=None, timeout=60):
    url = "http://127.0.0.1:%d%s" % (_port(), path)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def folder_list(kind):
    """folder_paths 原生 + 直接扫盘兜底（防止缓存/白名单漏掉文件）。"""
    names = set()
    try:
        import folder_paths
        names.update(folder_paths.get_filename_list(kind) or [])
    except Exception:
        pass
    dirs = []
    try:
        import folder_paths
        dirs = list(folder_paths.get_folder_paths(kind) or [])
    except Exception:
        pass
    if not dirs:
        dirs = ["/root/ComfyUI/models/" + kind]
    for d in dirs:
        try:
            for f in os.listdir(d):
                if f.startswith(".") or f.startswith("put_"):
                    continue
                if not f.lower().endswith(MODEL_EXTS):
                    continue
                if os.path.isfile(os.path.join(d, f)):
                    names.add(f)
        except Exception:
            continue
    return sorted(names)


def input_dir():
    try:
        import folder_paths
        return Path(folder_paths.get_input_directory())
    except Exception:
        return Path("/root/ComfyUI/input")


def output_dir():
    try:
        import folder_paths
        return Path(folder_paths.get_output_directory())
    except Exception:
        return Path("/root/ComfyUI/output")


# ---------------------------------------------------------------- 参数

# 尺寸档：MOSS 是 16 对齐（DiT），这里都取 16 的倍数
TIERS = {
    "s":    (768, 768),
    "m":    (1024, 1024),
    "l":    (1328, 1328),
    "wide": (1440, 816),
    "tall": (816, 1440),
}

SAMPLERS = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "res_multistep"]
SCHEDULERS = ["normal", "simple", "beta", "karras", "exponential"]


def snap16(v):
    v = int(v)
    return max(256, (v // 16) * 16)


# ---------------------------------------------------------------- 工作流

def build_graph(spec):
    """MOSS-Image 文生图 / 图生图。

    4 步蒸馏 LoRA 是 Euler-native：必须 cfg=1.0、steps=4。
    """
    g = {}
    nid = [0]

    def add(cls, inputs):
        nid[0] += 1
        k = str(nid[0])
        g[k] = {"class_type": cls, "inputs": inputs}
        return k

    # 主模型
    unet = add("UNETLoader", {
        "unet_name": spec["unet"],
        "weight_dtype": spec.get("weight_dtype") or "default",
    })
    model_ref = [unet, 0]

    # 文本编码器
    clip = add("CLIPLoader", {
        "clip_name": spec["clip"],
        "type": spec.get("clip_type") or "moss_image",
        "device": "default",
    })

    # VAE
    vae = add("VAELoader", {"vae_name": spec["vae"]})

    # 4 步蒸馏 LoRA（可选）
    if spec.get("lora"):
        l = add("LoraLoaderModelOnly", {
            "model": model_ref,
            "lora_name": spec["lora"],
            "strength_model": float(spec.get("lora_strength", 1.0)),
        })
        model_ref = [l, 0]

    # 图生图 LoRA（可选）
    if spec.get("edit_lora"):
        e = add("LoraLoaderModelOnly", {
            "model": model_ref,
            "lora_name": spec["edit_lora"],
            "strength_model": float(spec.get("edit_strength", 1.0)),
        })
        model_ref = [e, 0]

    # 提示词
    pos = add("CLIPTextEncode", {"text": spec["prompt"], "clip": [clip, 0]})
    neg = add("CLIPTextEncode", {"text": spec.get("negative") or "", "clip": [clip, 0]})

    # latent：有参考图走 VAEEncode，否则空 latent
    w, h = spec["width"], spec["height"]
    batch = max(1, min(int(spec.get("batch_size") or 1), 8))
    if spec.get("init_image"):
        img = add("LoadImage", {"image": spec["init_image"]})
        # 按目标尺寸缩放
        scaled = add("ImageScale", {
            "image": [img, 0],
            "upscale_method": "lanczos",
            "width": w, "height": h, "crop": "center",
        })
        latent = add("VAEEncode", {"pixels": [scaled, 0], "vae": [vae, 0]})
        latent_ref = [latent, 0]
        if batch > 1:
            rep = add("RepeatLatentBatch", {"samples": latent_ref,
                                            "amount": batch})
            latent_ref = [rep, 0]
        denoise = float(spec.get("denoise", 0.75))
    else:
        # batch_size > 1：一次前向出 N 张
        # 文本编码只做一次，DiT 前向批量并行，比连续提交 N 个任务快得多
        el = add("EmptyLatentImage", {"width": w, "height": h,
                                      "batch_size": batch})
        latent_ref = [el, 0]
        denoise = 1.0

    # 采样
    ks = add("KSampler", {
        "model": model_ref,
        "seed": int(spec["seed"]),
        "steps": int(spec["steps"]),
        "cfg": float(spec.get("cfg", 1.0)),
        "sampler_name": spec.get("sampler") or "euler",
        "scheduler": spec.get("scheduler") or "normal",
        "positive": [pos, 0],
        "negative": [neg, 0],
        "latent_image": latent_ref,
        "denoise": denoise,
    })

    dec = add("VAEDecode", {"samples": [ks, 0], "vae": [vae, 0]})
    save = add("SaveImage", {
        "images": [dec, 0],
        "filename_prefix": spec.get("prefix") or "dsh/moss",
    })
    return g, save


# ---------------------------------------------------------------- 任务

_jobs, _order = {}, []
_jlock = threading.Lock()


def _load_state():
    global _jobs, _order
    try:
        d = json.loads(STATE_FILE.read_text("utf-8"))
        _jobs = d.get("jobs", {}) or {}
        _order = d.get("order", []) or []
        for j in _jobs.values():
            if j.get("status") in ("queued", "running"):
                j["status"] = "interrupted"
                j["error"] = "服务重启，任务中断"
    except Exception:
        _jobs, _order = {}, []


def _save_state():
    try:
        with _jlock:
            payload = {"jobs": _jobs, "order": _order[-MAX_JOBS:]}
        STATE_FILE.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    except Exception:
        pass


REFILL = ("tier", "custom_w", "custom_h", "steps", "seed", "cfg",
          "sampler", "scheduler", "unet", "clip", "vae", "lora",
          "lora_strength", "edit_lora", "edit_strength", "denoise", "init_image")


def _refill(spec, job):
    if not spec:
        return None
    out = {k: spec[k] for k in REFILL if k in spec and spec[k] not in (None, "")}
    out["prompt"] = spec.get("prompt") or ""
    out["negative"] = spec.get("negative") or ""
    return out


def _public(job):
    d = dict(job)
    d.pop("spec", None)
    d.pop("graph", None)
    return d


_load_state()


# ---------------------------------------------------------------- worker

_q = queue.Queue()
_won = {"v": False}
_wlock = threading.Lock()


def _ensure_worker():
    with _wlock:
        if _won["v"]:
            return
        _won["v"] = True
    threading.Thread(target=_worker, daemon=True).start()


def _worker():
    while True:
        jid = _q.get()
        try:
            _run(jid)
        except Exception:
            _finish(jid, "error", traceback.format_exc())
        finally:
            _q.task_done()
            _save_state()


def _finish(jid, status, error=None, outputs=None, elapsed=None):
    with _jlock:
        j = _jobs.get(jid)
        if not j:
            return
        j["status"] = status
        if error:
            j["error"] = error[-2000:]
        if outputs:
            j["outputs"] = outputs
        if elapsed is not None:
            j["elapsed"] = round(elapsed, 1)
        j["finished"] = time.time()


def _collect(pid, outputs):
    got, odir = [], output_dir()
    for _, node_out in (outputs or {}).items():
        if not isinstance(node_out, dict):
            continue
        for _, val in node_out.items():
            if not isinstance(val, list):
                continue
            for item in val:
                if not isinstance(item, dict) or "filename" not in item:
                    continue
                fn = item["filename"]
                sub = item.get("subfolder") or ""
                src = odir / sub / fn
                if not src.is_file():
                    continue
                ext = src.suffix.lower()
                if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                name = "%s_%s" % (pid[:8], fn)
                dst = IMG_DIR / name
                try:
                    dst.write_bytes(src.read_bytes())
                except Exception:
                    continue
                got.append({
                    "name": name,
                    "url": "/dsh/api/img/%s" % name,
                    "bytes": dst.stat().st_size,
                    "kind": ext.lstrip("."),
                    "origin_rel": str(Path(sub) / fn) if sub else fn,
                })
    return got


def _run(jid):
    with _jlock:
        j = _jobs.get(jid)
        if not j or j.get("status") == "cancelled":
            return
        j["status"] = "running"
        j["started"] = time.time()
        j["prompt_id"] = None
        spec = dict(j["spec"])

    t0 = time.time()
    try:
        graph, save_id = build_graph(spec)
    except Exception as e:
        _finish(jid, "error", "构图失败：%r" % (e,))
        return

    try:
        resp = _http_json("/prompt", {"prompt": graph, "client_id": "dsh-moss"}, timeout=120)
    except Exception as e:
        _finish(jid, "error", "提交失败：%s" % e)
        return

    pid = resp.get("prompt_id")
    with _jlock:
        if jid in _jobs:
            _jobs[jid]["prompt_id"] = pid
    if not pid:
        _finish(jid, "error", "提交被拒：%s" %
                json.dumps(resp, ensure_ascii=False)[:800])
        return

    deadline = time.time() + 1800
    while time.time() < deadline:
        with _jlock:
            if _jobs[jid].get("status") == "cancelled":
                try:
                    _http_json("/interrupt", {}, timeout=15)
                except Exception:
                    pass
                _finish(jid, "cancelled", elapsed=time.time() - t0)
                return
        try:
            hist = _http_json("/history/%s" % pid, timeout=30)
        except Exception:
            time.sleep(0.5)
            continue
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status") or {}
            if st.get("status_str") == "error":
                _finish(jid, "error",
                        json.dumps(st.get("messages") or [], ensure_ascii=False)[-1800:],
                        elapsed=time.time() - t0)
                return
            _finish(jid, "done", outputs=_collect(pid, entry.get("outputs") or {}),
                    elapsed=time.time() - t0)
            return
        time.sleep(0.5)

    _finish(jid, "error", "超时（30 分钟）", elapsed=time.time() - t0)


# ---------------------------------------------------------------- 路由

routes = web.RouteTableDef()


@routes.get("/dsh")
async def _page(request):
    f = ROOT / "ui.html"
    if not f.is_file():
        return web.Response(text="ui.html missing", status=500)
    return web.Response(text=f.read_text("utf-8"), content_type="text/html",
                        charset="utf-8")


@routes.get("/dsh/api/status")
async def _status(request):
    info = {"vram": {}, "ram": {}, "disk": {}, "queue": 0}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["vram"] = {"free": free, "total": total,
                            "name": torch.cuda.get_device_name(0)}
    except Exception as e:
        info["vram"] = {"error": str(e)}
    try:
        cur = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        mx = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        info["ram"] = {"used": cur, "total": None if mx == "max" else int(mx)}
    except Exception:
        pass
    try:
        import shutil as _sh
        for k, p in (("disk", "/workspace"), ("disk_root", "/root")):
            st = _sh.disk_usage(p)
            info[k] = {"used": st.used, "total": st.total, "free": st.free}
    except Exception:
        pass
    with _jlock:
        info["queue"] = sum(1 for j in _jobs.values()
                            if j.get("status") in ("queued", "running"))
    return web.json_response(info)


@routes.get("/dsh/api/options")
async def _options(request):
    unets = folder_list("diffusion_models") + folder_list("unet")
    clips = folder_list("text_encoders")
    vaes = folder_list("vae")
    loras = folder_list("loras")

    def pick(lst, prefers):
        for p in prefers:
            for x in lst:
                if p in x.lower():
                    return x
        return lst[0] if lst else ""

    # 自动判定 4 步 LoRA（文件名含 4step/4-step/v2.0）
    lora4 = pick(loras, ["4step", "4-step", "4step_v2", "moss_image_sft_4step"])
    edit_lora = pick(loras, ["edit", "moss_image_edit"])

    return web.json_response({
        "unet": sorted(set(unets)),
        "clip": sorted(set(clips)),
        "vae": sorted(set(vaes)),
        "lora": sorted(set(loras)),
        "defaults": {
            "unet": pick(unets, ["moss_image_sft_bf16", "moss_image", "moss"]),
            "clip": pick(clips, ["qwen3.5_9b_bf16", "qwen3.5_9b", "qwen"]),
            "vae": pick(vaes, ["flux2-vae", "vae"]),
            "lora": lora4,
            "edit_lora": edit_lora,
        },
        "tiers": {k: list(v) for k, v in TIERS.items()},
        "samplers": SAMPLERS,
        "schedulers": SCHEDULERS,
    })


@routes.post("/dsh/api/upload")
async def _upload(request):
    data = await request.post()
    f = data.get("file")
    if f is None or not getattr(f, "file", None):
        return web.json_response({"ok": False, "error": "no file"}, status=400)
    raw = f.file.read()
    name = str(data.get("name") or getattr(f, "filename", "up.png"))
    ext = Path(name).suffix.lower() or ".png"
    safe = "moss_%s%s" % (uuid.uuid4().hex[:12], ext)
    dst = input_dir() / safe
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    w = h = 0
    try:
        from PIL import Image
        with Image.open(dst) as im:
            w, h = im.size
    except Exception:
        pass
    return web.json_response({"ok": True, "name": safe, "width": w, "height": h,
                              "bytes": len(raw)})


@routes.post("/dsh/api/submit")
async def _submit(request):
    try:
        spec = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "bad json"}, status=400)

    if not (spec.get("prompt") or "").strip():
        return web.json_response({"ok": False, "error": "缺少提示词"}, status=400)

    unets = folder_list("diffusion_models") + folder_list("unet")
    clips = folder_list("text_encoders")
    vaes = folder_list("vae")

    if not (spec.get("unet") or "").strip():
        spec["unet"] = next((x for x in unets if "moss" in x.lower()), "")
        if not spec["unet"]:
            return web.json_response({"ok": False, "error": "没有 MOSS 主模型"}, status=400)
    if not (spec.get("clip") or "").strip():
        spec["clip"] = next((x for x in clips if "qwen" in x.lower()), "")
        if not spec["clip"]:
            return web.json_response({"ok": False, "error": "没有文本编码器"}, status=400)
    if not (spec.get("vae") or "").strip():
        spec["vae"] = next((x for x in vaes if "vae" in x.lower()), "")
        if not spec["vae"]:
            return web.json_response({"ok": False, "error": "没有 VAE"}, status=400)

    # 尺寸
    if spec.get("custom_w") and spec.get("custom_h"):
        w, h = snap16(spec["custom_w"]), snap16(spec["custom_h"])
    else:
        w, h = TIERS.get(spec.get("tier", "m"), TIERS["m"])
    spec["width"], spec["height"] = w, h

    spec["steps"] = max(1, min(int(spec.get("steps", 4)), 50))
    spec["seed"] = int(spec.get("seed") or 0)
    spec["batch_size"] = max(1, min(int(spec.get("batch_size") or 1), 8))

    # 图生图：校验图片存在
    if spec.get("init_image"):
        p = input_dir() / spec["init_image"]
        if not p.is_file():
            return web.json_response({"ok": False, "error": "参考图不存在"}, status=400)
        spec["denoise"] = float(spec.get("denoise") or 0.75)
    else:
        spec["init_image"] = ""
        spec["denoise"] = 1.0

    jid = uuid.uuid4().hex[:12]
    job = {
        "id": jid,
        "status": "queued",
        "created": time.time(),
        "prompt_preview": (spec.get("prompt") or "")[:120],
        "width": w, "height": h,
        "steps": spec["steps"], "seed": spec["seed"],
        "mode": "i2i" if spec["init_image"] else "t2i",
        "spec": spec,
    }
    with _jlock:
        _jobs[jid] = job
        _order.append(jid)
    _save_state()
    _q.put(jid)
    _ensure_worker()
    return web.json_response({"ok": True, "job": _public(job)})


@routes.get("/dsh/api/jobs")
async def _jobs_list(request):
    with _jlock:
        ids = list(reversed(_order))[:60]
        out = []
        for i in ids:
            j = _jobs.get(i)
            if j:
                d = _public(j)
                d["refill"] = _refill(j.get("spec"), j)
                out.append(d)
    return web.json_response({"jobs": out})


@routes.post("/dsh/api/jobs/{jid}/cancel")
async def _cancel(request):
    jid = request.match_info["jid"]
    with _jlock:
        j = _jobs.get(jid)
        if not j:
            return web.json_response({"ok": False, "error": "not found"}, status=404)
        if j.get("status") in ("queued", "running"):
            j["status"] = "cancelled"
    _save_state()
    return web.json_response({"ok": True})


@routes.post("/dsh/api/jobs/{jid}/delete")
async def _delete(request):
    jid = request.match_info["jid"]
    try:
        body = await request.json()
    except Exception:
        body = {}
    keep = bool(isinstance(body, dict) and body.get("keep_files"))

    with _jlock:
        job = dict(_jobs.get(jid) or {})
    removed = []
    if job and not keep:
        for o in (job.get("outputs") or []):
            nm = o.get("name")
            if nm:
                p = IMG_DIR / nm
                try:
                    if p.is_file():
                        p.unlink(); removed.append(str(p))
                except Exception:
                    pass
            rel = o.get("origin_rel")
            if rel:
                try:
                    src = (output_dir() / rel).resolve()
                    if output_dir().resolve() in src.parents and src.is_file():
                        src.unlink(); removed.append(str(src))
                except Exception:
                    pass

    with _jlock:
        _jobs.pop(jid, None)
        if jid in _order:
            _order.remove(jid)
    _save_state()
    return web.json_response({"ok": True, "removed": removed})


CTYPES = {".png": "image/png", ".jpg": "image/jpeg",
          ".jpeg": "image/jpeg", ".webp": "image/webp"}


@routes.get("/dsh/api/img/{name}")
async def _img(request):
    name = request.match_info["name"]
    if "/" in name or "\\" in name or ".." in name:
        return web.Response(status=400)
    f = IMG_DIR / name
    if not f.is_file():
        return web.Response(status=404)
    return web.Response(body=f.read_bytes(), status=200, headers={
        "Content-Type": CTYPES.get(f.suffix.lower(), "application/octet-stream"),
        "Content-Length": str(f.stat().st_size),
        "Cache-Control": "public, max-age=3600",
    })


@routes.get("/dsh/api/logs")
async def _logs(request):
    n = int(request.query.get("lines", 100))
    for p in (Path("/root/comfy.log"), WORKSPACE / "comfy.log"):
        if p.is_file():
            try:
                return web.json_response({
                    "ok": True, "path": str(p),
                    "lines": p.read_text("utf-8", errors="replace").splitlines()[-n:]})
            except Exception as e:
                return web.json_response({"ok": False, "error": str(e)})
    return web.json_response({"ok": False, "error": "找不到日志"})


# ---------------------------------------------------------------- 注册

_inst = {"v": False}


def _install(host_cls):
    if _inst["v"]:
        return True
    orig = getattr(host_cls, "add_routes", None)
    if orig is None or getattr(orig, "_dsh_wrapped", False):
        _inst["v"] = True
        return True

    def wrapped(self, *a, **kw):
        try:
            table = getattr(self, "routes", None)
            if table is not None:
                for rd in routes:
                    table.route(rd.method, rd.path)(rd.handler, **rd.kwargs)
                print("[DSH Console] 注入 %d 条路由" % len(list(routes)))
        except Exception as e:
            print("[DSH Console] 路由注入失败：%r" % (e,))
        return orig(self, *a, **kw)

    wrapped._dsh_wrapped = True
    host_cls.add_routes = wrapped
    _inst["v"] = True
    print("[DSH Console] MOSS 工作台已挂载，访问 /dsh")
    return True


if server is not None:
    try:
        _install(server.PromptServer)
    except Exception as e:
        print("[DSH Console] 安装失败：%r" % (e,))

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
