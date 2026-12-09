# MOSS-Image 在 AMD ROCm 上的部署包

MOSS-Image（5B 单流 DiT + Qwen3.5-9B 文本编码器 + FLUX.2 VAE）在 **AMD Radeon PRO W7900D 48GB / gfx1100** 上的完整部署方案，附 Web 工作台。

---

## 快速开始

```bash
git clone https://github.com/chenjingbai/moss-amd.git /workspace/moss
cd /workspace/moss
chmod +x *.sh

# 一键部署（自动判断磁盘，25G 盘会走分流模式）
nohup bash setup_moss.sh > /workspace/deploy.log 2>&1 &
tail -f /workspace/deploy.log
```

部署完成后：

```bash
/workspace/moss/start.sh          # 启动 ComfyUI + 开隧道
# 浏览器打开 https://<域名>/dsh
```

脚本会自动处理工作台路径：从仓库目录找到 `dsh_console_moss/`，链到 `/workspace/dsh_console_moss`，再挂进 ComfyUI 的 `custom_nodes`。**不需要手动建目录或软链。**

### 部署流程共九步

体检 → ComfyUI → 依赖 → 启动脚本 → 目录软链 → 下载模型 → 装工作台 → 启动自检 → 开隧道。任何一步失败都会明确报出原因。

### 常用参数

```bash
bash setup_moss.sh --check      # 只体检，不动任何东西
bash setup_moss.sh --models     # 只补模型，跳过 ComfyUI 安装
```

### 环境要求

| 组件 | 要求 |
|---|---|
| GPU | AMD gfx1100（RDNA3），建议 48 GB |
| ROCm | 7.x |
| PyTorch | ROCm wheel（`+rocm7.x` 后缀） |
| ComfyUI | 0.46+ |
| 磁盘 | `/workspace` 21 GB（持久）+ `/root` 11 GB（临时） |

实测环境：

```
GPU       AMD Radeon PRO W7900D  49136 MB  gfx1100
ROCm      7.14
PyTorch   2.12.0+rocm7.14.1
ComfyUI   0.46+
Python    3.10.12
```

> 所有字节数、耗时、节点签名都来自实机实测。

---

## 关键结论（先说结果）

### 1. 4 步蒸馏 LoRA 必须用 v2.0 版本

`akhaliq/MOSS-Image-SFT-4-steps` 的 `moss_image_sft_4step_v2.0.safetensors`（1.11 GiB）。

模型卡原文：

> 🆕 **v2.0 (2026-10-18) — major update, usage changed.** The model is now
> **Euler-native**: a single `lora.safetensors` that runs on the **stock
> flow-matching Euler sampler** (any LoRA loader, 4 steps, CFG 1) — the custom
> data-space sampler and the `time_embedding.safetensors` / `dataspace.safetensors`
> files are **no longer needed and were removed from the repo root**.

所以：

- 不需要自定义 pipeline
- 不需要额外的 `time_embedding.safetensors`
- 直接丢进 `LoraLoaderModelOnly` 即可

### 2. 必须 `cfg=1.0` + `steps=4` + `euler`


v2.0 是 Euler-native，训练时锚定 t = 1000/910/717/24。改步数或 CFG 会偏离训练轨迹。

### 3. 架构决定了显存分配

| 部件 | 参数量 | bf16 大小 |
|---|---:|---:|
| 主模型 DiT | 5B | 9.47 GiB |
| **文本编码器** | **9B** | **17.98 GiB** |
| VAE | — | 0.31 GiB |

**文本编码器比主模型大 2 倍。** 48 GB 显存装 bf16 完全没有压力，不需要量化。

### 4. 图片模型不要关 dynamic vram

ComfyUI 启动参数和视频模型**相反**：

| 模型类型 | `--disable-dynamic-vram` | 原因 |
|---|---|---|
| 视频（LTX 等） | ✅ 需要 | 长序列激活大，动态调度会卡死 |
| **图片（MOSS 等）** | ❌ **不要** | 激活量小，动态调度纯赚 |

---

## 模型文件清单

| 文件 | 字节数 | GiB | 来源 | 落地目录 |
|---|---:|---:|---|---|
| `moss_image_sft_bf16.safetensors` | 10,164,655,808 | 9.47 | `Comfy-Org/MOSS-Image` | `models/diffusion_models/` |
| `qwen3.5_9b_bf16.safetensors` | 19,306,312,328 | 17.98 | 同上 | `models/text_encoders/` |
| `flux2-vae.safetensors` | 336,211,292 | 0.31 | 同上 | `models/vae/` |
| `moss_image_edit_lora_rank_64_bf16.safetensors` | 297,382,216 | 0.28 | 同上 | `models/loras/` |
| `moss_image_sft_4step_v2.0.safetensors` | 1,189,176,752 | 1.11 | `akhaliq/MOSS-Image-SFT-4-steps` | `models/loras/` |

合计 **31.29 GB / 29.15 GiB**。

**字节数用于校验下载完整性。** 不要用 `[ -s file ]` 判断——半截文件也能通过。

### 可选：更小的文本编码器

如果显存或磁盘紧张，可以换量化版（都在 `Comfy-Org/MOSS-Image`）：

```
text_encoders/qwen3.5_9b_w4a8_gptq.safetensors      6.84 GiB   ← 最省
text_encoders/qwen3.5_9b_int8_convrot.safetensors   9.08 GiB   ← AMD 有加速
text_encoders/qwen3.5_9b_bf16.safetensors           17.98 GiB  ← 默认
```

⚠️ `w4a8` 和 `int8_convrot` 在 ROCm 上的实际表现未在本项目验证。48 GB 显存建议直接用 bf16。

---

## 存储分配

AMD Radeon Cloud 的 `/workspace` 是 25 GiB NFS（持久），`/root` 是 overlay（临时）。

29.15 GiB 装不进 25 GiB，必须分离。

### 推荐方案

| 位置 | 内容 | 大小 | 重启后 |
|---|---|---:|---|
| `/workspace/moss-model/` | 文本编码器 | 17.98 | 保留 |
| | VAE | 0.31 | |
| | 图生图 LoRA | 0.28 | |
| | 4步 LoRA | 1.11 | |
| **小计** | | **19.68 GiB** | |
| `/root/ComfyUI/models/diffusion_models/` | 主模型 | 9.47 | 重下（约 3 分钟 @49MB/s） |

**为什么把编码器放持久**：它是最大的文件，重下最慢。主模型虽大但下载快。

### 软链

```bash
mkdir -p /workspace/moss-model/{text_encoders,vae,loras}

for d in text_encoders vae loras; do
  rm -rf /root/ComfyUI/models/$d
  ln -s /workspace/moss-model/$d /root/ComfyUI/models/$d
done
```

`folder_paths` 扫描软链目录和真实目录无差别。

---

## 脚本做了什么

九步，每步都能重复跑（幂等）：

1. **体检**：torch/ROCm/磁盘。空间检查会动态扣掉已下载完的文件，避免「已下 18 GB 还报空间不足」
2. **装 ComfyUI**：tarball 三源回退（`codeload` → `github` → `ghproxy`），git 不通时可用
3. **装依赖**：`requirements.txt` + **固定 `huggingface-hub<2.0`**（2.x 与 transformers 冲突）
4. **生成启动脚本**：`/root/ComfyUI/start.sh`
5. **建持久目录 + 软链**：`text_encoders` / `vae` / `loras` 指向 `/workspace/moss-model`
6. **下载模型**：带进度条（秒级刷新，显示已下/总量/速度）+ 字节数校验
7. **装工作台**：拷到 `/workspace/dsh_console_moss` 再软链进 `custom_nodes`
8. **启动验证**：等 `http=200`，检查核心节点齐全，扫日志里的已知错误
9. **开隧道**：停旧建新，3 次重试，直接打印访问地址

---

## 启动

```bash
bash /root/ComfyUI/start.sh
```

等价于：

```bash
python main.py \
  --listen 0.0.0.0 --port 8188 \
  --disable-pinned-memory \
  --disable-async-offload \
  --reserve-vram 1
```

**注意没有 `--disable-dynamic-vram`** —— 见上方「关键结论 4」。

---

## 工作流参数

```
UNETLoader            moss_image_sft_bf16.safetensors
CLIPLoader            qwen3.5_9b_bf16.safetensors    type=moss_image
VAELoader             flux2-vae.safetensors
LoraLoaderModelOnly   moss_image_sft_4step_v2.0.safetensors   strength 1.0
CLIPTextEncode        正向 + 负向
EmptyLatentImage      1024×1024  batch_size=1
KSampler              steps=4  cfg=1.0  sampler=euler  scheduler=normal
VAEDecode → SaveImage
```

图生图再加一个 `LoraLoaderModelOnly`：

```
moss_image_edit_lora_rank_64_bf16.safetensors
```

latent 走 `LoadImage → ImageScale → VAEEncode`，`denoise` 控制重绘强度（推荐 0.3~0.75）。

### 尺寸

MOSS 是 16 对齐（`EmptyLatentImage.width/height` 应为 16 的倍数）。

| 档位 | 分辨率 |
|---|---|
| 小 | 768×768 |
| **中** | **1024×1024**（训练分辨率） |
| 大 | 1328×1328 |
| 横 | 1440×816 |
| 竖 | 816×1440 |

---

## 工作台

`dsh_console_moss/` 挂在 ComfyUI 的 `/dsh` 路由上，不占新端口。

### 安装

```bash
mkdir -p /root/ComfyUI/custom_nodes
ln -s /workspace/dsh_console_moss /root/ComfyUI/custom_nodes/dsh_console_moss
# 重启 ComfyUI
```

启动日志：

```
[DSH Console] MOSS 工作台已挂载，访问 /dsh
[DSH Console] 注入 11 条路由
```

### 功能

| 功能 | 说明 |
|---|---|
| 文生图 / 图生图 | 图生图带参考图上传 + 重绘强度滑条 |
| 批量生成 | `batch_size` 一次前向出 N 张，不是循环提交 |
| 尺寸档 + 自定义 | 16 对齐自动吸附 |
| 步数快捷 | 2/3/4/8 一键切换 |
| 4步 LoRA 自动识别 | 按文件名匹配 `4step` / `4-step` |
| 任务列表 | DOM 复用 + 内容签名，不重建已出图 |
| 参数回填 | 从历史任务一键恢复 |

### 批量生成的意义

「数量」填 N 时走 `EmptyLatentImage.batch_size = N`，不是提交 N 个独立任务：

| 方式 | 文本编码 | 模型切换 | DiT 前向 |
|---|---|---|---|
| 循环提交 4 次 | 4 次 | 4 次 | 4 次串行 |
| **batch_size=4** | **1 次** | **1 次** | **1 次批量** |

中间两步全是浪费。图生图用 `RepeatLatentBatch` 复制 latent。

---

## 故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| `ImportError: huggingface-hub>=1.5.0,<2.0` | hub 版本太新 | `pip install "huggingface-hub<2.0"` |
| `type not in list` | `CLIPLoader.type` 值不对 | 见下方 |
| 4 步出图糊 | 没用 4 步 LoRA | 检查 `lora` 是否加载 |
| 图生图不像 | MOSS 无 ID 保持能力 | 见「已知限制」 |
| 显存不足 | batch 太大或分辨率过高 | 降 batch 或换量化编码器 |

### `CLIPLoader.type` 的值

MOSS-Image 需要特定的 `type`。如果报 `value not in list`，查实际可选值：

```bash
/opt/venv/bin/python -c "
import json,urllib.request
oi=json.load(urllib.request.urlopen('http://127.0.0.1:8188/object_info/CLIPLoader'))
t=oi['CLIPLoader']['input']['required']['type'][0]
print([x for x in t if 'moss' in x.lower()] or t)
"
```

---

## 已知限制

### 图生图不做 ID 保持

MOSS-Image 的图生图本质是**重绘**：

```
参考图 → VAEEncode → KSampler(denoise) → 出图
```

`VAEEncode` 只把图压成 latent，**不保留人脸身份**。`denoise=0.75` 意味着 75% 内容依赖 prompt 重新生成。

**提步数到 20 也不会更像** —— 模型从一开始就没拿到"这个人是谁"的信息。

真正解决需要：

| 方案 | 类型 | 备注 |
|---|---|---|
| 角色 LoRA | 训练注入 | 需要 20-30 张该人照片，训练工具多为 CUDA |
| Qwen-Image-Edit-2511 | 原生多图参考 | 19 GiB int8，不需要训练 |
| FLUX.2 Klein | multi-reference editing | 4B，Apache-2.0 |

### 社区可用的 MOSS LoRA

| 仓库 | 用途 |
|---|---|
| `thedeoxen/MOSS-Image-pose-control-lora` | 姿态控制 |
| `thedeoxen/MOSS-Image-depth-control-lora` | 深度控制 |
| `bag3labo/moss-image-edit-charref-v2` | 角色参考（**仅二次元**） |
| `bag3labo/moss-image-ungpt` | 去除 GPT 塑料感 |

### 其他

- 两阶段放大未接入
- 大图（>1536²）未测试
- `batch_size > 4` 的显存峰值未测

---

## 文件说明

```
moss/
├── README.md                    本文件
├── setup_moss.sh                一键部署（九步）
└── dsh_console_moss/
    ├── __init__.py              Web 工作台后端（挂 /dsh）
    └── ui.html                  前端
```

---

## 参考

- [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)（ComfyUI 打包版）
- [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)（原始权重）
- [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps)（4 步蒸馏 LoRA）
- [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)（8 步 DMD 版）
- [ComfyUI 官方 MOSS-Image 教程](https://docs.comfy.org/tutorials/image/moss-image/moss-image)

## 许可

脚本与文档 MIT。模型权重 Apache-2.0，商用 OK。
