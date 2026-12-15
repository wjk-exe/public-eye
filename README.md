# public-eye

一个通用的 **MCP 视觉服务**：通过 **OpenAI 兼容接口**，把你的多模态模型接入为「看图 / 看视频 / 看文档」三个工具，供任何支持 MCP 的程序调用。

你可以使用本地 Ollama、LM Studio、vLLM，或任意云端 OpenAI 兼容 API，作为多模态模型，让不识图的大模型通过本 MCP 使用它们来获得视觉辅助；只需在配置文件里填写。

## 特性

- **图片**：本地路径或公网 URL，支持一次传入多张图做对比
- **视频**：抽帧理解（`scene` 画面变化 / `uniform` 均匀 / `all` 全部），另有 `index`（只建全帧变化索引与候选关键帧，不调模型）与 `smart`（索引 → 算法候选/记忆 → 分组画面观察 → 返回证据；默认不做模型选帧、跨组总结或最终回答，由主模型基于证据规划与回答）；`smart` 支持可检索的分段文本记忆、自动帧预算、微观高帧率重扫/局部裁剪，以及**可选**本地 OCR（tesseract）与 ASR（whisper.cpp）通道
- **文档**：`pdf` / `docx` / `pptx`，渲染成图后理解排版、图表与图片
- 一律返回**纯文本**，方便文本主模型直接消费
- 配置驱动，端口 / 路径 / 模型全部可改

## 环境要求

| 项 | 说明 |
|---|---|
| Python | 3.10+ |
| 模型服务 | 任意 OpenAI 兼容的多模态模型（见「配置」） |
| LibreOffice | 仅处理 `docx` / `pptx` 需要；`pdf` 不需要 |
| ffmpeg | 已由 `imageio-ffmpeg` 随依赖安装，无需手动装 |
| Tesseract（可选） | 仅 `smart` 的 OCR 通道需要；未安装会自动跳过并在返回中说明 |
| whisper.cpp（可选） | 仅 `smart` 的 ASR 通道需要（`whisper-cli` + ggml 模型）；未配置/未安装会自动跳过 |

## 安装

**Windows**：双击 `install.bat`

**Linux / macOS**：`bash install.sh`

安装脚本只做四件事：**找 Python 3.10+ → 创建 `.venv` → 按 `pyproject.toml` 安装依赖 → 调用 `public-eye init`**，最后跑一次自检并提示结果。

配置与运行时目录由应用自己创建，脚本里不再重复实现：

- `public-eye init`：生成 `config.yaml`（已存在则不覆盖）、创建 `.public-eye/{temp,logs,data}`
- 重复执行安全，不会覆盖你填好的配置

依赖清单只维护在 `pyproject.toml` 一处，安装用 `pip install -e ".[dev]"`。

## 配置

首次部署时，运行 `public-eye init`（脚本会自动调用）会把 `config.example.yaml` 复制为 `config.yaml`，已存在则跳过（也可手动复制）。然后编辑 `config.yaml`，**必须填写**：

```yaml
llm:
  active: local
  backends:
    local:
      base_url: "http://127.0.0.1:11434/v1"   # 模型服务的 OpenAI 兼容地址
      api_key: "ollama"                        # 该服务要求的 key
      model: "qwen3-vl:4b"                     # 模型名称
```

常见填法：

| 后端 | base_url 示例 | 说明 |
|---|---|---|
| 本地 Ollama | `http://127.0.0.1:11434/v1` | `api_key` 填任意非空值，如 `ollama` |
| 本地 LM Studio | `http://127.0.0.1:1234/v1` | 需在 LM Studio 开启本地服务 |
| 本地 vLLM | `http://127.0.0.1:8000/v1` | 需模型支持图像输入 |
| 云端 | 厂商的 OpenAI 兼容端点 | 填对应 `api_key` 与模型名 |

可用多个后端并通过 `llm.active` 切换（`backends` 下写多组即可）。

其他可调项（端口、路径、图片/视频/文档参数）见 `config.example.yaml` 注释。视频 `index` / `smart` 的模式参数见 `video.index` / `video.smart` 段，文本记忆见 `video.smart.memory`，可选 OCR/ASR 通道见 `video.ocr` / `video.asr`，外部 ffmpeg 超时见 `video.probe_timeout` / `video.frame_timeout` / `video.extract_timeout` / `video.index.scan_timeout`：全部可选，缺省值写在代码里，旧 `config.yaml` 不改也能运行。后端可选 `api_style: openai`（默认）或 `ollama`（原生 `/api/chat`，可透传 `think` 与 `num_ctx`；`think` 是否真正生效需按模型和 Ollama 版本实测，不保证关闭思考）。注意：当前原生后端的多图调用会把文字标签合并到 `content`、图片放进 `images` 数组，无法保持“每张图前标签”的交错顺序；多帧主分析建议保持 OpenAI 兼容接口。

> `config.yaml` 已被 `.gitignore` 排除，不会进入仓库；真实的 `api_key` 只保留在本地。

## 启动

**Windows**：`run.bat`

**Linux / macOS**：`./run.sh`

两者都等价于 `public-eye serve`（也等价于 `python -m vision_mcp`）。启动后服务端点为：

```
http://127.0.0.1:8765/mcp
```

（端口与路径可在 `config.yaml` 的 `server` 段修改。）

## 命令

| 命令 | 作用 |
|---|---|
| `public-eye serve` | 启动服务；不带子命令时的默认行为 |
| `public-eye init` | 生成 `config.yaml`、创建运行时目录；幂等，不覆盖已有配置 |
| `public-eye selfcheck` | 自检，未通过时返回非零退出码 |

三个命令也都可以用 `python -m vision_mcp <子命令>` 调用。

## 工具

### `vision`

查看一张或多张图片。

- `paths`：本地路径或公网 URL，**数组**，单图传一个即可
- `question`：可选，针对图片的提问

### `vision_video`

查看视频。`strategy` 共 5 种模式（仍只有一个视频工具）：

| mode | 调模型 | 说明 |
|---|---|---|
| `scene` | 是 | 默认；按画面变化抽帧，一次性送入模型（旧行为） |
| `uniform` | 是 | 按固定频率均匀抽帧（旧行为） |
| `all` | 是 | 尽量抽取全部帧（旧行为，可能非常慢） |
| `index` | 否 | 一次解码扫描全视频，建立/复用全帧变化索引与候选关键帧清单，返回覆盖统计；耗时取决于视频时长、帧率与分辨率（本机 5 分钟 1080p 约 1 分钟量级，可用 `video.index.scan_timeout` 调整），适合长视频先探测或给 `smart` 预热缓存 |
| `smart` | 是 | 自动建立/复用索引 → 算法候选/文本记忆 → 按批（默认 8 帧）让 VLM 只做画面观察 → 返回带时间戳的分组证据；默认不做模型选帧、跨组总结或最终回答（`summarize=true` 才兼容旧版 VLM 汇总）；适合长视频、精确分析或需要时间线，耗时取决于帧数（通常 1-10 分钟） |

参数：

- `path`：视频文件路径
- `question`：可选；默认 `smart` 证据模式只用于文本记忆检索；`summarize=true` 时也用于兼容分组 prompt 与汇总，`index` 忽略
- `frames`：`scene`/`uniform`/`all` 为抽帧数量；`smart` 为本轮最多分析帧数（不填时按视频时长 × `video.smart.auto_fps` 自动推导，再受 `budget_frames` 约束；无论自动推导还是显式传入，最终都受 `hard_max_frames` 上限约束，超出时会告警并截断）；`index` 忽略
- `strategy`：见上表，默认 `scene`
- 注意：通过 MCP 调用且不显式传 `strategy` 时，工具默认值 `scene` 生效，`config.yaml` 中的 `video.strategy` 当前不会覆盖它。需要使用 `index` / `smart` 时，请在调用参数中显式传入对应 `strategy`。
- `start_sec` / `end_sec`：仅 `smart` 生效，限制分析时间段（秒，`0 <= start_sec < end_sec <= 视频时长`）；索引仍针对全视频；区间内候选过稀时按 `video.smart.range_dense_fps` 从全帧索引补充候选（不改变索引本身）
- `refresh`：仅 `index`/`smart` 生效，`True` 时强制重建索引与候选
- `dense_fps`：仅 `smart` 生效。微观重扫：按该 fps（建议 5-12）从全帧索引重采样当前时间段，跳过算法候选/记忆定位，用于快速动作、字幕闪现、界面瞬时变化；未填 `frames` 时预算按 `dense_fps × 区间时长` 推导
- `crop`：仅 `smart` 生效。分析帧局部裁剪，`"center"`（中心 60% 区域）或 `"x0,y0,x1,y1"`（0-1 比例或像素坐标），用于放大局部细节
- `summarize`：仅 `smart` 生效。默认 `false` 返回分组证据，不生成最终回答；`true` 兼容旧行为，额外让 VLM 做跨组汇总。主模型应在默认模式读取证据后自行回答，必要时用 `start_sec` / `end_sec` 指定下一段继续看

`smart` 默认返回分组证据：全局统计（帧预算来源、每批帧数、分析帧数、分组数、实际时间段、候选/覆盖说明、文本记忆命中段与得分、OCR/ASR 通道状态、去重保留/跳过数、缓存路径）+ 每个分组的 `时间段 + 画面观察 + 帧时间 + OCR + ASR + 历史记忆 + 缓存状态`。默认不生成最终回答；只有 `summarize=true` 时末尾才追加 `【最终回答】`。覆盖不足、预算截断、通道跳过、分组失败都会显式列出，不会静默。

默认证据模式会把所有分组观察完整拼进返回文本，不设总字符上限；长视频建议用 `start_sec` / `end_sec` 分多次调用，或控制 `frames`，避免单次把过多证据塞给主模型、占满上下文。

视频索引与记忆缓存位于 `paths.data_dir`（默认 `.public-eye/data`）下：

```text
.public-eye/data/videos/<cache_key>/
  manifest.json      # 源视频路径/大小/mtime、时长、分辨率、参数、算法版本
  index.jsonl        # 全帧轻量索引：每帧一行（帧号、pts_time、差分）
  candidates.json    # 算法候选关键帧：帧号、时间戳、保留原因、覆盖统计
  frames/            # smart 按需提取的分析帧（长边默认 1024）
  ocr.json           # 可选 OCR 缓存（帧号 + 长边 [+ crop] → 文本）
  asr.json           # 可选 ASR 转写缓存（whisper.cpp 分段）
  results.jsonl      # 分组证据/兼容汇总结果 + 可检索文本记忆卡片（可断点续跑）
```

缓存键由规范化路径、文件大小、mtime、算法版本与扫描参数组成，视频文件被替换会自动失效；`refresh=True` 可手动重建。候选默认不设数量上限，预算与文本记忆只决定本轮分析哪些帧，不会删除索引或候选清单。

#### 文本记忆（可检索的分段卡片）

`smart` 每次成功的分组观察都会在 `results.jsonl` 里留下卡片字段：时间段 `range`、观察描述 `text`、`keywords`、`ocr`、`asr`、`motion`（该段平均差分）与帧号集合。后续调用同一视频时，会先做一次本地 TF-IDF 检索（中文 bigram/trigram + 英文词 + 数字，零模型调用）：

- 默认证据模式的分组卡片与问题无关，可被所有问题检索；兼容汇总模式的分组卡片带问题，检索时排除当前问题自己的卡片，保证同一问题重复调用时稳定；
- 命中时间段内按 `video.smart.memory.dense_fps` 从全帧索引补充候选并打 `memory_hit` 标记；
- 预算分配时命中段优先占用 `focus_ratio`（默认 50%）的帧数，其余帧仍按时间均匀覆盖全视频；
- 命中卡片会作为“历史记忆”出现在对应分组的返回证据中；兼容汇总模式还会注入分组 prompt（截断 `context_chars`）；
- 命中的段/得分都会写进返回文本；候选与索引不会被删除。

#### 可选 OCR / ASR 通道

两个通道都只调用外部可执行文件，不引入新的 Python 依赖，默认自动探测；未安装/未配置/执行失败时自动跳过并在返回中说明，不影响分析：

- **OCR**：`tesseract`（`video.ocr.exe` 可指定路径，`video.ocr.lang` 例如 `chi_sim+eng`）。对本轮分析帧做识别，结果写入 `ocr.json` 缓存；默认证据模式下与分组观察一起返回给主模型，兼容汇总模式才注入分组 prompt。结果也写入卡片 `ocr` 字段，参与后续文本记忆检索。使用 `crop` 时 OCR 针对裁剪后的分析帧执行，OCR 缓存键包含 crop；无 crop 时保持原缓存键。
- **ASR**：whisper.cpp 的 `whisper-cli` + ggml 模型（`video.asr.exe`、`video.asr.model` 必填才能启用）。先用 ffmpeg 抽取 16k 单声道音频，再转写并解析 JSON 分段，缓存到 `asr.json`；默认证据模式下按分组时间段与画面证据一起返回给主模型，兼容汇总模式才注入 prompt。转写文本也写入卡片 `asr` 字段，ASR 段本身作为独立记忆卡片参与检索。

#### 自动帧预算与上下文限制

`frames` 不填时，`smart` 用 `video.smart.auto_budget`（默认开启）按视频时长推导本轮帧预算：`ceil(时长 × auto_fps)`，再限制在 `[min_frames, budget_frames]` 内，并受 `hard_max_frames` 截断；返回文本里的“帧预算”行会说明推导过程。每批帧数还会按模型上下文约束：`(context_tokens - output_reserve_tokens) / tokens_per_frame`（`tokens_per_frame: 0` 时按 `frame_edge` 像素数/1024 估算，下限 1024）；超出时自动降低每批帧数并显式告警。`frames` 显式给定或使用 `dense_fps` 时不会走自动预算。

注意：`context_tokens` 只用于每批帧数的预算估算，不是后端实际上下文。Ollama 原生后端（`api_style: ollama`）通过 `num_ctx` 设置实际上下文；OpenAI 兼容后端需要在服务端（例如 `OLLAMA_CONTEXT_LENGTH` 或模型 Modelfile）配置。`video.smart.context_tokens` 不会自动传给模型端点。

#### smart 的职责分工：证据模式与兼容汇总

默认 `smart` 不让 VLM 做规划、模型选帧、跨组总结或最终回答。默认流程是：

1. 代码用全帧索引、算法候选与文本记忆决定看哪些帧（确定性处理）；
2. VLM 只观察每组画面事实并带时间戳输出；OCR/ASR/历史记忆由代码收集，与观察结果一起返回；
3. 主模型读取 `【分组证据】` 后自行回答；需要更细时，用 `start_sec` / `end_sec` 指定下一段再次调用，或用 `dense_fps` / `crop` 局部细看。

默认证据模式下，`question` 只用于文本记忆检索，不进入画面观察 prompt；每组证据包含时间段、观察描述、帧时间、OCR、ASR、历史记忆与缓存状态。模型选帧相关代码与配置已移除。

`summarize=true` 是兼容模式：保留旧版分组 prompt（含问题/OCR/ASR/历史记忆）和 VLM 跨组汇总，并在末尾追加 `【最终回答】`；默认建议由主模型基于证据完成推理与回答。默认证据模式的分组缓存不依赖问题，跨问题可复用；兼容汇总模式的分组缓存仍包含问题。`video.smart.think` 只控制分组观察/兼容汇总的思考开关；`max_output_tokens` 控制它们的输出上限。

#### 微观重扫、裁剪与去重

- `dense_fps`：跳过算法候选/记忆定位，直接按全帧索引在当前时间范围采样（高帧率微观重扫），不改变全视频索引与候选清单。
- `crop`：只裁剪本轮分析帧（`frames/` 里的原始缓存帧不变），用于放大局部；使用 crop 时 OCR 针对裁剪后的分析帧执行。
- 近重复帧去重（`video.smart.dedup`，默认开启）：对本轮提取的分析帧计算 dHash + 平均颜色，近重复帧不重复送入模型，但索引与候选仍完整保留；`memory_hit` 聚焦帧强制保留；`dense_fps` 微观重扫不做去重。默认阈值很保守（dHash 相同且平均颜色差 ≤2），可在配置中调整或关闭。

> 思考型模型（如 `qwen3-vl`）会先消耗输出 token：`video.smart.max_output_tokens` 太小时 `content` 可能为空（`finish_reason=length`）。把 `video.smart.max_output_tokens` 设为 `null`（或 `0`）表示不限制输出（最高，受模型上下文限制）；设为数字时若输出被截断，代码会自动把上限翻倍重试（最多到 32768），并在 `smart` 返回文本中明确提示。

### `vision_document`

查看文档（`pdf` / `docx` / `pptx`）。

- `path`：文档路径
- `question`：可选
- `pages`：页范围，如 `1-5` 或 `all`
- `mode`：`render`（默认，理解排版/图表）/ `text`（仅提取文字）

## 接入 MCP 客户端

本服务使用 **Streamable HTTP** 传输，接入地址：

```
http://127.0.0.1:8765/mcp
```

在 MCP 客户端中添加该 HTTP 服务器即可；连接成功后即可看到 `vision`、`vision_video`、`vision_document` 三个工具。

## 自检

```bash
.venv/Scripts/public-eye selfcheck      # Windows
.venv/bin/public-eye selfcheck          # Linux/macOS
```

也等价于 `python -m vision_mcp selfcheck`。检查配置、端点、模型、视觉能力、临时目录、ffmpeg、soffice。

## 故障排查

| 现象 | 处理 |
|---|---|
| 启动报 `config_invalid` | 检查 `config.yaml` 的 `llm.backends` 是否填了 `base_url` / `api_key` / `model` |
| `endpoint_unreachable` | 确认模型服务已启动，`base_url` 正确 |
| `model_not_vision_capable` | 所选模型不支持图像输入，换一个多模态模型 |
| `soffice_unavailable` | 处理 docx/pptx 需要安装 LibreOffice；或只处理 PDF |
| `video_scan_failed` | 视频损坏或不是有效视频；先用 `index` 确认能否解码 |
| `video_analysis_failed` | `smart` 内部处理异常；按返回的错误详情排查模型调用或输入 |
| `timeout` | ffmpeg 探测/扫描/抽帧或模型调用超时；调整 `video.probe_timeout`、`video.frame_timeout`、`video.extract_timeout`、`video.index.scan_timeout` 及相关后端 `timeout` |
| `invalid_argument` | `smart` 的 `start_sec`/`end_sec` 非法或 `frames <= 0`，按返回文本说明修正 |
| `model_output_truncated` | 思考型模型耗尽了输出上限；调整 `video.smart.max_output_tokens`（设为 `null` 表示不限制）；若已不限制仍截断，说明模型上下文窗口不够 |
| 返回里 `OCR: 跳过` / `ASR: 跳过` | 可选通道未启用：安装 tesseract 或 whisper.cpp 并配置 `video.ocr.exe` / `video.asr.model`；不安装不影响 smart 主流程 |
| 分析帧数比预算少 | 触发近重复去重（返回有“去重: 跳过 N 帧”说明）；可调 `video.smart.dedup_hamming` / `dedup_color_delta` 或设 `dedup: false` |
| 端口被占用 | 修改 `config.yaml` 的 `server.port` |

## 开发

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"    # Windows
# .venv/bin/python -m pip install -e ".[dev]"      # Linux/macOS
.venv/Scripts/python -m pytest                     # Windows
# .venv/bin/python -m pytest                       # Linux/macOS
```

## 许可

MIT
