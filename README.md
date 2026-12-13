# public-eye

一个通用的 **MCP 视觉服务**：通过 **OpenAI 兼容接口**，把你的多模态模型接入为「看图 / 看视频 / 看文档」三个工具，供任何支持 MCP 的程序调用。

你可以使用本地 Ollama、LM Studio、vLLM，或任意云端 OpenAI 兼容 API作为多模态模型让别的不识图的大模型通过本mcp使用它们以获得视觉辅助，只需在配置文件里填写。

## 特性

- **图片**：本地路径或公网 URL，支持一次传入多张图做对比
- **视频**：智能抽帧（`scene` 画面变化 / `uniform` 均匀 / `all` 全部）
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

## 安装

**Windows**：双击 `install.bat`

**Linux / macOS**：`bash install.sh`

安装脚本只做四件事：**找 Python 3.10+ → 创建 `.venv` → 按 `pyproject.toml` 安装依赖 → 调用 `public-eye init`**，最后跑一次自检并提示结果。

配置与运行时目录由应用自己创建，脚本里不再重复实现：

- `public-eye init`：生成 `config.yaml`（已存在则不覆盖）、创建 `.public-eye/{temp,logs,data}`
- 重复执行安全，不会覆盖你填好的配置

依赖清单只维护在 `pyproject.toml` 一处，安装用 `pip install -e ".[dev]"`。

## 配置

首次部署时，运行 `public-eye init` (脚本会自动调用),会把 `config.example.yaml` 复制为 `config.yaml`,已存在则跳过 (也可手动复制)。然后编辑 `config.yaml`,**必须填写**:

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

其他可调项（端口、路径、图片/视频/文档参数）见 `config.example.yaml` 注释。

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

查看视频。

- `path`：视频文件路径
- `question`：可选
- `frames`：抽帧数量，可选
- `strategy`：`scene`（默认）/ `uniform` / `all`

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
