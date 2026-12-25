#!/usr/bin/env python3
"""Build distributable zip packages for the Galaxy Person Hub plugin.

Outputs (under <repo>/dist/):
  - galaxy-person-plugin-1.0.0.zip        full bundle: standalone C++ Hub + DSH plugin + tests + docs
  - dsh-galaxy-person-1.0.0.zip           DSH plugin package (dsh-galaxy-person/ + API.md + tests + INSTALL)
  - galaxy-person-hub-1.0.0-win64.zip     standalone Windows runtime (exe + web UI + API/docs)

Usage (from repo root):
    python galaxy_plugin/scripts/package_zip.py
    python galaxy_plugin/scripts/package_zip.py --skip-verify   # only build zips + checksums

The script never reads API keys or user data: it only packs tracked/release files
(explicit allow-lists, excluding .tmp/.galaxy-person/build intermediates).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "dist"
VERSION = "1.0.0"
FIXED_DATE = (2026, 12, 21, 0, 0, 0)

FULL_NAME = f"galaxy-person-plugin-{VERSION}"
DSH_NAME = f"dsh-galaxy-person-{VERSION}"
HUB_NAME = f"galaxy-person-hub-{VERSION}-win64"

OUR_TEST_FILES = [
    "galaxy_test_servers.py",
    "test_galaxy_plugin.py",
    "test_layered_mind.py",
    "test_time_weather_standby.py",
    "test_program_details.py",
    "test_ui_regression.py",
    "test_l4_gate.py",
    "test_phone_gate.py",
    "test_capability_details.py",
    "test_architecture.py",
    "test_dsh_plugin.mjs",
]

FULL_README = f"""# Galaxy Person Hub · 插件包 {VERSION}

> C++20 独立人格/记忆/世界/动作中枢 + DSH（DeepSeek Harness）薄适配插件 + Web 面板。
> 处理本体不依赖 harness；DSH 只是适配层。本包为离线分发包，不需要联网安装依赖。

## 包内布局

```
{FULL_NAME}/
├─ README.md / INSTALL.md          本文件 / 详细安装与验证说明
├─ SHA256SUMS.txt                  包内文件校验和
├─ galaxy_plugin/                  独立 C++ Hub（本体）
│  ├─ build/galaxy_person.exe      Windows x64 可执行文件（已构建）
│  ├─ web/index.html               独立 Web 面板（12 面板；单文件、无 CDN）
│  ├─ src/ scripts/ third_party/   C++ 源码、构建脚本、内置依赖（SQLite/httplib/json）
│  ├─ docs/                        CONCEPT_MAP / INTERNAL_ARCHITECTURE / LAYERED_MIND / 截图
│  ├─ API.md / README.md           完整 API 契约与模块说明
├─ dsh-galaxy-person/              DSH 插件（默认 21 工具 / layered 11 工具 + 面板 + 周围环境/时间天气/手机/默契贴片）
│  ├─ bin/galaxy_person.exe        随包后端（零配置 autoStart）
│  ├─ bin/web/index.html           随包独立 UI（DSH 后端 18083 也可直接打开）
│  └─ README.md / docs/DETAIL.md
├─ tests/                          回归测试（140 项 pytest + 27 项 DSH mock）
└─ docs/                           ACCEPTANCE / CAPABILITY_AUDIT / 架构计划
```

## 1. 直接运行（独立 C++ Hub，不装 DSH 也可用）

```bat
cd {FULL_NAME}
galaxy_plugin\\build\\galaxy_person.exe --home .galaxy-person --port 18083
```

打开 <http://127.0.0.1:18083/>。默认无上游 key 时使用确定性 mock；接真实模型见 INSTALL.md。

## 2. 安装为 DSH 插件

1. 在 DSH 插件管理中选择本地插件目录/安装 bundle，目标选本包的 `dsh-galaxy-person/` 目录
   （或把 `dsh-galaxy-person/` 复制到 DSH 的 profile 可访问位置后安装）。
2. 启用后打开 DSH 左侧栏「Galaxy 人格」；首次打开面板/调用工具会自动拉起
   `dsh-galaxy-person/bin/galaxy_person.exe`（默认端口 18083，home 为 DSH 工作区 `.galaxy-person`）。
3. 也可手工验证插件包：`node --test tests/test_dsh_plugin.mjs`（在包根目录执行，27 项 mock 测试）。

DSH 插件安装细节、配置项、故障排查见 `INSTALL.md` 与 `dsh-galaxy-person/README.md`。

## 3. 验证（解压后可直接在包根目录运行）

```bat
galaxy_plugin\\build\\galaxy_person.exe --selftest
python -m pytest tests -q --disable-warnings
node --test tests/test_dsh_plugin.mjs
```

预期：selftest 14 组 ALL PASSED；pytest 140 passed；DSH 27 passed。
（需要 Python 3.10+ / Node 20+；Windows 上 pytest 依赖 `requests`、`playwright` 仅 UI 截图脚本使用，测试不依赖浏览器。）

## 4. 安全与边界说明

- **浏览器边界**：后端 CORS 默认**仅同源**（跨源 `Origin` 一律 403；`GALAXY_PLUGIN_CORS_ORIGINS=*` 或精确来源列表才放开）；带 body 的 POST/PUT/PATCH 必须 `application/json`（否则 415）；`Host` 只接受回环/绑定主机（防 DNS rebinding）。独立 UI 同源直接可用；DSH 面板走服务端 `/api/galaxy` 代理无需 CORS；DSH 直连回退需把 DSH Web 源加入白名单。
- **核心人格确认**：通过提案/回滚/`confirmed:true` 的 core 更新与长期角色晋升需要人工手势头 `X-Galaxy-Admin: 1`；独立 UI 与 DSH 面板会带，DSH agent 工具不能代确认（`galaxy_persona_confirm(approved:true)` 直接拒绝，update/promote 只创建提案）。驳回提案/非 core 更新不受限。
- **手机门控是 AI 感知门**：AI 视图（`/api/phone?view=ai`、`galaxy_phone_inbox`、`galaxy_world_look`、`/api/timeline?view=ai`、`galaxy_self_core` phone 模块）在手机未拿在手上时不泄露内容/数量；人类观察视图 `/api/phone` 默认、`/api/events`、`/api/world` 仍完整可读用于监督。
- **DSH autoStart**：不搜索 `PATH`；内置 `bin/galaxy_person.exe` 必须匹配 `bin/galaxy_person.exe.sha256`；显式 `binaryPath` 可用 `binarySha256`/`GALAXY_PERSON_BIN_SHA256` 固定；子进程只继承 OS 必需项 + `GALAXY_*`（不传完整 `process.env`）。`autoStart` 默认仍为 `true`，但只自动运行哈希固定的内置二进制或用户显式路径。
- **残留**：回环单用户默认免鉴权（本机进程/同用户可访问；共享机器/LAN 请设 `GALAXY_PLUGIN_API_KEY`）；`X-Galaxy-Admin` 是人工手势而非密码学授权；提示注入只能缓解不能消除；`world_act`/`mem_save`/`outbox_send` 仍按"动作不后置"直接执行（Outbox 仅入队，真实发送需适配器）。

- 包内**不含**任何 API key、用户数据、`.galaxy-person` 或日志；密钥只走环境变量/本机 config。
- 默认 mock 模式用于离线演示/回归；真实上游模型需自行配置 `GALAXY_UPSTREAM_*`（见 INSTALL.md）。
- `galaxy_person.exe` 为未签名 Windows x64 构建，首次运行可能触发 SmartScreen 提示；可自行从
  `galaxy_plugin/src` + `scripts/build_windows.bat` 重新构建。Linux/macOS 需用源码构建
  （POSIX 上游 HTTPS 未内置；本地 HTTP/mock 可工作）。
- 详细契约：[`galaxy_plugin/API.md`](galaxy_plugin/API.md)；内部架构：[`galaxy_plugin/docs/INTERNAL_ARCHITECTURE.md`](galaxy_plugin/docs/INTERNAL_ARCHITECTURE.md)；
  验收：[`docs/GALAXY_PLUGIN_ACCEPTANCE.md`](docs/GALAXY_PLUGIN_ACCEPTANCE.md)；能力审计：[`docs/GALAXY_PLUGIN_CAPABILITY_AUDIT.md`](docs/GALAXY_PLUGIN_CAPABILITY_AUDIT.md)。
"""

FULL_INSTALL = f"""# 安装与验证指南（完整包 {VERSION}）

## 1. 环境要求

- Windows 10/11 x64（包内 `galaxy_person.exe` 为 Windows 构建；MSVC 14.44 / CMake 3.31 / Ninja 构建）。
- 运行独立 Hub：无需 Node/Python；只需 exe + `web/`。
- 运行测试：Python 3.10+（`pytest`、`requests`）、Node.js ≥20（DSH mock 测试）。
- DSH 插件：可运行 `dsh-galaxy-person` 的 DeepSeek Harness（Node ≥20；`package.json` engines）。
- 重新构建（可选）：Visual Studio 2022 Build Tools（MSVC）、CMake ≥3.20、Ninja；
  脚本 `galaxy_plugin\\scripts\\build_windows.bat`（默认 VSBT 路径可用 `set VSBT=...` 覆盖）。

## 2. 独立 C++ Hub

```bat
cd {FULL_NAME}
galaxy_plugin\\build\\galaxy_person.exe --home .galaxy-person --port 18083
```

- 打开 <http://127.0.0.1:18083/>（面板）；`GET /health`、`GET /api/state`、`GET /api/phone` 可用。
- `--home` 指定数据目录（SQLite `data/person.sqlite3`）；不指定时默认 `~/.galaxy-person`，
  不可写时回退 `<cwd>/.galaxy-person`。
- 端口冲突：换 `--port`（同时修改 DSH 的 `backendUrl`/`GALAXY_PERSON_BACKEND`，如用 DSH）。
- 接真实上游（OpenAI 兼容；key 只放环境变量或本机 config，不入库、不写进包）：

```bat
set GALAXY_UPSTREAM_API_KEY=sk-...
set GALAXY_UPSTREAM_BASE_URL=https://api.deepseek.com/v1
set GALAXY_UPSTREAM_MODEL=deepseek-chat
galaxy_plugin\\build\\galaxy_person.exe --home .galaxy-person --port 18083
```

  推理模型（如 `deepseek-v4.1-flash-eco`）自动处理 `reasoning_content`/空 content 重试与
  `response_format` JSON 模式；上游失败按 local → mock 回退并留 warnings。
- 鉴权（可选）：`set GALAXY_PLUGIN_API_KEY=...` 后 `/api/*` 与 `/v1/*` 需
  `Authorization: Bearer <key>` 或 `X-Galaxy-Key`；Web 面板在「设置」中填 Key（仅 localStorage）。
- 本地 Worker（可选）：`GALAXY_LOCAL_ENABLED=1` + `GALAXY_LOCAL_BASE_URL` + `GALAXY_LOCAL_MODEL`；
  不可用时自动启发式并留 `local_worker_fallback`。
- 3D/具身接入：`POST /api/ext/world`（observation/state/action；无内置 3D）；`GET /api/extensions`。

## 3. 安装 DSH 插件

### 3.1 通过 DSH 插件管理（推荐）

1. 把本包解压到任意目录；确认 `dsh-galaxy-person/package.json` 存在。
2. DSH → 插件/扩展管理 → 安装本地 bundle/插件 → 选择 `dsh-galaxy-person/` 目录
   （等价于 `plugin_manager install_bundle` 的 target 指向该目录）。
3. 启用 `dsh-galaxy-person`（row id `galaxy-person`），确认 profile 的 bundles/依赖已加入。
4. 打开 DSH 左侧栏「Galaxy 人格」→ 首次打开会自动启动随包后端
   `dsh-galaxy-person/bin/galaxy_person.exe --home <workspace>/.galaxy-person --port 18083`。
   日志可见 `[galaxy-person] 自动启动后端…` / `后端已就绪`。

### 3.2 配置

`dsh-galaxy-person/cordis.patch.yml` 默认：`backendUrl: http://127.0.0.1:18083`、`autoStart: true`、
`binaryPath: ''`、`home: ''`。需要覆盖时在 DSH 插件配置中设置，或用环境变量
`GALAXY_PERSON_BACKEND` / `GALAXY_PERSON_BIN` / `GALAXY_PERSON_HOME`。

### 3.3 手工验证

- 在包根目录：`node --test tests/test_dsh_plugin.mjs` → 27 passed（mock，不需要真实 DSH/后端）。
- 启动后端后 `GET http://127.0.0.1:18083/health`；打开 `http://127.0.0.1:18083/` 可看独立 Web 面板
  （DSH 插件后端也随包携带 `bin/web/index.html`）。
- DSH 实装后：发一条消息看日志 `pre-step`/`dsh_prepare` 是否落库（`GET /api/events`）。

### 3.4 卸载/清理

- 在 DSH 插件管理中停用/移除 `dsh-galaxy-person`；删除 profile 中对应 bundle 配置。
- 数据在 DSH 工作区的 `.galaxy-person/`（或你配置的 `home`）；删除该目录即清空本地数据。
- 停掉残留的 `galaxy_person.exe` 进程（任务管理器或 `taskkill /IM galaxy_person.exe /F`）。

## 4. 验证清单

```bat
REM 1) C++ 内置自测（14 组；隔离 .tmp 临时 home）
galaxy_plugin\\build\\galaxy_person.exe --selftest

REM 2) 插件 HTTP/架构/手机/L4/能力/分层/时间天气待机/程序细节/UI 测试（140 项）
python -m pytest tests -q --disable-warnings

REM 3) DSH mock（27 项）
node --test tests/test_dsh_plugin.mjs
```

预期：`ALL PASSED`；`140 passed`；`27 passed, 0 failed`。
（完整验收记录见 `docs/GALAXY_PLUGIN_ACCEPTANCE.md`；能力边界见 `docs/GALAXY_PLUGIN_CAPABILITY_AUDIT.md`。）

## 5. 常见问题

- **SmartScreen/杀软提示**：exe 未签名；可自行用源码重建，或校验 `SHA256SUMS.txt` 后放行。
- **DSH 面板 401 / 空白**：DSH Web 需要 `dsh web` 的鉴权 URL；这不是本插件鉴权。若设了
  `GALAXY_PLUGIN_API_KEY`，请在面板「设置」填同一个 Key。
- **后端未启动/端口占用**：检查 18083 是否被占用；或改 `backendUrl` 与 `--port`。
- **上游报错/回退 mock**：检查 key/base_url/model；`provider.fallback` 与 warnings 会说明；
  推理模型建议 `GALAXY_UPSTREAM_MAX_TOKENS=2048`（默认）。
- **数据写不进去**：换 `--home` 到可写目录（本包内不要写系统目录）；DSH 自动启动默认用工作区
  `.galaxy-person`。
- **外部消息没触发 AI**：QQ/Bilibili/微信等是手机门控的：先让 AI `take phone` 拿手机；
  `GET /api/phone` 可查看收件箱；手机在桌上时只排队、不触发、不泄露。
- **包内不含真实 API key**：若需要真实模型，请自行设置环境变量；不要把 key 写进共享包。
"""

DSH_INSTALL = f"""# DSH 插件包安装说明（dsh-galaxy-person {VERSION}）

## 包内容

```
{DSH_NAME}/
├─ dsh-galaxy-person/          ← 安装时选择这个目录（含 package.json / cordis.patch.yml / bin）
│  ├─ bin/galaxy_person.exe    随包 C++ 后端（autoStart）
│  ├─ bin/web/index.html       随包独立 Web UI（后端 18083 可直接打开）
│  ├─ index.js / client.js     21 个 galaxy_* 工具（layered 11）+ pre-step/systemPrompt/observe + React 面板
│  └─ README.md / docs/DETAIL.md / locale / icon.svg
├─ galaxy_plugin/API.md        API 契约（README 中相对链接）
├─ tests/test_dsh_plugin.mjs   DSH mock 回归（27 项）
├─ INSTALL.md / SHA256SUMS.txt
```

## 安装

1. 解压本 zip 到任意目录（例如 `D:\\galaxy\\{DSH_NAME}\\`）。
2. 确认 `dsh-galaxy-person/package.json` 存在。
3. 在 DSH 中安装本地 bundle/插件，目标选择 `dsh-galaxy-person/` 目录
   （`plugin_manager install_bundle` 的 target 指向该目录）；启用 `dsh-galaxy-person`
   （row id `galaxy-person`）。
4. 打开 DSH 左侧栏「Galaxy 人格」。首次打开面板/调用 `galaxy_*` 工具时，插件自动启动
   `dsh-galaxy-person/bin/galaxy_person.exe`（端口 18083，home 为 DSH 工作区 `.galaxy-person`）；
   日志可见 `[galaxy-person] 自动启动后端…` / `后端已就绪`。
5. 若已有独立 Hub 在跑：设置 `GALAXY_PERSON_BACKEND=http://127.0.0.1:<port>` 或在插件配置中改
   `backendUrl`；`autoStart` 可保持开启（健康检查通过则不会重复启动）。

## 配置

`cordis.patch.yml` 默认 `backendUrl: http://127.0.0.1:18083`、`autoStart: true`、
`binaryPath: ''`、`home: ''`；环境变量 `GALAXY_PERSON_BACKEND` / `GALAXY_PERSON_BIN` /
`GALAXY_PERSON_HOME` 可覆盖。若设了 `GALAXY_PLUGIN_API_KEY`，在 DSH 插件配置/环境里同步
`GALAXY_PLUGIN_API_KEY`（插件通过 `X-Galaxy-Key` 调后端）；DSH 面板「设置」也可填 Key。

## 验证

```bat
cd {DSH_NAME}
node --test tests/test_dsh_plugin.mjs
```

预期 27 passed（mock，不需要真实 DSH 或后端）。真实后端可单独验证：
`dsh-galaxy-person\\bin\\galaxy_person.exe --home .tmp\\home --port 18083` → `GET /health`；
打开 <http://127.0.0.1:18083/> 可看独立 Web 面板（手机卡/默契贴片/L4 卡）。

## 安全与兼容

- `package.json` 声明 `engines.dsh: ">=0.2.0-0 || ^0.3.0-0"` 与 `dsh.compatibility`（node ≥20、desktop/web），供 DSH 插件 UI 做兼容判断。
- 代理 `/api/galaxy` 自加同源守卫（跨源 `Origin`/`Referer` 拒绝，不依赖宿主是否执行 `auth:'required'`）；`X-Galaxy-Admin` 仅从面板转发、不合成；`X-Galaxy-Key` 服务端注入。
- 自动启动无 `PATH` 搜索；内置 `bin/galaxy_person.exe` 强制校验 `bin/galaxy_person.exe.sha256`；显式路径可配 `binarySha256`/`GALAXY_PERSON_BIN_SHA256`；子进程仅继承 OS 必需项 + `GALAXY_*`。
- 核心人格确认/回滚/长期角色激活必须由用户在 Galaxy 面板点击；agent 工具的 `galaxy_persona_confirm(approved:true)` 会被拒绝，`galaxy_persona_update`/`promote_role` 只创建待确认提案（不转发 `confirmed:true`）；驳回提案仍可执行。
- 手机门控：`galaxy_phone_inbox` 走 `/api/phone?view=ai`（未拿手机时不返回内容/数量）；`galaxy_world_look`、`galaxy_timeline?view=ai`、`galaxy_self_core` 同样遮蔽手机内容/模块；人类面板/观察 API 仍完整可读。`put phone` 后只有**新到**消息重新排队。
- 后端 CORS 默认仅同源；面板直连回退需给后端设 `GALAXY_PLUGIN_CORS_ORIGINS=http://127.0.0.1:<DSH Web 端口>`（或 `*`）；走代理不需要。
- 回环单用户默认免鉴权；共享机器/LAN 请设 `GALAXY_PLUGIN_API_KEY`。admin 头是人工手势非密码学授权；提示注入只能缓解不能消除。

## 说明与边界

- 包内不含 API key、用户数据或 `.galaxy-person`；真实上游模型需在启动后端的环境里配置
  `GALAXY_UPSTREAM_*`（或本机 config.json）。默认 mock 可离线演示/回归。
- DSH 面板实景视觉依赖 DSH Web 登录态；本包已通过 27 项 mock 测试与真实后端渲染 smoke，
  但无法替代你本机 DSH 的主题/布局实景检查。
- 卸载：DSH 插件管理停用/移除 `dsh-galaxy-person`；数据在 DSH 工作区 `.galaxy-person/`（或配置的
  `home`）；必要时 `taskkill /IM galaxy_person.exe /F`。
- 详细功能与限制见 `dsh-galaxy-person/README.md`、`docs/DETAIL.md`；完整验收见仓库
  `GALAXY_PLUGIN_ACCEPTANCE.md`（本包未附）。
"""

HUB_README = f"""# Galaxy Person Hub · 独立 C++ 运行时（Windows x64，{VERSION}）

> 单进程 C++20 人格/记忆/世界/动作中枢 + 12 面板 Web UI；不依赖 DSH 或任何 harness。
> 同一份状态可同时服务 Web 面板、OpenAI 兼容代理、平台 ingress、DSH 桥与外部 3D/具身钩子。

## 快速开始

```bat
galaxy_person.exe --home .galaxy-person --port 18083
```

打开 <http://127.0.0.1:18083/>。默认无上游 key 时使用确定性 mock；接真实模型：

```bat
set GALAXY_UPSTREAM_API_KEY=sk-...
set GALAXY_UPSTREAM_BASE_URL=https://api.deepseek.com/v1
set GALAXY_UPSTREAM_MODEL=deepseek-chat
galaxy_person.exe --home .galaxy-person --port 18083
```

推理模型（如 `deepseek-v4.1-flash-eco`）自动处理 reasoning 空 content 重试与 JSON mode；
默认 `GALAXY_UPSTREAM_MAX_TOKENS=2048`、`GALAXY_UPSTREAM_TIMEOUT=90`。

## 包内文件

```
galaxy_person.exe         Windows x64 可执行文件（未签名；可自行从源码重建）
web/index.html            独立 Web 面板（单文件、无 CDN）
API.md                    完整 HTTP/SSE/OpenAI 兼容/DSH/扩展接口契约
README.md                 本文件
INSTALL.md                安装/配置/验证/故障排查
docs/                     概念图融合、内部架构、验收记录
SHA256SUMS.txt            文件校验和
```

## 常用入口

- 面板：`GET /`；健康：`GET /health`；状态：`GET /api/state`
- 对话：`POST /api/chat`；上下文预览：`POST /api/context`
- OpenAI 兼容：`POST /v1/chat/completions`（含 SSE）、`GET /v1/models`
- 平台接入：`POST /api/ingress/{{platform}}`（QQ/Bilibili/微信等外部平台手机门控；`generic/web/cli` 直接）
- 手机收件箱：`GET /api/phone`；`take phone` / `phone_look` / `phone_reply` / `put phone`
- L4 门控：`GET/POST/DELETE /api/l4-gate`；自我核心：`GET /api/self-core`
- 世界/动作：`GET /api/world`、`POST /api/world/act`；外部世界钩子：`POST /api/ext/world`
- 本地 Worker：`GET/POST /api/local/worker`；Outbox：`GET/POST /api/outbox`、`POST /api/outbox/{id}/deliver`

## 验证

```bat
galaxy_person.exe --selftest
```

预期 14 组 ALL PASSED（隔离 `.tmp` 临时 home）。完整 140 项 pytest / 27 项 DSH 测试与源码在完整包
`galaxy-person-plugin-{VERSION}.zip` 中；本运行时包只含运行所需文件。

## 安全说明

- 默认仅同源浏览器访问：CORS 不发跨源许可，跨源 `Origin`（含其他 localhost 页面）返回 403；非 JSON 的 POST body 返回 415；`Host` 仅接受回环/绑定主机。需要外部浏览器适配器时设 `GALAXY_PLUGIN_CORS_ORIGINS=*` 或精确来源。
- 核心人格确认/回滚/`confirmed:true` 的 core 更新与长期角色晋升需 `X-Galaxy-Admin: 1`（独立 UI 自动带；curl/适配器需自行带）；这是人工手势非密码学授权。
- 手机门控是 AI 感知门：`/api/phone?view=ai` 未拿手机时不返回内容/数量；`/api/phone` 默认观察视图仍完整可读（人类监督）。
- 回环单用户默认免鉴权；共享机器/LAN 请设 `GALAXY_PLUGIN_API_KEY`，并限制观察 API 访问。

## 说明

- 不含 API key/用户数据；`--home` 目录保存 SQLite 数据，请自行备份/清理。
- 未签名 exe，SmartScreen 可能提示；可校验 `SHA256SUMS.txt` 或从源码重建。
- Linux/macOS 需用完整包源码构建（POSIX 上游 HTTPS 未内置；本地 HTTP/mock 可工作）。
- 无内置 3D；无内置 QQ/Bilibili 协议客户端（ingress + Outbox 适配器契约）；世界为紧凑演示房间；
  外部消息受手机门控；详见 `docs/INTERNAL_ARCHITECTURE.md` 与完整包审计。
"""

HUB_INSTALL = f"""# 独立运行时安装说明（{VERSION}）

1. 解压到可写目录（例如 `D:\\galaxy\\galaxy-person-hub\\`）。
2. 双击或在终端运行：

```bat
galaxy_person.exe --home .galaxy-person --port 18083
```

3. 浏览器打开 <http://127.0.0.1:18083/>；`GET /health` 应返回 `{{"ok":true,...}}`。
4. 接真实模型：设置 `GALAXY_UPSTREAM_API_KEY` / `GALAXY_UPSTREAM_BASE_URL` /
   `GALAXY_UPSTREAM_MODEL` 后重启；或用 `config.json`（放在 `--home` 目录，勿提交/共享 key）。
5. 可选：`GALAXY_PLUGIN_API_KEY` 开启 `/api/*` 与 `/v1/*` 鉴权（面板「设置」填同一 Key）；
   `GALAXY_PLUGIN_HOST`/`--host` 改监听地址；`GALAXY_PLUGIN_PORT`/`--port` 改端口。
   外部浏览器适配器/其他源访问需设 `GALAXY_PLUGIN_CORS_ORIGINS`（`*` 或精确来源列表）；默认仅同源。
   核心人格确认/回滚等人工操作需 `X-Galaxy-Admin: 1`（面板自动带；脚本调用需自行带）。
6. 验证：`galaxy_person.exe --selftest` → 14 组 ALL PASSED。
7. 停止：Ctrl+C 或结束 `galaxy_person.exe` 进程；数据在 `--home` 目录（删除即清空）。

故障排查：
- 端口占用 → 换 `--port`；数据目录不可写 → 换 `--home` 到可写路径。
- 上游失败 → 看响应 `provider.fallback`/`warnings`；无 key 时自动 mock（正常离线模式）。
- 手机门控：QQ/Bilibili 等外部 ingress 先入手机收件箱；`GET /api/phone` 查看；AI 需
  `take phone`/`phone_look` 后才可见/触发；`put phone` 回桌重新排队。
- 本包不含源码/测试；需要重新构建或跑完整回归请用完整包 `galaxy-person-plugin-{VERSION}.zip`。
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    zi = zipfile.ZipInfo(arcname, date_time=FIXED_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(zi, data)


def add_file(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    mode = 0o755 if src.suffix.lower() in (".exe", ".sh", ".bat", ".cmd") or os.access(src, os.X_OK) else 0o644
    zi = zipfile.ZipInfo(arcname, date_time=FIXED_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (mode & 0xFFFF) << 16
    zi.file_size = src.stat().st_size
    with src.open("rb") as f:
        zf.writestr(zi, f.read())


def add_tree(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str,
             include=None, exclude=None) -> None:
    for p in sorted(src_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src_dir).as_posix()
        if include is not None and not include(rel):
            continue
        if exclude is not None and exclude(rel):
            continue
        add_file(zf, p, f"{arc_prefix}/{rel}")


def file_map_for_tree(src_dir: Path, arc_prefix: str, include=None, exclude=None) -> list[tuple[Path, str]]:
    out = []
    for p in sorted(src_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src_dir).as_posix()
        if include is not None and not include(rel):
            continue
        if exclude is not None and exclude(rel):
            continue
        out.append((p, f"{arc_prefix}/{rel}"))
    return out


def sha_sums_text(entries: list[tuple[Path, str]], prefix_root: str) -> str:
    lines = []
    for src, arc in entries:
        rel = arc[len(prefix_root) + 1:] if arc.startswith(prefix_root + "/") else arc
        lines.append(f"{sha256_file(src)}  {rel}")
    return "\n".join(lines) + "\n"


def build_full() -> Path:
    out = DIST / f"{FULL_NAME}.zip"
    root = FULL_NAME
    entries: list[tuple[Path, str]] = []

    # galaxy_plugin: source + runtime + docs, excluding build intermediates/tmp.
    def gp_include(rel: str) -> bool:
        if rel.startswith("build/"):
            return rel in ("build/galaxy_person.exe", "build/web/index.html")
        if rel.startswith(".tmp/") or "/.tmp/" in rel or rel.startswith("build/_"):
            return False
        return True

    entries += file_map_for_tree(ROOT / "galaxy_plugin", f"{root}/galaxy_plugin", include=gp_include)
    # DSH adapter (includes bin exe + bin/web).
    entries += file_map_for_tree(ROOT / "dsh-galaxy-person", f"{root}/dsh-galaxy-person")
    # Our test files only.
    for name in OUR_TEST_FILES:
        entries.append((ROOT / "tests" / name, f"{root}/tests/{name}"))
    # Docs at package root docs/.
    for src, arc in [
        (ROOT / "GALAXY_PLUGIN_ACCEPTANCE.md", "GALAXY_PLUGIN_ACCEPTANCE.md"),
        (ROOT / "GALAXY_PLUGIN_CAPABILITY_AUDIT.md", "GALAXY_PLUGIN_CAPABILITY_AUDIT.md"),
        (ROOT / "UNIFIED_PERSON_ARCHITECTURE_PLAN.md", "UNIFIED_PERSON_ARCHITECTURE_PLAN.md"),
    ]:
        entries.append((src, f"{root}/docs/{arc}"))

    generated = [
        (f"{root}/README.md", FULL_README.encode("utf-8")),
        (f"{root}/INSTALL.md", FULL_INSTALL.encode("utf-8")),
    ]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arc, data in generated:
            add_bytes(zf, arc, data)
        for src, arc in entries:
            add_file(zf, src, arc)
        # SHA256SUMS lists every packed file (except itself), incl. generated docs.
        sums = [f"{sha256_file(src)}  {arc[len(root) + 1:]}" for src, arc in entries]
        sums += [f"{hashlib.sha256(data).hexdigest()}  {arc[len(root) + 1:]}" for arc, data in generated]
        add_bytes(zf, f"{root}/SHA256SUMS.txt", ("\n".join(sorted(sums, key=lambda s: s.split("  ", 1)[1])) + "\n").encode("utf-8"))
    return out


def build_dsh() -> Path:
    out = DIST / f"{DSH_NAME}.zip"
    root = DSH_NAME
    entries: list[tuple[Path, str]] = []
    entries += file_map_for_tree(ROOT / "dsh-galaxy-person", f"{root}/dsh-galaxy-person")
    entries.append((ROOT / "galaxy_plugin" / "API.md", f"{root}/galaxy_plugin/API.md"))
    entries.append((ROOT / "tests" / "test_dsh_plugin.mjs", f"{root}/tests/test_dsh_plugin.mjs"))
    generated = [(f"{root}/INSTALL.md", DSH_INSTALL.encode("utf-8"))]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arc, data in generated:
            add_bytes(zf, arc, data)
        for src, arc in entries:
            add_file(zf, src, arc)
        sums = [f"{sha256_file(src)}  {arc[len(root) + 1:]}" for src, arc in entries]
        sums += [f"{hashlib.sha256(data).hexdigest()}  {arc[len(root) + 1:]}" for arc, data in generated]
        add_bytes(zf, f"{root}/SHA256SUMS.txt", ("\n".join(sorted(sums, key=lambda s: s.split("  ", 1)[1])) + "\n").encode("utf-8"))
    return out


def build_hub() -> Path:
    out = DIST / f"{HUB_NAME}.zip"
    root = HUB_NAME
    entries: list[tuple[Path, str]] = [
        (ROOT / "galaxy_plugin" / "build" / "galaxy_person.exe", f"{root}/galaxy_person.exe"),
        (ROOT / "galaxy_plugin" / "web" / "index.html", f"{root}/web/index.html"),
        (ROOT / "galaxy_plugin" / "API.md", f"{root}/API.md"),
        (ROOT / "galaxy_plugin" / "docs" / "CONCEPT_MAP_INTEGRATION.md", f"{root}/docs/CONCEPT_MAP_INTEGRATION.md"),
        (ROOT / "galaxy_plugin" / "docs" / "INTERNAL_ARCHITECTURE.md", f"{root}/docs/INTERNAL_ARCHITECTURE.md"),
        (ROOT / "galaxy_plugin" / "docs" / "LAYERED_MIND.md", f"{root}/docs/LAYERED_MIND.md"),
        (ROOT / "galaxy_plugin" / "docs" / "PROGRAM_DETAIL_REGRESSION.md", f"{root}/docs/PROGRAM_DETAIL_REGRESSION.md"),
        (ROOT / "GALAXY_PLUGIN_ACCEPTANCE.md", f"{root}/docs/GALAXY_PLUGIN_ACCEPTANCE.md"),
        (ROOT / "GALAXY_PLUGIN_CAPABILITY_AUDIT.md", f"{root}/docs/GALAXY_PLUGIN_CAPABILITY_AUDIT.md"),
    ]
    generated = [
        (f"{root}/README.md", HUB_README.encode("utf-8")),
        (f"{root}/INSTALL.md", HUB_INSTALL.encode("utf-8")),
    ]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arc, data in generated:
            add_bytes(zf, arc, data)
        for src, arc in entries:
            add_file(zf, src, arc)
        sums = [f"{sha256_file(src)}  {arc[len(root) + 1:]}" for src, arc in entries]
        sums += [f"{hashlib.sha256(data).hexdigest()}  {arc[len(root) + 1:]}" for arc, data in generated]
        add_bytes(zf, f"{root}/SHA256SUMS.txt", ("\n".join(sorted(sums, key=lambda s: s.split("  ", 1)[1])) + "\n").encode("utf-8"))
    return out


def verify_zip(z: Path) -> None:
    """Verify a built zip: CRC, every file's SHA-256 against its SHA256SUMS.txt,
    and no forbidden paths/secrets."""
    with zipfile.ZipFile(z) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"verify {z.name}: corrupt member {bad}")
        names = [n for n in zf.namelist() if not n.endswith("/")]
        root = names[0].split("/")[0]
        sums: dict[str, str] = {}
        for line in zf.read(f"{root}/SHA256SUMS.txt").decode("utf-8").splitlines():
            if "  " in line:
                h, rel = line.split("  ", 1)
                sums[rel] = h
        for n in names:
            rel = n[len(root) + 1:]
            if rel == "SHA256SUMS.txt":
                continue
            if rel not in sums:
                raise SystemExit(f"verify {z.name}: missing SHA256SUMS entry for {rel}")
            if hashlib.sha256(zf.read(n)).hexdigest() != sums[rel]:
                raise SystemExit(f"verify {z.name}: checksum mismatch for {rel}")
            if ".." in n.split("/") or rel.endswith(".sqlite3") or ".galaxy-person/" in n or "/.tmp/" in n or n.startswith(".tmp/"):
                raise SystemExit(f"verify {z.name}: forbidden path {n}")
            if rel.endswith((".py", ".js", ".mjs", ".md", ".json", ".yml", ".html", ".txt")) and                     __import__("re").search(rb"sk-[A-Za-z0-9]{24,}", zf.read(n)):
                raise SystemExit(f"verify {z.name}: key-like secret in {rel}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-verify", action="store_true", help="only build zips/checksums (skip zip SHA-256/path/secret verification)")
    args = ap.parse_args()
    DIST.mkdir(exist_ok=True)
    built = [build_full(), build_dsh(), build_hub()]
    # Zip-level checksum file.
    lines = []
    for z in built:
        lines.append(f"{sha256_file(z)}  {z.name}")
    (DIST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.skip_verify:
        for z in built:
            verify_zip(z)
        print("verified: zip CRC, per-file SHA256SUMS (incl. generated README/INSTALL), paths, no key-like secrets")
    dist_readme = f"""# Galaxy Person Hub · 分发包（{VERSION}）

| 文件 | 用途 | 大小 |
|---|---|---|
| `{built[0].name}` | **完整包**：独立 C++ Hub（exe+源码+Web）+ DSH 插件 + 140 项 pytest + 27 项 DSH mock + 文档 | {built[0].stat().st_size / 1048576:.1f} MiB |
| `{built[1].name}` | **DSH 插件包**：`dsh-galaxy-person/`（默认 21 / layered 11 工具+面板+随包后端）+ `API.md` + DSH mock 测试 + INSTALL | {built[1].stat().st_size / 1048576:.1f} MiB |
| `{built[2].name}` | **独立运行包（Windows x64）**：`galaxy_person.exe` + Web UI + API/文档，无需源码/测试 | {built[2].stat().st_size / 1048576:.1f} MiB |

- 校验：`SHA256SUMS.txt`（本文件同目录）与各 zip 内 `SHA256SUMS.txt`。
- 解压后先读包内 `README.md` / `INSTALL.md`。
- 包内不含 API key、用户数据、`.galaxy-person`、构建中间产物或日志。
- 重新打包：`python galaxy_plugin/scripts/package_zip.py`（在仓库根目录执行）。
"""
    (DIST / "README.md").write_text(dist_readme, encoding="utf-8")
    print("built:")
    for z in built:
        print(f"  {z}  ({z.stat().st_size} bytes, sha256={sha256_file(z)})")
    print(f"  {DIST / 'README.md'}")
    print(f"  {DIST / 'SHA256SUMS.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
