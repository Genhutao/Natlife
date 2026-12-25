# Galaxy Person Hub · 分发包（1.0.0）

| 文件 | 用途 | 大小 |
|---|---|---|
| `galaxy-person-plugin-1.0.0.zip` | **完整包**：独立 C++ Hub（exe+源码+Web）+ DSH 插件 + 140 项 pytest + 27 项 DSH mock + 文档 | 14.1 MiB |
| `dsh-galaxy-person-1.0.0.zip` | **DSH 插件包**：`dsh-galaxy-person/`（默认 21 / layered 11 工具+面板+随包后端）+ `API.md` + DSH mock 测试 + INSTALL | 1.9 MiB |
| `galaxy-person-hub-1.0.0-win64.zip` | **独立运行包（Windows x64）**：`galaxy_person.exe` + Web UI + API/文档，无需源码/测试 | 1.9 MiB |

- 校验：`SHA256SUMS.txt`（本文件同目录）与各 zip 内 `SHA256SUMS.txt`。
- 解压后先读包内 `README.md` / `INSTALL.md`。
- 包内不含 API key、用户数据、`.galaxy-person`、构建中间产物或日志。
- 重新打包：`python galaxy_plugin/scripts/package_zip.py`（在仓库根目录执行）。
