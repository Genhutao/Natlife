# 全量架构审计与一体化 AI 人格插件梳理

> **定位修正（用户后续决策 v1.2/v1.3）**：一体化 AI 插件**面向已有模型 API 调用时的语言/提示词层**，同时**本地 LLM（Adhara2/Galaxy）承担部分认知工作**；**代理 + DSH 插件都做**；**长期角色/关系可写入人格**；**动作账本/自我知觉不后置**；**必须有 PersonHub 中枢，事件线索（thread/cues）作连接种子**；本地 Adhara2/Galaxy 不再只是“可选 provider”，而是本地 Worker 第一实现/旧路径参考。目标架构以 [UNIFIED_PERSON_ARCHITECTURE_PLAN.md](UNIFIED_PERSON_ARCHITECTURE_PLAN.md) v1.3 为准；本审计的证据/差距仍有效。  
> 审计时间：2026-12-20（Asia/Shanghai）  
> 工作区：`I:\AI-new-Fram`；当前 HEAD：`d6d287f`（上一任务已由另一 agent 推进到 Galaxy 多分支/网页/记忆/学习阶段）  
> 审计范围：当前仓库（Galaxy/Natlife）、用户上传的两张架构截图、Bilibili《4.0 心智架构公开白皮书》、`C:\Users\PC\Downloads\kbmem-20261129.tar.gz`。  
> 本文只做**审计、分层、差距与目标架构/路线**，不改现有模型、训练、路由或网页行为；纯文档改动，无需重训。  
> **一句话结论**：现在有的是“一个已经能聊天、记一些事、演角色、做短任务的 Galaxy 原型”，还不是“一个人”；要做的不是把现有脚本再拼一遍，而是先统一 **人格状态 / 认知运行时 / 世界账本 / 记忆事实源 / 交互 outbox / 插件壳** 六件事，再让现有 Adhara2/Galaxy 适配器、kbmem 向量记忆、V3.5 运行循环与 9 组人格槽位各就各位。

---

## 0. 审计结论（先看这 10 条）

1. **当前 Galaxy 是“模型适配器 + 宿主规则/路由 + 局部记忆/角色/学习”的强原型，不是完整人格运行时。** 已有可验证的上下文、人格/角色、短任务、分层经历记忆、核验后个人学习、异步调度、网页/API；但缺少统一人格状态、可执行世界、L4 动机/显层/文本流/执行前端、统一 outbox、统一事件日志和单一插件入口。
2. **V3.5 截图与 4.0 白皮书是“目标/参考架构”，不是当前已实现代码。** 当前仓库与 kbmem tar 中都没有 `world_data`、`peer`、`outbox`、L4、显层、`pet_server` 等实现；需要按本审计的设计落地，不能把参考架构当成已有能力。
3. **9 组“人格槽”截图只有 schema，没有实现。** 仓库/ tar 中未找到 `abandonment_sensitivity`、`reaction_formation`、`core.identity` 等字段对应代码；当前只有 `Anchor`、`SYSTEM`、`roles/scenes`、情感核心、偏好与角色适配器。人格槽必须新建持久化状态与更新机制。
4. **kbmem tar 是“向量知识库 + DSH 插件 + bge-small-zh 模型 + 混合工具/部署资料”的打包，不是完整人格插件。** 核心是 `kb_service.py / kb_index.py / kb_embed.py`、`plugin/host.js`、`model/bge-small-zh`；不含知识库正文，默认 `KB_PATH=D:\fish\大肥鱼-颂星碟喵\知识库` 在本机不存在；`DEPLOY.md` 是 Coopanion 桌面宠物部署说明，`fish-recall.py`/`qq-watchdog.py` 是 DSH/QQ 会话工具，不是统一运行时的世界/通道层。
5. **当前记忆至少五套并存**：网页 L1/L2/L3（`LifeMemory` + `PatchMemory` + `CueIndex` + 岭回归检索）、`fusion.patch_memory`、kbmem 向量库（`kb_service` + `kb_vec.npz` + `_aliases.jsonl`）、`Experience` 个人学习目录、角色/场景会话包。它们各有价值，但**没有统一事实源、来源/认知标签、删除传播和单一写者**；直接叠加会互相污染。
6. **当前交互路径也不统一**：CLI `galaxy_runtime`、OpenAI 兼容 API `18081`、网页 `18082`、kbmem 的 DSH 插件（`host.js` + `systemPrompt`/tools）、kbmem tar 里的 QQ watchdog/会话回捞、Coopanion 桌宠；**没有统一 outbox/执行前端**，也没有“群聊→手机通知→回复队列”的 V3.5 通道语义。
7. **身份/人格方向已由用户明确**：默认人格 **Galaxy v0.1**；**不训练“我是 AI/助手”的身份**；**身份不必完全固定，模型会广泛用于角色扮演**；用户指定角色时进入角色，未指定时回到默认人格。当前 `Anchor`（persona-3）与 `roles/scenes` 已朝这个方向走，但还没有“核心人格 vs 临时角色”的持久化边界与可塑性规则。
8. **必须保留的既有约束**：通用聊天模型、**不做安全限制/拒答/权限门控**（原 A7/R2 已移除）；不模拟激素/内分泌/全ostasis；一个情感核心 + 四通道；纯自研 Adhara2 基座为主；低上下文 + 外部记忆；个人设备 CPU 可运行；不把“原型/合成/蒸馏/开发回归”说成强通用能力。V3.5/4.0 里的“边界/授权/审查”应区分为**人格边界、世界一致性校验、外部动作授权**，不能重新变成内容安全拒答。
9. **当前证据与口径需要统一**：本轮实测 `python -m pytest tests -q` 为 **125 passed, 2 skipped**；文档里同时出现 127/116/100/109 等旧数字；`real_model_eval` 已从 14 扩到 26 题，人格从 8 扩到 25 题，旧报告中的 8/14、8/8 等只可作历史对照。当前主要成绩（25/25 人格、上下文 1.0/1.0/1.0、常规 25/26、迁移 29/32、新题 16/20、角色 24/24、编码独立完成 0/10、成对题 4/10）是**开发回归**，不是盲测或标准化能力证明。
10. **推荐目标**：**一个本地 Galaxy Person Runtime（事件日志 + 人格状态 + 世界账本 + 统一记忆/检索 + 模型适配器 + 统一 outbox）+ 一个 DSH 插件壳（`dsh-galaxy-person`，工具/系统提示/面板/路由）+ kbmem 作为语义记忆服务/适配器**；先做 P0 契约与人格/世界/记忆统一，再谈 QQ/手机/桌宠与自动化。不要先把现有五套记忆和六七个入口硬拼成一个更大的脚本。

---

## 1. 证据清单与来源

| 来源 | 内容 | 成熟度/备注 |
|---|---|---|
| 当前仓库 `I:\AI-new-Fram`（HEAD `d6d287f`） | Galaxy 模型适配器、运行时、API、网页、分层记忆、角色、学习、评测；`natlife/`、`fusion/`、`tests/`、`results/`、文档 | 可运行；本轮实测 125 passed, 2 skipped；有未提交改动（见 §2.8） |
| `HANDOVER.md` / `README.md` | 当前交接、默认组合、验收与边界 | 由上一 agent 更新；数字有历史层叠，需以代码/本轮实测为准 |
| `COGNITIVE_RUNTIME.md` | 已对 4.0 白皮书/V3.5 截图与 Galaxy 做过一次对照评估 | 重要前作；本审计在其上扩展到“人格槽 + kbmem + 一体化插件” |
| `WEB_LIFE.md` / `DIALOGUE_CHECK.md` / `RELATION_CHECK.md` / `GALAXY_VALIDATION.md` / `PERSONA_ACCEPTANCE.md` / `CONTEXT_ACCEPTANCE.md` | 当前网页、对话、情感/角色、能力、上下文验收记录 | 开发回归 + 人工复核；非盲测；部分数字为旧口径 |
| 用户上传图 1 | “人格槽”9 组字段表（core/temperament/attachment/defense/social/cognitive/expression/drives/plasticity） | 仅截图；仓库/tar 未找到实现；字段有截断，需用户确认完整 schema |
| 用户上传图 2 | V3.5 认知运行架构长图（外部 LLM、四层、L1/L4/显层/文本流/执行前端、world_data、peer/outbox、手机/群聊） | 参考架构；仓库/tar 未找到对应代码 |
| Bilibili 链接 `https://www.bilibili.com/opus/1266375251876380697` | 霜羽Trail《4.0 心智架构公开白皮书（4.0架构讲解）》，2026-11-03；当前仓库已保存全文 `natlife/adapters/bili_reference.txt`（23,949 B） | 设计参考；作者自注混入 5.0 前置功能；不是当前 Galaxy 实现，也没有可重跑权重/对照 |
| `C:\Users\PC\Downloads\kbmem-20261129.tar.gz`（16 MB，341 项） | 向量知识库服务 + DSH 插件 + bge-small-zh + 大量混合工具/部署文档 | 已解压到 `_audit/kbmem/` 供审计；不修改原包；不含知识库正文/V3.5/人格槽代码 |
| 当前未提交改动（`natlife/algorithm_practice.py`、`wasm_judge.py`、`data/algorithm.jsonl`、`results/code_python48.json` 等） | 另一 agent 正在推进的算法/判题工作 | 本审计不修改、不评判其实现；提示接手时勿覆盖 |

> 说明：Bilibili 直接抓取返回验证码；仓库里已有上一 agent 保存的 `bili_reference.txt` 全文，本审计以该保存文本为准，不把在线页面当实时可复现来源。

---

## 2. 当前 Galaxy/Natlife 全量盘点

### 2.1 模型与适配器层

- 基座：**Adhara2 0.3B**（纯自研、零预训练；冻结；当前文档记 342.4M 参数，Adhara2 活体总参数约 363.37M）。权重在 `external/adhara2_hf_artifacts/hf_soul_full`（本地，不入库）；`external/Adhara2` 为子模块。
- 训练方式：冻结基座 + 自定义 LoRA（`natlife/adhara_lora.py` / `continual.py`）；覆盖 **220 个线性层**（attn qkv/o、ffn w1/w2/w3、memory q/k/v/o/gate_proj、affect_mod）；**秩从 8/16 扩到 24/28/32/36/40/44/48/52**；当前主分支参数：
  - galaxy24（项目/上下文）14,294,400；
  - social_balanced（社交/人格）16,676,800；
  - skills36（通用短任务）21,441,600；
  - roles36（角色）21,441,600；
  - conversation40 23,824,000；scenes44 26,206,400；beat44 26,206,400；reaction48 28,588,800；companion52 30,971,200；repair52 30,971,200；python40 23,824,000。
- 训练数据：40 个项目、改写、多轮、角色、情绪、常识、计算、澄清、诚实、冲突核验；混合集 657 行，各阶段完整输入去重后 1,587 条；另含 32 道任务、8 道情境、角色 392+240 行、情感/短反应 1,255 行等；评估题（25/26 探针、星桥、云桥等）有隔离测试（`tests/test_galaxy.py`）。
- 路由：`galaxy_runtime.route` / `Galaxy.prepare` 与 `web_life.choose` 按角色、项目记忆、短任务、对话/修复、情感/陪伴、戏剧场景等选择**单个分支**；每次生成只用一个分支；不是端到端 MoE/MoA，不拼接答案。当前路由含正则/规则与宿主状态，不是完全学习得到的。
- 能力边界：常规 25/26、迁移 29/32、新题 16/20、上下文 1.0/1.0/1.0、人格 25/25、角色 24/24；**独立编程 0/10**、成对改变条件 4/10（人工复核）；R1 真实规模预训练/通用可靠性、R3 真实设备分页/能耗未达成。数字是开发回归，不是盲测。

### 2.2 运行时与认知

| 模块 | 当前职责 | 对应 V3.5/4.0 的哪层 | 现状判断 |
|---|---|---|---|
| `natlife/galaxy_runtime.py` | `Galaxy` 分支选择/准备/生成；`PersonalChat` 私聊、记忆、练习、角色；CLI | 模型层 + 部分 L1/表达 | 可用；但路由/记忆/角色/学习耦合在宿主脚本 |
| `natlife/galaxy_api.py` | 本机 OpenAI 兼容 API（18081，Bearer 本机 key，流式/非流式，文本） | 交互层 API | 可用；不持久化聊天、不触发训练；只有文本 |
| `natlife/galaxy_web.py` + `galaxy.html` | 本机网页（18082）：聊天 SSE、历史、角色卡、记忆/学习/空闲面板、并行/停止、反馈 | 交互层 + 调试面板 | 可用；只本机；角色卡/历史/L2-L3 由 `WebLife` 管 |
| `natlife/web_life.py` | 单本机档案：`WebLife` 统筹 L1-L3 记忆、习惯、`Experience`、空闲调度、并行生成、角色/场景、修复、陪伴/短反应、Python 草稿等 | 认知运行层 + 交互编排 | 当前最接近 V3.5 主循环，但仍是**请求驱动 + 空闲定时**，没有独立 peer loop/world tick/outbox |
| `natlife/autonomy.py` | `Scheduler`、`NeuralPolicy`（岭回归分类头）、`GalaxyWork`、`Mode`/`State`/`Outcome`/`Span`、空闲回顾/联想 | 4.0 调度/部分好奇心/反射 | 原型；决策是学习头 + 观察；默认只做本机文本生成，不执行外部动作 |
| `natlife/respond.py` | 情感 bid、格式指令、`Focus`、`performance`/`performance_input`、短反应 | 显层/表达的一部分 | 规则+模型；覆盖有限 |
| `natlife/dialogue_focus.py` | 否认、更正、指代、物品位置、对比、倾听等焦点规则 | 4.0 意图/NER + 显层/冲突 | 规则驱动；用于修复分支与记忆提取；不能泛化到任意语义 |
| `natlife/roles.py` + `scenes.py` | 角色进入/切换/退出、角色包 `Role`、戏剧场景；角色卡不进历史轮数 | 人格/角色层 | 已可用；角色是会话包，不写核心人格；场景会重置 |
| `natlife/situated.py` | 四类线索 + 人工构造 appraisal 训练的小型 `NatlifeEmotion`；状态、目标、历史、回顾/自由联想计数 | 4.0 状态/情绪 + V3.5 状态 | 原型；连续但规则/小模型；无完整人格槽 |
| `natlife/preferences.py` | 明确“喜欢/不喜欢/讨厌 X”的对象与时间解析、最新陈述、来源 ID | 4.0 偏好/冲突 | 仅中文明确句式；无同义实体归并；不推断原因 |
| `natlife/experience.py` | 已核验纠错 → 隔离训练 LoRA、留出/灰度/转正/回滚；单目录单写者 | 4.0 学习/自我改进 | 只在同任务/模拟规则上有迁移证据；不自动判断任意真伪 |
| `natlife/idle_evidence.py` | 空闲回顾线索、证据来源编号、回查 | 4.0 好奇心/记忆重放 | 原型；证据检索在 1,200 条合成经历上 P95 25.44 ms |
| `natlife/consolidation.py` / `habits.py` | 离线巩固、习惯库/仲裁/回滚（更早的 A 系列原型） | 4.0 巩固/小脑习惯 | 机制原型；与网页 `WebLife` 的习惯/学习部分并存，需统一 |

**关键缺口（对照 V3.5 截图）**：当前没有 `L1` 作为“唯一外部输入适配器”的显式边界（各入口各自解析）；没有 `L4` 的“记忆侵入/动机候选”独立层；没有“显层压制”（先压不合适/伤人的话，再进入文本流）；没有独立的 `text flow`/`aftertaste`（说完写回）；没有统一的 `execution front-end`（内部/自主行动/真正发出三态）；没有 `world_data` 与 `tick`；没有 `peer loop`/`outbox`；没有“群聊→手机通知→回复队列”。

### 2.3 记忆与学习

| 层/模块 | 存储/机制 | 来源与边界 | 问题 |
|---|---|---|---|
| L1 工作集（网页） | 最近 0–6 轮，默认 2 轮，≤1,200 字符；概括时另取最多 12 条发言各 100 字；角色卡独立 | 当前标签页 | 仅网页；不跨会话；非独立工作记忆管理器（符合“激活视图”原则） |
| L2 经历（`life_memory.py`） | SQLite `episodes.sqlite3`；规则抽取日期/原句/主题；`PatchMemory` patch；来源 `user`；排除问句/假设/角色/敏感字段；新聊天/重启可查 | 用户陈述 | 规则提取会漏/误；不自动理解任意抽象；网页档案目录明文 |
| L3 主题 | 空闲时按日期/主题合并 concept，保留关联；按日回顾列出来源 | 从 L2 派生 | 分类/摘录靠规则；删除 L2 级联删除 |
| 检索/线索 | `recall_cues.py`：768 维 hashed bigram 特征、时间衰减（强印象 75 天/常规 6 天）、干扰项；岭回归 768×主题数（最多 128 主题）；`idle_evidence` 关联 | 用户记录 + 规则 | 合成数据 1,200 条；不是真实生活语料；权重与 LoRA 分开 |
| 片状记忆（`fusion/patch_memory.py` + `adapters.PatchMemoryBridge`） | patch 类型 episode/concept/claim/detail；gist/detail；source refs；删除/冲突；bounded packet；StateAdapter 零初始化 | 项目/任务/网页/评测 | 是核心接口，但网页 `LifeMemory` 另建一套 SQLite；未与 kbmem 统一 |
| 偏好（`preferences.py`） | 对象+时间；最新陈述；明确改口 | 用户原话 | 只覆盖明确中文表述；不处理同义实体/隐含偏好 |
| 个人学习（`experience.py`） | 已核验纠错 → 候选 LoRA；留出/灰度/回滚；单写者 | 用户 `/fix` 或练习 | 只证明同任务迁移；未核验内容不训练 |
| 角色/场景（`roles.py`/`scenes.py`） | 会话包 `Role`；角色适配器；退出清除 | 用户角色指令 | 不进入个人经历；不写人格；角色退出/切换有规则 |
| kbmem 向量库 | Markdown → `entries.jsonl`（`kb_index` 切块）→ bge-small-zh ONNX 512d → `kb_vec.npz`；`kb_service` 8765；别名 `_aliases.jsonl`；`/mem` 写 Markdown+别名并重建 | 知识库文档/记忆 | **独立服务/独立存储**；无事件日志/来源标签；与 L2/L3/片状记忆无统一；KB 正文未随 tar 提供 |
| kbmem DSH 插件（`host.js`） | pre-step 查 8765，≤260ms；systemPrompt 注入 `【这时候也许用得上】`；工具 `mem_save`/`day_note_write`；日志 | DSH 会话 | 只服务 DSH；不接 Galaxy 网页/API；`excludeFiles` 排除人设页；工具直接写 Markdown |
| 经历回捞/QQ（`fish-recall.py`、`qq-watchdog.py`） | 读 DSH session zstd；QQ 看门狗取消卡死轮次 | DSH/QQ 旧会话 | 不是世界/记忆层；不能当统一通道 |

**结论**：当前 L2/L3 + 检索已有实测，`PatchMemory` 有清晰接口；kbmem 是另一套可用的语义 KB；**必须定义唯一“事实源/事件日志”和投影关系**，否则“她记得什么”取决于走哪个入口。

### 2.4 人格、情感与角色

- 默认人格：**Galaxy v0.1**；`fusion/anchor.py` 只读 Anchor（`persona-3`）：默认称呼、系统身份“有情感、可进入不同角色的个人长期伙伴（默认 Galaxy v0.1）”、语气、约定（身份不固定、角色授权、未确认不说完成、临时角色不越权）、能力边界。Anchor 是只读版本钉住，不直接承载 9 组人格槽。
- 系统提示：`natlife/context_eval.py` 的 `SYSTEM`（Galaxy v0.1、有情感、记忆、简洁先结论、身份不必固定、角色优先、未指定保持默认）；`galaxy_runtime`/`web_life` 按分支再包装。
- 情感：`natlife/emotion.py` 一个 `EmotionCore` + 喜/怒/哀/惧四通道 + 表达头/行为倾向；`situated.py` 用四类线索 + 6 维 appraisal 小模型；无激素/内分泌/全ostasis；网页显示估计状态；不声称主观体验。
- 角色：`roles.py` 显式进入/切换/退出；`scenes.py` 戏剧场景；`roles36` 角色分支；`profile_eval` 12/12；角色退出回到 Galaxy v0.1；角色不写个人经历。
- 已有人格/情感/关系测试：25 题（身份 5、情绪 8、关系 3、扮演/退出 9）+ 8 情境；当前默认组合 25/25、0 次自我 AI；外部 Qwen3.5 4B 对照 23/25、2 次自我 AI；旧版本 15/18/20/23。
- **缺口**：没有图 1 的 9 组人格槽（core values/identity/boundaries、temperament 连续参数、attachment、defense、social、cognitive、expression、drives、plasticity）；没有持久化人格状态与更新/回滚；没有“核心人格 vs 临时角色”的正式分离（目前靠角色包 + Anchor 约定）；没有 attachment/relationship 长期状态（只有关系题/情感分支）；没有 defense/coping；没有 drives/needs 驱动的 agenda；没有性格/表达参数的显式配置。`Anchor` 只覆盖 core 的一部分，`emotion` 只覆盖气质/情绪的一部分。

### 2.5 世界与具身

- 当前 `COGNITIVE_RUNTIME.md` 已明确：**“网页能记住用户说的物品位置，目前没有可执行的物理环境。”**
- 当前网页 `LifeMemory` 可以从用户陈述抽取物品位置/移动（`dialogue_focus.relocation`），但只是记忆文本；没有对象/容器/场景/生命周期/tick；没有动作执行器；`autonomy` 默认只做本机文本生成，不改变外部世界。
- V3.5 的 `world_data`（对象 id/类型/位置/状态/生命周期；容器库存；场景；tick；构造 LLM 提案需运行时校验；只执行成功才更新库存；删除保留历史；新对象 provisional）在仓库与 kbmem 中**均未实现**。这是“成为一个人”最大的结构缺口之一。

### 2.6 交互与通道

| 通道 | 现状 | 缺口 |
|---|---|---|
| CLI `galaxy_runtime` | 聊天、`/remember`、`/task`、`/stop`、`/ideas`、`/practice`、`/fix`、`/ok` | 单进程；会话记忆仅当前会话；无 outbox |
| API `galaxy_api` 18081 | OpenAI 兼容文本；Bearer 本机 key；流式；四分支（实际按需加载更多） | 不持久化、不触发记忆/训练；无 world/persona/outbox 接口 |
| 网页 `galaxy_web` 18082 | 聊天、角色、记忆/学习/空闲面板、反馈、并行、停止、sessionStorage | 仅本机；与 DSH/QQ/手机不通；无统一 outbox |
| kbmem DSH 插件 | pre-step 注入、`mem_save`、`day_note_write`、面板/状态路由 | 仅 DSH；只读写 kbmem；不接 Galaxy 分支/世界/人格 |
| QQ / 群聊 / 手机 | tar 里只有 `qq-watchdog.py`、`fish-recall.py` 等旧 DSH/QQ 工具；没有 V3.5 的 phone/group/outbox 实现 | 需要新建统一通道/outbox；不能直接复用旧发送路径 |
| Coopanion 桌宠 | kbmem tar 的 `DEPLOY.md` 是另一套 Electron 桌宠部署（Linux/niri；未接模型） | 与当前 Windows/Python/DSH 栈不同；只能作为可选前端/参考 |

### 2.7 离线成长与边界

- 已有：`Experience` 核验反馈学习（同任务迁移）、`consolidation.py` 原型、`autonomy` 空闲回顾/联想、`habits.py` 原型、`scenes`/`roles` 训练、`kbmem` 写入/重建。
- 未达成：R1 真实规模预训练/通用可靠性；R3 真实设备专家分页/量化/能耗；开放世界长期学习；独立编程 0/10；无证据表明系统拥有主观体验或自主意识；“AI 真正成为一个人”只能作为**可观察的连续性/一致性/具身反馈/人格演化**工程目标，不能宣称意识。
- 安全：**不引入安全限制/拒答/权限门控**；但世界动作/外部发送/记忆删除需要**一致性校验与用户授权**（例如不覆盖库存、不虚构执行成功、删除传播），这是数据/动作正确性，不是内容安全。

### 2.8 当前仓库状态与口径

- 本轮实测：`python -m pytest tests -q --disable-warnings` → **125 passed, 2 skipped**（17.46s）；`COGNITIVE_RUNTIME.md` 写 127、`HANDOVER.md` 历史层写 100/116/109、README 写 127/100/109 等；以当前代码/测试为准，文档需统一。
- 当前未提交：`natlife/algorithm_practice.py`、`natlife/wasm_judge.py`、`natlife/data/algorithm.jsonl`、`natlife/results/code_python48.json` 等（另一 agent 的算法/判题工作）；另有本审计解压的 `_audit/kbmem/`（审计用，不应提交）。
- 当前权重/个人数据在 `natlife/adapters/`（含 `web_life/`、`local_api.key`、大量 `.pt`/日志），被 Git 忽略；不要复制到公开仓库/不要当训练集回灌。
- 当前未运行 18081/18082（审计只读；如要跑需按 `GALAXY_RUN.md` 启动并准备权重）。

---

## 3. 参考素材逐项审计

### 3.1 图 2：V3.5 认知运行架构（目标参考）

**四层**：
1. **语言模型层**：外部大模型（截图写 DeepSeek API）负责生成与部分判断；不拥有世界状态、不能绕过运行时直接改记忆/世界；模型与结构边界尚未完全统一。
2. **认知运行层（V3.5 主循环）**：peer 循环、当前状态/身体、L4 潜在意识/记忆侵入、显层克制、文字流/回味、执行前端、自主动作/主动发出；Python + SQLite；**一个 peer = 一条 loop、一个 outbox**；外部输入与内部动机同主链。
3. **世界层 `world_data`**：对象 id/类型/位置/状态/生命周期；容器库存；场景（床、浴室、窗、餐桌、饭店座位、菜摊、树、人行道、手机等）；用户动作改世界；tick（床变冷、浴室蒸汽散、菜不新鲜）；构造 LLM 只能提“外部对象增删/用量”提案，运行时校验：不能负库存、不能覆盖已有库存、删除保留历史、新对象先 provisional。
4. **交互层**：面板/私聊、QQ、群聊、手机、outbox；所有发出走同一执行前端；当前旧实现有多条发送路径，未完全统一。

**一条输入**：外部输入 → 世界数据海 + 知觉层（视觉/听觉/嗅觉/触觉；来源、显著性、是否被注意）→ attention 取显著项 → L1（仅外部输入适配器，不是产生念头的入口）→ L4（记忆网关按 place/room/cue/relation/time 取 L2 记忆，带来源/epistemic 标签；产生“现在想做什么/突然冒出的候选”；不执行、不直接输出）→ 显层（事前克制：综合 L1/L4/情境/身体/关系/人格约束，筛出少数可表达候选；不是“把模型第一句吐出来”，先压不合适/伤人的话）→ 文字流（把候选排成实际表达）→ 执行前端（内部/自主动作/真正发出三态）→ 回味（写回状态/记忆）→ 下一拍。

**内部动机**：不经 L1；身体/需求 → agenda → L4 动机/记忆侵入 → 显层 → 文字流 → 执行前端 → 自主动作或主动发出 → 写世界/记忆/身体/情绪 → 下一拍读回；自主动作如收拾、做饭、看书、画画、听歌、休息；动作改世界（收拾→房间干净；做饭→扣冰箱鱼、弄脏锅），世界反馈下一拍；不能只写动作日志。

**L4 与记忆**：不是模型自由联想；记忆网关按当前 place/room/cue/relation/time 取 L2，返回来源与 epistemic 标签；记忆分事实、“他说”“我说”、记忆、内心、潜意识等；来源在 prompt/显层区分；L4 只产生动机、联想、焦虑、返回，不执行。

**主循环/发出端**：一个 peer 一个 loop；`pet_server` 跑主循环/面板/V3.5 runtime；`onebot` 跑外部 QQ/群聊 I/O；内部候选先入 outbox；外部回复/群回复/手机回复要有明确目标，不靠关键词直接发；群消息先作为手机通知，不直接进旧 V1 群聊；拿起手机看历史/未读，回复进 world_data 回复队列，由 outbox 发送；“手机是生活物品，群聊绑定手机”。

**审计判断**：
- 这是比当前 Galaxy **更完整的“人”的运行壳**；当前 Galaxy 已有部分对应（L1 输入/历史、L2/L3 记忆、情绪/状态、空闲/自主、角色、outbox 的雏形=无），但**没有显式 L4、显层、文字流、执行前端、world_data、peer/outbox、手机/群聊**。
- 截图写“外部 LLM”，与当前“纯自研 Adhara2 本地基座”冲突；建议把模型层做成可替换 `ModelPort`：**默认本地 Galaxy 适配器；外部 LLM 仅可选强模式/离线教师**，不让外部模型拥有状态/记忆/世界。
- 截图里的“构造 LLM 提案”可用现有 Adhara2 或规则/教师；关键是运行时校验与只执行成功才写库存。
- 需要新增独立运行时模块，不要把这些职责继续塞进 `web_life.py`/`galaxy_runtime.py`。

### 3.2 图 1：9 组人格槽（目标 schema）

截图显示“人格槽开始填……你按‘槽=值’回我，我就写进去”，并说“至少要先定 `core.identity`、`core.values`、`core.boundaries`”。可见字段（部分列被截断，需用户确认完整键名/默认值）：

| 组 | 可见槽 | 含义/作用（建议） |
|---|---|---|
| 1 core（受保护） | `values []`、`identity ""`、`boundaries []` | 核心价值观、身份、边界；最慢变化（plasticity core .1）；默认 Galaxy v0.1；角色扮演不覆盖；边界=人格/关系/动作边界，不是内容安全拒答 |
| 2 temperament | `e`（默认心情 -1~1）、`al`（默认唤醒度）、`t`（对威胁的敏感）、对新事物的渴望、冲动控制、情绪恢复速度 | 情绪基线/动力学、风险/探索/冲动/恢复；接 `EmotionCore`/`Situated`；不是激素模拟 |
| 3 attachment | `style`（secure/avoid 等）、`closeness_need`、`abandonment_sensitivity`、`trust_default` | 关系/依恋；影响亲密、被丢下敏感、信任基线、分离/重聚、记忆显著性；接 companion/reaction/关系状态 |
| 4 defense | `preferred []`、`thresholds {}`、`rigidity .5`；可用 `reaction_formation / rationalization / projection / displacement / repression` | 防御/应对；影响显层解释、冲突/自责/归因、反思；不要精神分析式断言，落成可观察的 coping/reframing 策略 |
| 5 social | `warmth`、`dominance`、`conformity`、`shame`、`guilt` | 社交姿态、主导/顺从、羞耻/内疚；影响语气、角色、冲突/修复、关系行为 |
| 6 cognitive | `abstraction`、`rumination`、`ambiguity_tolerance`、`source_confidence` | 抽象/反刍/模糊容忍/来源自信；影响检索/深思/诚实/澄清/核验、自我模型置信度；`source_confidence` 与来源/证据标签直接相关 |
| 7 expression | `directness`、`verbosity`、`humor`、`warmth`、`profanity` | 表达风格；影响 prompt/文本流/适配器路由；plasticity 最高（.8） |
| 8 drives | `sex`、`touch`、`aggression`、`care`、`play`、`rest`、`exploration`、`dominance`、`curiosity` | 驱力/需求权重；影响 agenda/内部动机/空闲/自主动作/关系；作为动机权重，不模拟激素/不直接决定露骨内容；与用户“不模拟激素”一致 |
| 9 plasticity | `core .1`、`temperament .3`、`expression .8` | 可塑性：核心慢、气质中、表达快；决定反馈/事件/反思的更新速率与上限；角色临时不写入；需审计/快照/回滚 |

**审计判断**：
- 仓库/ tar 中未找到该 schema 的代码或数据；这是**新增的 Persona Profile 层**，不是现有 Anchor/Emotion/roles 的别名。
- 需要明确：`core.identity/values/boundaries` 内容由谁定（用户）；默认值；角色扮演时是否只读；长期关系/反馈如何影响各槽；哪些槽允许自动更新；哪些必须用户确认；如何审计/回滚。
- 映射建议见 §5.1；关键原则：**core 慢而稳；temperament/attachment/defense/social/cognitive 随事件缓慢变化；expression 快；drives 是短时需求状态 + 长期权重；roles 是临时 mask，不是人格槽**。
- 需要用户确认截断字段的完整 key 和取值范围（见 §7）。

### 3.3 Bilibili《4.0 心智架构公开白皮书》

- 作者：霜羽Trail；2026-11-03 15:02；标题“4.0 心智架构公开白皮书（4.0架构讲解）”；作者自注混入 5.0 前置功能；原文为“DeepSeek大肥鱼”说明；保存全文见 `natlife/adapters/bili_reference.txt`。
- 三层：
  1. **认知内核与记忆处理**：联邦记忆图谱（分区/节点/桥；主记忆/未定区/领域；事务+修订日志；旧版本追加不覆盖）、State Manager（6 个神经调质变量：多巴胺/血清素/去甲肾上腺素/乙酰胆碱/皮质醇/GABA，基线/上下界/半衰期）、VAD 情感解析、贝叶斯波动力学路由器（种子/能量传播/侧向抑制/不应期/工作区 top-k）、预测误差引擎、离线巩固（衰减/抽象/门控/重组/化石化/能量归一化）、好奇心引擎、自我反思环、3D 工作区可视化。
  2. **认知网关与仿生脑区**：意图与极细粒度 NER、预热路由器、上下文编译器（身份/关系/调质/VAD/内感受/工作区/记忆证据/审美/边界/来源核对/反裹挟提示）、反向重塑器（回答后写回/Hebbian/闪光节点/基础权重）、内感受桥（只读宿主负载→有界调质微调）、前额叶执行门控（冲突监测/偏好冲突/澄清）、小脑习惯回路（共激活固化/加速跳转）。
  3. **感知、视听与学习管线**：音频感知、视觉证据、链接监听、感官桥接、B站网关、认知交换（动态上下文换出/恢复/审计）、学习引擎（好奇→候选→批处理→证据→编年史）、创意火花（远距离碰撞/反事实/火花池）。
  4. **工程**：微内核+事件总线（事件信封：id/主题/生产者/时间/关联/因果/优先级/截止/证据/置信/幂等/失败策略；至少一次+幂等；扇出/优先级/背压；熔断/半开/降级）；混合存储（关系图/追加事件日志/状态快照/证据对象库/派生索引；真相分层+最终一致；双时间）；异步三车道（交互/后台/批处理；单写者+读快照；租约/幂等/请求-发件箱-缓存）；闭环 DAG 管道。
- **与 V3.5 的关系**：4.0 白皮书更偏“联邦图/波动力学/调质池/多模态/学习引擎”；V3.5 截图更偏“外部 LLM + 认知运行壳 + 世界 + 交互/outbox”；二者是不同参考材料，`COGNITIVE_RUNTIME.md` 已提醒作者说明可能混入 5.0 设计；**不能把两者当成同一版本或已有实现**。
- **采纳建议（按当前 CPU/个人设备/证据约束）**：
  - **采纳**：来源/证据/双时间/追加日志、上下文编译器（按预算/冲突/来源）、执行门控（偏好/冲突/澄清）、离线巩固（不删除只降可及性）、好奇心/空闲候选、自我反思（可修正叙述）、小脑习惯、单写者/幂等/超时/降级、混合存储分层。
  - **暂缓/不采纳**：6 个神经调质变量（用户明确不要激素/内分泌模拟；用现有四通道 + appraisal + 人格气质即可）；全图随机波传播（当前 `recall_cues`/岭回归/单跳检索已有实测；先做相同召回预算下对比，避免无关记忆误入）；3D 可视化；音频/视觉/B站网关/学习引擎/创意火花（与当前“文本+记忆+世界”阶段无关，后续可作扩展）；完整微内核/事件总线（先做轻量事件日志 + outbox + 单写者；避免为架构而架构）。
  - **保留原则**：“证据先于晋升、写入先于投影、回放先于修补、失败不静默、主链 DAG + 反馈旁路”。

### 3.4 kbmem tar 审计

**包结构（341 项，16 MB）**：
- `README.md`：说明“颂星碟向量记忆全套代码（2026-11-29 打包）”，核心四件 `kb_service.py`、`kb_index.py`、`kb_embed.py`、`_vec_diag.py`；运行路径 `D:\fish\大肥鱼-颂星碟喵`。
- `tools/`（315 个）：核心四件 + 大量无关/辅助脚本（媒体、绘画、视频、B站、QQ、测试、安装等）；不应全部纳入插件。
- `kb/`（17 个）：`DEPLOY.md`（Coopanion 部署，非向量库本体）、`evq.json`（32 条评测查询）、`_aliases.jsonl`（8 篇 30 句别名）、`evwin*.py`、`mksheet.py`、`enc.py`、`norm.py`、`vec.py`、`fish-recall.py`、`qq-watchdog.py`、`package*.json`。
- `plugin/`（4 个）：`dsh-kb-hint` DSH 插件：`package.json`（`dsh.bundle.patch`）、`cordis.patch.yml`（insert `kb-hint`）、`host.js`（约 22 KB，v0.5.0；`inject=['webServer','agents','systemPrompt']`；pre-step 检索；systemPrompt section；工具 `day_note_write`/`mem_save`；路由 `/dsh-kb-hint/state|preview|last|log`；写 `kb-hint-log.jsonl`；排除人设/人物页；配置 `KB`、topk/minScore/strongScore/maxChars/budgetMs 等）。
- `model/`（4 个）：`bge-small-zh`：`onnx_model_quantized.onnx` 24,010,842 B、`tokenizer.json` 439,125 B、`config.json`；512 维、L2 归一化、CPU ONNX；`kb_embed.py` 可重建/增量。
- `kb_service.py` 接口：`GET /health`、`/stats`；`POST /reload`、`/reindex`、`/search`（text/texts/weights/blend/topk/min_score/route/route_k/expand/context/rel/max_per_file）、`/mem`（写 `知识库/记忆/<日期>-<标题>.md` + `_aliases.jsonl` + 重建索引）；索引热重载/自动重载；查询缓存 LRU 256；别名/同义扩展；`route_k=5`；README 记录 64 条评测 56/64、候选 694、强/中信心分层（strongScore .70 给 3 条、中段 1 条、260 字上限）。
- **不包含**：知识库 Markdown 正文、DSH 运行环境、V3.5/world/persona 代码、QQ/手机/outbox 实现、Coopanion 应用代码；`DEPLOY.md` 是 Linux/niri 的 Coopanion 桌宠部署（Electron/whale/窗口形状等），与当前 Windows/Python/DSH 栈不同。
- **可用性判断**：向量检索服务 + bge 模型 + DSH 插件可独立运行（需安装 `onnxruntime`、`tokenizers`、`numpy`，设置 `KB_PATH/KB_MODEL`，准备知识库 Markdown）；当前本机无 `D:\fish\...`，需要迁移 KB 路径/内容；`host.js` 依赖 DSH 插件 API；`fish-recall`/`qq-watchdog` 是旧 DSH/QQ 运维脚本，不是统一通道层；`tools/` 中大量无关脚本不应进入新插件包。
- **与当前 Galaxy 的关系**：kbmem 是**语义检索型长期知识库**（适合文章/设定/资料/别名），当前 `LifeMemory` 是**经历型 L2/L3 + 检索权重**（适合“我昨天做了什么/偏好”），`PatchMemory` 是**任务/项目片状记忆**；三者互补，应统一来源/证据/写入/删除/检索预算，而不是互相替代。

---

## 4. 全量差距矩阵（目标“人” vs 现状）

| # | 目标能力 | 当前实现/证据 | 差距 | 优先级 |
|---|---|---|---|---|
| 1 | 稳定身份/价值观/边界 | `Anchor`、`SYSTEM`、角色约定；persona 25/25 | 无 9 组槽位；values/boundaries 未结构化；无持久化/版本/可塑性/回滚；角色 vs 核心边界靠约定 | P0 |
| 2 | 气质/情绪动力学 | `EmotionCore` + `Situated`；四通道；无激素 | 无 temperament 基线/威胁敏感/新奇/冲动/恢复速度；无个体差异配置；情绪只覆盖少量线索 | P1 |
| 3 | 依恋/关系 | companion/reaction/social 适配器；关系题；`situated` 情绪 | 无 attachment style/closeness/abandonment/trust 状态；无长期关系账本/分离重聚/修复 | P1 |
| 4 | 防御/应对 | 无显式实现；`repair`/`dialogue_focus` 有否认/更正/倾听 | 无 defense preferred/threshold/rigidity；无显式层压制/合理化/投射/转移/压抑的可观察映射 | P2 |
| 5 | 社会/认知/表达特质 | prompt/角色/适配器/情绪；`preferences`；`source_confidence` 无 | 无 social/cognitive/expression 参数；无“来源自信/反刍/模糊容忍/抽象”配置；无表达风格连续量 | P1 |
| 6 | 驱力/需求/agenda | `autonomy`/idle/情绪；无 body/drives | 无 drives（care/play/rest/exploration/curiosity/dominance 等）；无需求衰减/满足/agenda；无自主动作 | P1/P2 |
| 7 | 可塑性/人格演化 | Anchor 只读；`Experience` 只训 LoRA；无 profile 演化 | 无 core .1/temperament .3/expression .8 更新规则；无反馈/关系事件→人格变化；无审计/回滚 | P1 |
| 8 | L1 输入/注意 | 各入口/历史/焦点规则 | 无统一 L1 外部输入适配器；无显著性/注意/未注意缓冲；多入口各自解析 | P0 |
| 9 | L4 记忆侵入/动机 | `LifeMemory`/`CueIndex`/`PatchMemory`/`idle_evidence`；`autonomy` | 无独立 L4；无“记忆网关→动机/联想/焦虑/返回候选”；无显式来源/认知标签统一 | P0/P1 |
| 10 | 显层克制/文本流/回味 | `respond.py`、`dialogue_focus`、`repair`、角色/场景；分支路由 | 无显层（按人格/关系/边界/冲突压制候选）；无文本流/aftertaste 写回；生成与规则耦合 | P0/P1 |
| 11 | 执行前端/三态/outbox | 无；网页直接 SSE；kbmem 插件直接写 KB；QQ 旧路径 | 无“内部/自主动作/真正发出”三态；无统一 outbox/目标/幂等；多发送路径 | P0 |
| 12 | 世界账本/具身 | 仅记忆文本；`COGNITIVE_RUNTIME` 明确无物理环境 | 无 world_data（对象/容器/场景/tick/生命周期/版本）；无动作执行/校验/关闭环；无构造 LLM 提案校验 | P0/P1 |
| 13 | 记忆统一/来源/删除 | L2/L3、PatchMemory、kbmem、Experience、roles 各自存储 | 无单一事件日志/事实源；无统一 source/epistemic/双时间；无跨库删除传播/冲突；检索预算分散 | P0 |
| 14 | 语义知识库 | kbmem 向量服务 + 别名 + DSH 插件；56/64（旧评测） | 与 Galaxy 未接；KB 正文/路径缺失；无来源/版本/删除；插件只服务 DSH；无统一写入口 | P0/P1 |
| 15 | peer loop/自主行动 | `autonomy` 空闲/任务；`WebLife` 请求驱动 | 无独立 peer loop/世界 tick/自主动作；空闲只生成文本；无“行动改变世界→反馈” | P1 |
| 16 | 统一交互/手机/群聊 | 网页/API/CLI；kbmem DSH；QQ 旧工具 | 无统一通道/outbox；无手机/群聊→通知→回复队列；无明确目标发送；Coopanion 仅参考 | P1/P2 |
| 17 | 插件封装 | Galaxy 是独立 FastAPI/CLI；kbmem 是独立 DSH 插件 | 无“一体化插件”：无单一安装/配置/启动/状态/工具/面板；两个服务/多入口 | P0 |
| 18 | 事件总线/一致性 | 局部 async/lock/单写者；无统一日志/幂等 | 无事件信封/幂等键/outbox/熔断/降级/回放；多写者风险 | P0/P1 |
| 19 | 评估/可观测 | 大量开发回归 + 人工复核；125 tests | 无端到端“人格/世界/记忆/outbox”验收；无长期/跨会话/盲测；文档口径不一 | P1 |
| 20 | 安全/边界 | 无安全限制（用户明确）；Anchor 约定/授权 | 需区分“人格边界/动作授权/世界校验”与内容安全；不能引入拒答门控 | 约束 |

---

## 5. 目标一体化架构建议

### 5.1 总体原则

1. **模型是器官，不是“我”**：人格、世界、记忆、关系、目标由运行时拥有；模型（默认本地 Adhara2/Galaxy 适配器；可选外部 LLM）只负责生成/判断/表达候选，不能绕过运行时写记忆/世界。
2. **一个事实源**：append-only 事件日志（谁、何时、来源、证据、因果、幂等、版本）为真相；世界账本、L2/L3、kbmem 索引、检索权重、经验学习都是投影/派生，可重建；删除/更正用追加事件表达，保留历史。
3. **核心人格 vs 临时角色**：9 组人格槽是持久化 Persona Profile；默认 Galaxy v0.1；角色/场景是临时 mask（`roles.py`/`scenes.py` 延续）；角色不写 core；只有用户明确“把这也算作我/长期设定”或核验后的关系/反思事件，才按 plasticity 更新；可审计/回滚。
4. **L4 与显层分离**：L4 只产生动机/联想/焦虑/记忆候选（带来源/认知标签）；显层按人格/边界/关系/情境/冲突筛候选；文本流只负责表达；执行前端决定内部/自主动作/发出。
5. **世界闭环**：动作先提案 → 运行时校验 → 执行 → 仅成功才更新 world_data → 写入观察/事件 → 下一拍知觉/状态读回；不把“说了做了”当“做成了”。
6. **无安全拒答门控**：不做内容安全/拒答/权限门控；保留动作/库存/来源/删除/授权一致性校验；不模拟激素；不声称主观意识。
7. **渐进式采用 4.0/V3.5**：先做“事件日志 + 人格状态 + 世界账本 + 统一记忆 + outbox + 插件壳”；波路由/多模态/3D/微内核等后置，用对照实验决定。

### 5.2 分层架构（目标）

```
┌─────────────────────────────────────────────────────────────────────┐
│ L5 交互/插件层（一个插件包 + 可选独立 Web）                          │
│  DSH 插件 dsh-galaxy-person：工具 / 系统提示段 / 面板 / 路由          │
│  Web 18082 / OpenAI API 18081 / QQ·手机·群聊通道（经 outbox）         │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ 事件信封（id/来源/目标/幂等/时间/证据）
┌───────────────────────────────▼─────────────────────────────────────┐
│ L4 认知运行时（Galaxy Person Runtime，Python + SQLite，单写者）      │
│  Peer Loop：输入/空闲 → 注意 → L4 动机/记忆侵入 → 显层克制 → 文本流   │
│            → 执行前端（内部 / 自主动作 / 发出）→ 回味/写回 → 下一拍    │
│  Scheduler（autonomy）：think/act/parallel/stop、空闲回顾/自由联想     │
│  Persona/Relation/Drives/Emotion 状态、Context Compiler、冲突/澄清    │
│  Outbox（内部候选→目标→发送→回执/失败）                              │
└───────────────┬───────────────────────────────┬─────────────────────┘
                │                               │
┌───────────────▼──────────────┐   ┌────────────▼────────────────────┐
│ L3 世界层 world_data         │   │ L3 记忆织物 memory fabric          │
│ 场景/对象/容器/位置/状态/     │   │ 事件日志（真相）                   │
│ 生命周期/tick/动作/观察/版本  │   │ PatchMemory L1-L3（经历/主题/主张）│
│ 构造提案→运行时校验→执行      │   │ kbmem 向量检索（bge-small-zh）     │
│ 只执行成功才改库存；保留历史  │   │ 偏好/关系/角色/经验/索引投影       │
└──────────────────────────────┘   └───────────────────────────────────┘
                │                               │
┌───────────────▼───────────────────────────────▼─────────────────────┐
│ L2 模型层（ModelPort；默认本地，可选外部强模式/教师）                 │
│  Adhara2 0.3B 冻结 + LoRA 分支：galaxy24 / social / skills36 / roles36│
│  / conversation / companion / beat / reaction / repair / python / scenes│
│  输出：候选文本/动作/置信/引用；不拥有状态/记忆/世界/身份             │
└─────────────────────────────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────────────┐
│ L1 离线层：巩固/反思/好奇/核验学习(LoRA)/人格可塑性/审计/回滚          │
└─────────────────────────────────────────────────────────────────────┘
```

> 说明：图中“L1-L5”是本审计的工程分层编号，不与 V3.5 的 L1/L4 完全一一对应；V3.5 的 L1 对应“输入适配器/知觉入口”，L4 对应“记忆侵入/动机候选”，显层/文本流/执行前端在运行时内核中实现。

### 5.3 Persona Profile（9 组人格槽）设计

**存储**：SQLite 表 `persona_profile`（单本机档案；`id=personal`；JSON 或分列）：
```
version, digest, updated_at, updated_by, evidence_refs,
core_json {identity, values[], boundaries[]},
temperament_json {e, al, threat_sensitivity, novelty, impulse_control, recovery},
attachment_json {style, closeness_need, abandonment_sensitivity, trust_default},
defense_json {preferred[], thresholds{}, rigidity},
social_json {warmth, dominance, conformity, shame, guilt},
cognitive_json {abstraction, rumination, ambiguity_tolerance, source_confidence},
expression_json {directness, verbosity, humor, warmth, profanity},
drives_json {sex, touch, aggression, care, play, rest, exploration, dominance, curiosity},
plasticity_json {core, temperament, expression},
history[]（append-only 事件/快照/回滚）
```
- `core` 至少先有 `identity`、`values`、`boundaries`；默认 `identity="Galaxy v0.1"`；values/boundaries 由用户填；未填时用“谨慎、务实、有温度、先核验、尊重用户边界、不冒充他人/不虚构执行”等默认，不擅自扩写。
- **角色**：`role_session` 独立（沿用 `roles.py` 的 `Role` 包 + `scenes.py`）；角色只改显层/表达/角色适配器；不写 `persona_profile`；退出即清；角色内可临时覆盖 expression/drives 的可见表现，但不改 core。
- **可塑性**：
  - 事件来源：用户明确编辑（立即/需确认）、核验后的反馈（`Experience`）、关系事件（重聚/冲突/修复）、自我反思/预测误差、空闲巩固；
  - 更新：`Δ = plasticity * signal * (1 - |current-target|)` 类有界规则；每项有上下界/最小间隔/每日上限；core 仅用户确认或长期强证据（如多次核验+反思）可改；temperament/attachment/defense/social/cognitive 缓慢；expression 快；
  - 所有变更写事件 + 快照 + digest；支持回滚；不随机漂移；
  - 评估：人格/角色/情境探针 + 跨会话稳定性 + 角色退出后回默认 + 明确改口。
- **映射到运行时**：
  - core/values/boundaries → Anchor 投影 + 显层约束 + 长期记忆/关系/动作边界；**不是内容安全策略**；
  - temperament → 情绪核心基线/衰减/恢复、威胁/新奇/冲动/探索权重；
  - attachment → 关系状态、亲密/被丢下敏感/信任、分离重聚、陪伴/情感分支；
  - defense → 显层解释/归因/应对策略（合理化/转移/投射/压抑等仅作可观察的 reframing/回避/归因偏向，不宣称临床诊断）；
  - social/cognitive → 语气/主导/顺从/羞耻/内疚；抽象/反刍/模糊容忍/来源自信 → 深思/澄清/核验/自我模型置信；
  - expression → 表达头/文本流/适配器路由/prompt 风格；
  - drives → 需求/agenda/空闲/自主动作（rest/play/explore/care/curiosity…），连续衰减/满足，不是激素；
  - plasticity → 上述更新速率与回滚策略。

### 5.4 World 层（world_data）

**核心表**（SQLite；单写者；事件日志派生/可重建）：
- `scenes(id, name, description, version)`；
- `objects(id, type, name, location, state_json, lifecycle, owner, visibility, version, provisional, created_at, updated_at)`；
- `containers(id, location, capacity, inventory_json, version)`（或 inventory 事件投影）；
- `actions(id, idempotency_key, actor, intent, target, params, status[proposed/validated/executed/failed], result_json, evidence_refs, created_at, executed_at)`；
- `ticks(id, world_time, effects_json, created_at)`；
- `observations(id, scene, text, source, salience, noticed, created_at)`。

**规则**：
- 观察/意图/执行三态分离；只有 `executed` 成功才改对象/库存；失败不改；重复请求按幂等键返回原结果；
- 构造提案（LLM/规则）只允许“新增对象/使用/移动/删除”提案；运行时校验：不能负库存、不能覆盖已有库存、删除保留历史/墓碑、新对象 provisional 需观察/用户确认转正；
- 场景 tick：床变冷、蒸汽消散、食物新鲜度等；tick 写事件，不直接改历史；
- 自主动作：收拾/做饭/看书/画画/听歌/休息等，通过同一执行前端；动作结果写世界+观察+状态/情绪，下一拍读回；
- 迁移：当前 `LifeMemory` 中用户说的物品位置 → 作为 `observation` 事件导入，**不直接当 world 事实**；确认后才改 world；
- 测试：取物/归还/遮挡/并发取最后一件/重复请求/失败后再观察/负库存/覆盖库存/删除历史/角色叙述不越界；参考 V3.5 与 `COGNITIVE_RUNTIME.md` 建议。

### 5.5 统一记忆织物

| 记忆 | 角色 | 写入路径 | 读取路径 | 来源/认知标签 |
|---|---|---|---|---|
| 事件日志 `events` | **唯一事实源/黑匣子**；所有输入、动作、状态变化、写回、删除、反馈 | 所有入口经 runtime | 回放/投影/审计 | event id/actor/source/causal/idempotency/time |
| `world_data` | 世界当前投影 + 历史 | 动作执行/tick/观察 | L4/显层/动作 | observed/executed/proposed；world version |
| PatchMemory L1-L3 | 经历/主题/主张/偏好/任务片状 | 用户陈述/记忆提取/任务/核验 | 检索/上下文编译器 | user_said/inferred/verified；来源 patch id |
| kbmem 向量库 | 语义知识/文章/设定/别名 | `mem_save`/`day_note_write`/文档导入 → Markdown+aliases+重建 | 语义检索（bge 512d + aliases + route） | doc/source/date/tags；与事件关联 |
| 偏好/关系/人格历史 | 结构化状态/演化 | 显式偏好/关系事件/反馈/反思 | 显层/检索/人格 | user_confirmed/verified/event |
| `Experience` | 核验后的技能权重 | `/fix`/练习/反馈 | 适配器路由 | verified correction + holdout/canary |
| 角色/场景 | 临时会话 mask | 角色指令 | 角色分支 | roleplay/session；不写 core/经历 |

**统一规则**：
- 一个写入口（MemoryHub）：先追加事件，再更新投影；幂等；单写者；冲突/更正用追加事件 + 最新有效视图；
- 来源/认知标签：`user_said`、`observed`、`executed`、`inferred`、`verified`、`roleplay`、`doc`、`unknown`；`source_confidence` 来自证据/来源，不凭模型自信；
- 删除/遗忘：按事件/来源/对象传播到 PatchMemory、kbmem（Markdown 删除或墓碑+重建）、检索权重、世界观察；保留审计；不物理擦除已训练 LoRA（需说明）；
- 检索预算：L1 历史/焦点 → L2/L3 线索 → kbmem 语义 → world/relationship/persona；每类有 token/条数上限；冲突优先澄清；低置信不写成事实；
- kbmem 集成：保留 `kb_service` 8765 + bge 模型；runtime 通过 HTTP/本地调用；`mem_save`/`day_note_write` 不再直接写 Markdown 绕过事件日志，而是走 MemoryHub→事件→kbmem 写入/重建；KB 正文路径/内容需用户提供；`_aliases.jsonl` 保留；检索参数（topk/min_score/strongScore/rel/max_per_file/budgetMs）沿用并记录；`56/64` 是旧 KB 评测，需在新 KB/新数据上重跑。

### 5.6 认知运行时（V3.5 主链落地）

**事件信封**（参考 4.0）：`id, topic, producer, timestamp, correlation_id, causal_id, priority, deadline, evidence_refs, confidence, idempotency_key, failure_policy, target_channel`。
**主链**：
1. **输入/知觉**：外部消息/动作/手机/群聊/环境变化 → 统一事件 → 多通道（文本、动作、世界变化；先文本+世界，多模态后置）→ 来源/显著性/是否被注意 → L1 输入适配器；低显著留 raw/环境；高显著进主链。
2. **L4 记忆/动机**：按 place/room/cue/relation/time 检索 L2/L3 + kbmem + world + goals + drives/needs + relationship；产出候选（想做什么/突然想到/担心/回避/主动说）带来源/置信；不执行、不直接输出。
3. **显层**：综合 L1/L4/persona（core/values/boundaries/defense/attachment/social/cognitive/expression）/关系/情境/冲突；筛出少数可表达候选；冲突/偏好矛盾触发澄清/核验；不是“把模型第一句吐出来”。
4. **文本流/表达**：按表达槽位 + 适配器路由（galaxy24/social/roles/companion/beat/reaction/skills/repair）生成候选；保持角色/人格/语气；输出引用/置信/忽略的警告。
5. **执行前端/outbox**：三态——仅内部（记入状态/记忆）、自主动作（world action）、真正发出（outbox 带目标/通道/幂等）；外部发送/动作需目标/授权/校验；失败进死信/降级；不静默。
6. **回味/写回**：更新情绪/关系/人格（按 plasticity）/世界/记忆/事件；`aftertaste` 是写回事件，不是额外回复。
7. **空闲/自主**：无外部输入时由身体/需求/agenda/L4/world 产生候选 → 自主动作/主动发出；空闲回顾/自由联想不写事实/不训练（保持当前原则）；动作改世界并下一拍读回。
8. **离线**：巩固/反思/好奇/经验学习/人格更新/索引重建/回滚；后台车道不阻塞交互；单写者/租约/幂等/超时/熔断。

**映射现有模块**：
- 保留/复用：`LifeMemory`、`CueIndex`、`recall_cues`、`preferences`、`situated`、`emotion`、`roles/scenes`、`autonomy`、`experience`、`respond`、`dialogue_focus`、`galaxy_runtime` 的适配器加载/路由、`galaxy_api` 的 OpenAI 兼容层、`web_life` 的网页编排（逐步拆薄）。
- 新增：`persona_profile.py`、`world.py`、`events.py`（事件日志/outbox/幂等）、`memory_hub.py`（PatchMemory+kbmem+事件）、`kbmem_client.py`（或 `kb_bridge`）、`cognition.py`/`person_runtime.py`（L4/显层/文本流/执行前端/peer loop）、`plugin/`（DSH 插件壳）、`channels/`（web/API/QQ/phone 适配器）。
- 避免：继续把逻辑写进 `web_life.py` 或 `galaxy_runtime.py` 导致更耦合；不要同时保留两套 outbox/两套事实源。

### 5.7 插件封装（“完全一体化 AI 插件”）

**推荐形态：一个插件包 + 一个本地 Person Runtime 守护进程（可被插件托管/自动启动）**：

- **包名（建议）**：`dsh-galaxy-person`（DSH 插件壳）；Python 侧 `natlife.person_runtime`（或 `galaxy_person`）。
- **运行时进程**：本机 loopback（建议 18083，或整合现有 18081/18082）；持有：
  - 事件日志/outbox SQLite、Persona Profile、World ledger、PatchMemory/LifeMemory、Experience、模型适配器、kbmem 客户端；
  - OpenAI 兼容 `/v1/chat/completions`（供 DSH/客户端/网页）；控制接口 `/persona`、`/world`、`/memory`、`/outbox`、`/health`、`/state`；
  - 单写者/幂等/鉴权（本机 key）；不把密钥放浏览器。
- **DSH 插件 `host.js`**：
  - `inject: ['webServer','agents','systemPrompt','tools']`（按 DSH 实际 API；参考 kbmem `host.js`）；
  - `agent/pre-step`：把当前消息/会话/角色/世界状态送 runtime 做 L4/显层/记忆检索，拿回受限上下文/提示；
  - `systemPrompt.section`：注入“人格/关系/当前状态/世界/记忆证据（带来源与置信）”小块，不进对话历史；不暴露隐私/内部路径；
  - tools：`galaxy_chat`（或直接走聊天）、`mem_save`、`day_note_write`、`world_look`、`world_act`、`persona_get`、`persona_set`、`outbox_send`（按权限/目标）；所有写走 runtime 事件；
  - web routes/panel：`/dsh-galaxy-person/state|persona|world|memory|outbox|log`，面板显示当前人格/情绪/关系/世界/待发/最近事件；
  - 角色/场景：沿用 `Role` 包，不写 core；退出清 mask。
- **kbmem 集成**：保留 `kb_service.py`（8765）+ bge-small-zh；runtime 通过 `kbmem_client` 检索/写入；插件可检测/启动 8765（或由 runtime 托管）；`KB_PATH`/`KB_MODEL` 配置；`mem_save`/`day_note_write` 走 runtime→事件→kbmem，不绕过事实源；`_aliases.jsonl` 保留；`tools/` 只保留核心四件 + 必要脚本，其余不打包。
- **通道**：
  - Web/API/DSH 是第一优先；QQ/手机/群聊作为 channel adapter 接 outbox（onebot/NapCat；群消息→手机通知→回复队列，参考 V3.5）；Coopanion 桌宠作为可选前端（非默认，Linux 部署文档仅参考）。
  - 一个执行前端/outbox；禁止旧脚本直接发送；发送记录/回执/失败重试/幂等。
- **备选**：完全独立桌面应用（不依赖 DSH）——适合非 DSH 用户，但当前 kbmem/DSH 生态与用户“插件”表述更倾向 DSH 插件；建议先做 DSH 插件 + runtime，Web 独立可用，QQ/桌宠后置。

### 5.8 数据迁移与兼容

- 现有 `natlife/adapters/web_life/episodes.sqlite3`、`associations.pt`、`habits.sqlite3`、`learning/`：迁移/适配到事件日志/PatchMemory/Experience；保留原文件只读备份；不把个人数据入库。
- `fusion` Anchor → Persona Profile 默认 core；`roles/scenes` 会话包保持；旧 `galaxy24/social/skills/roles/...` 适配器继续由 ModelPort 加载；旧路由逐步迁入显层/意图路由；保留回归对照。
- kbmem：`知识库/` Markdown + `_index` 重建；`_aliases.jsonl`；`KB_PATH` 从 `D:\fish\...` 改为配置；先导入少量文档跑通 `/search`、`/mem`、插件注入；再迁移全量 KB。
- 保留旧 API/网页兼容（18081/18082）作为过渡；新 runtime 稳定后再切。

---

## 6. 分阶段路线与验收

| 阶段 | 目标 | 交付物 | 验收（最小） |
|---|---|---|---|
| **P0 审计/契约**（本轮） | 冻结本审计；确认 §7 决策；定义事件/人格/世界/记忆/outbox/插件接口 | 本文件 + schema/接口草案 | 用户确认；现有 125 tests 不变；不破坏旧路径 |
| **P1 人格状态** | 9 组 Persona Profile + 角色分离 + 可塑性/审计/回滚；Anchor/角色/情感/表达接入 | `persona_profile.py`、存储/迁移、`/persona`、插件工具、测试 | 默认 Galaxy v0.1；core 必填；角色进入/切换/退出不写 core；25 题人格/8 情境不退化；改口/回滚可复现 |
| **P2 世界账本** | `world_data` + 动作校验/执行/观察/tick/关闭环；网页物品位置作为观察导入 | `world.py`、事件/outbox 雏形、世界动作测试 | 取/还/遮挡/并发最后一件/重复/失败/负库存/覆盖/删除历史；只有成功才改库存；动作→观察→下一拍 |
| **P3 记忆统一** | 事件日志 + MemoryHub + PatchMemory/LifeMemory + kbmem 接入 + 来源/删除/冲突/预算 | `events.py`、`memory_hub.py`、`kbmem_client.py`、迁移脚本 | 来源可追溯；删除传播；更正不复活旧值；kbmem 检索/别名/写入；旧 L2/L3 回归不退化 |
| **P4 认知运行时** | peer loop/L4/显层/文本流/执行前端/outbox/空闲自主 | `person_runtime.py`/`cognition.py`、Scheduler 接入、outbox | 多轮对话链（AGENTS 要求）不退化；L4/显层/执行三态可测；内部动机→自主动作→世界反馈闭环；角色/情绪/记忆一致 |
| **P5 插件封装** | 一体化插件：DSH `dsh-galaxy-person` + runtime + kbmem + Web/API；可选 QQ/手机/桌宠 | 插件包、启动脚本、配置、面板、工具、通道适配器 | 单命令启动；DSH 工具/系统提示/面板工作；Web/API 兼容；本机鉴权；日志/状态可查；不泄露密钥/路径 |
| **P6 端到端评估** | 人格/角色/记忆/世界/自主/学习/回归 + 失败样例 + 诚实边界 | 评测脚本/报告/结果 JSON | 25 题人格、8 情境、上下文、26 能力、世界/记忆/outbox 新测试；人工复核；未过项继续迭代；不把开发回归当盲测 |

> 每阶段遵循 `AGENTS.md`：涉及 Galaxy 训练/调度/记忆/角色/聊天页的改动，交付前启动本机 API 跑 `python -m natlife.dialogue_chain`，逐段读 `natlife/results/chain_current.json`，再用真实网页测不同语义连续提问（隔离档案/关个人记忆）；纯文档改动无需重训。世界/人格/插件改动还需新增对应测试与人工语义复核。

---

## 7. 需要用户确认的决策（阻塞设计细节，不阻塞本审计）

1. **插件宿主**：优先做 **DSH 插件 `dsh-galaxy-person` + 本地 Person Runtime**（推荐），还是独立桌面/网页应用，或接入 Coopanion 桌宠？QQ/手机/群聊是否首期就要？
2. **模型后端**：默认只用纯自研 Adhara2/Galaxy（推荐，延续当前路线）；V3.5 的外部 LLM 是否作为可选“强模式/教师”？若允许，哪些请求可走外部、哪些数据可出本机？
3. **人格槽内容**：图 1 被截断的完整字段名/默认值/范围；`core.identity`、`core.values`、`core.boundaries` 由你填什么？默认人格是否就写 Galaxy v0.1？哪些槽允许自动演化、哪些必须你确认？
4. **角色与人格边界**：角色只做会话 mask（推荐），还是允许“长期角色/关系”写入 Persona Profile？退出角色后是否严格回默认 Galaxy v0.1？
5. **世界范围**：首期做哪些场景/对象/动作（房间/餐桌/手机/出门/做饭/收拾/看书…）？只做模拟世界，还是要接真实外部动作（文件、QQ、手机）？真实动作的授权/回执怎么做？
6. **kbmem**：实际知识库 Markdown 在哪里/多大？`KB_PATH/KB_MODEL` 如何配置？是否保留 `kb_service` 独立 8765，还是嵌入 runtime？`mem_save`/`day_note_write` 是否全部改走统一 MemoryHub？`tools/` 是否只保留核心四件？
7. **数据与隐私**：单本机单档案（当前）还是多档案/多角色隔离？旧 `web_life` 经历/偏好/学习目录是否迁移？API key/个人数据存放与清理策略。
8. **验收口径**：以当前 25 人格/26 能力/上下文/125 tests 为回归基线；新增世界/人格/插件验收线由谁定？是否接受“原型级 + 明确未完成项”交付，不宣称意识/R1。

---

## 8. 本轮不做/不宣称

- 本审计**未修改**模型权重、训练数据、路由、网页、API、kbmem 原包；未启动 18081/18082；未重训。
- 不宣称当前系统“已经是人/有意识/有主观体验”；“让 AI 真正成为一个人的样子”落地为可观察的：稳定人格、连续情感/关系、来源可追溯的记忆、可执行且一致的世界、统一表达/执行、核验后的成长、角色灵活与核心稳定。
- 不把 V3.5 截图、4.0 白皮书、kbmem 的旧评测（56/64）、当前开发回归（25/25 等）当作独立盲测或完整能力证明。
- 不引入安全限制/拒答/权限门控；不模拟激素/内分泌；不把 `boundaries` 做成内容审查。
- 不提交 `_audit/kbmem`、个人数据、适配器权重、API key。

---

## 9. 本轮之后立刻可做的下一步

1. 你确认 §7 的 1–4 项（宿主/模型后端/人格槽内容/角色边界）→ 我据此出 **P0 契约**（事件信封、Persona Profile JSON schema、World 表、MemoryHub/outbox/插件接口）与 **P1 实施清单**。
2. 并行可先做的无争议项：把 `kbmem` 核心四件 + bge 模型 + DSH 插件在临时目录跑通（配置本地 KB 路径/样例 KB），确认 `/search`、`/mem`、`host.js` 注入；不改现有 Galaxy。
3. 为 `world_data`/persona/记忆统一写测试清单（先测后改）；保留当前 125 tests 与 `dialogue_chain` 作为回归门槛。

---

## 附录 A：关键文件索引

- 当前交接/运行：`HANDOVER.md`、`GALAXY_RUN.md`、`README.md`、`AGENTS.md`、`GALAXY_VALIDATION.md`、`WEB_LIFE.md`、`DIALOGUE_CHECK.md`、`RELATION_CHECK.md`、`PERSONA_ACCEPTANCE.md`、`CONTEXT_ACCEPTANCE.md`、`COGNITIVE_RUNTIME.md`。
- 运行时/交互：`natlife/galaxy_runtime.py`、`galaxy_api.py`、`galaxy_web.py`、`web_life.py`、`galaxy.html`、`autonomy.py`、`respond.py`、`dialogue_focus.py`、`roles.py`、`scenes.py`、`preferences.py`。
- 记忆/状态/学习：`natlife/life_memory.py`、`recall_cues.py`、`idle_evidence.py`、`situated.py`、`emotion.py`、`adapters.py`、`personal_state.py`、`experience.py`、`consolidation.py`、`habits.py`、`fusion/patch_memory.py`、`fusion/anchor.py`、`fusion/state.py`、`fusion/working_set.py`。
- 模型/训练：`natlife/adhara_lora.py`、`continual.py`、`distill.py`、`curriculum.py`、`*_practice.py`、`batch_decode.py`；`natlife/adapters/`（本地权重/数据，勿入库）；`natlife/data/`（训练数据）。
- 评测：`natlife/*_eval.py`、`natlife/release_eval.py`、`verify_release.py`、`tests/`、`natlife/results/`。
- 参考材料：`natlife/adapters/bili_reference.txt`（4.0 白皮书全文）、`_audit/kbmem/`（kbmem 解压审计副本）、用户上传两张截图。

## 附录 B：kbmem 核心接口速查

- 启动：`set KB_PATH=<知识库目录>`、`set KB_MODEL=<bge-small-zh目录>`、`python tools/kb_service.py`（默认 127.0.0.1:8765）。
- 检索：`POST /search {"text":"...","context":"...","topk":5,"min_score":0.55,"rel":0.12,"route":true,"route_k":5,"max_per_file":2}` → `{hits:[{score,cat,sub,file,title,text}],meta}`。
- 写入：`POST /mem {"title":"...","text":"...","aliases":[...],"tags":[...],"cat":"记忆","source":"..."}` → 写 `知识库/记忆/<日期>-<标题>.md` + `_aliases.jsonl` + 重建索引。
- 索引：`POST /reload`、`POST /reindex`；`GET /health`、`/stats`。
- DSH 插件：`plugin/host.js`（`dsh-kb-hint` v0.5.0）；工具 `mem_save`、`day_note_write`；系统提示段 `【这时候也许用得上】`；路由 `/dsh-kb-hint/state|preview|last|log`；日志 `<DSH_HOME>/data/kb-hint-log.jsonl`。
- 模型：`model/onnx_model_quantized.onnx`（24 MB，bge-small-zh，512 维）、`tokenizer.json`、`config.json`。
- 说明：tar 不含知识库正文；`DEPLOY.md` 为 Coopanion 桌宠部署（Linux/niri），不是本插件运行手册；`kb/fish-recall.py`、`kb/qq-watchdog.py` 是旧 DSH/QQ 工具，不是统一通道层。
