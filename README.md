# Natlife

> [认知运行架构评估与实测](COGNITIVE_RUNTIME.md) · 空闲回顾支持记录回查，偏好按对象和时间更新。

> [情感追问与角色连续性实测](RELATION_CHECK.md) · 网页增加 companion52、beat44、reaction48 三个按需加载的适配器。旧版验证数字保留作对照。

本仓库原创部分采用 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0-only）。第三方代码、子模块和模型资产保留各自的许可证。外部 [Adhara2](https://github.com/umr-xiaomai/Adhara2) 子模块附带 Apache-2.0 许可证。

[最新多轮实测、记忆与代码能力边界](DIALOGUE_CHECK.md)

> [新版网页说明与复测](WEB_LIFE.md) · [打开本机聊天](http://127.0.0.1:18082/)。网页已接入分层记忆、空闲整理、个人技能、习惯、并行生成、日常对话和戏剧角色。109 项测试通过，四分支 API 的 24 项发布检查仍通过。下文保留各阶段的对照记录。

> 更新后的[自定义角色](PERSONA_ACCEPTANCE.md)使用第四个适配器 roles36。[网页入口](http://127.0.0.1:18082/)支持角色延续、切换及退出。完整回归见 [role_upgrade](natlife/results/release_role_upgrade.json)。100 项测试和 24 项本地检查通过。此前三分支数据保留作对照。

**Natlife** 是一个个人原生、纯自研的 AI 架构：以 [Adhara2](https://github.com/umr-xiaomai/Adhara2) 的工程体系为底座，**从零设计新的模型核心**。模型侧不使用 Qwen 等外部基座；目标是在个人设备上实现：

- 总容量（专家/适配器/路径/记忆）可随学习增长，单 token 激活峰值有界；
- 真正的 Top-k 稀疏专家与出生安全（birth-safe）的容量增长；
- 习惯/路径快路由 + 目标导向深思仲裁；
- 稳定锚点、通用片状记忆、AI 原生情感核心（一个核心 + 四通道/表达头）；
- 离线巩固/睡眠/回滚，纯自研、可审计。

## Galaxy v0.1 本地版

**[运行和训练](GALAXY_RUN.md) · [验证报告与错题](GALAXY_VALIDATION.md) · [最新交接](HANDOVER.md)**

在已准备好权重的仓库根目录执行 `python -m natlife.galaxy_runtime`。用 `/task` 开始自主调度，`/stop` 停止，`/ideas` 查看联想，`/remember` 写入或更正项目。短任务和 `/practice` 可以用 `/fix` 或 `/ok` 提供反馈。用户档案和权重保存在本机。

Galaxy v0.1 在同一 Adhara2 0.3B 上按任务选择项目、社交或通用 LoRA。数据覆盖 40 个项目，分阶段去重得 1,587 条完整输入。v0.2 的秩 16 有 9.53M 个可训练参数，本轮 220 个模块上最高秩 36，达 21.44M。启用冻结权重的 100 项测试全部通过。

[上下文](CONTEXT_ACCEPTANCE.md) 的星桥 24 轮与云桥 48 轮都召回全部 4 个事实，接续与概念题全过。依赖结构化片状记忆。[人格和角色](PERSONA_ACCEPTANCE.md) 从原 v0.1 的 18/25、v0.2 的 20/25 和角色专用版的 23/25 提高到 25/25。常规能力从 15/26、18/26 提高到 25/26，迁移题 29/32，能力分支另测新题 16/20。成对改变条件后仍会出错，详见 [评分与失败样例](GALAXY_VALIDATION.md)。

[异步任务](natlife/autonomy.py) 以学习得到的分类头在继续想、继续执行、并行或结束之间决策。两路生成实测重叠 2.157 秒，空闲时可回顾最近任务并自由联想。[个人学习](natlife/experience.py) 用核验后的纠错训练隔离副本。模拟派单实验从秩 36 增至 40，重载后同类新实体从 0/8 到 8/8。跨领域长期进步、主观情感和可靠的开放任务执行仍无证据。

A0–A6、A8–A11 已完成原型验收，R1 和 R3 仍未完成。
> **本项目是通用聊天模型，不做安全限制/拒答/权限门控**（原 A7 与 R2 已移除）；人格为有情感的 **Galaxy v0.1**（“徐”为笔误已清除）。详见 [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md) 与 [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md) | Natlife 目标、硬约束、总体架构、稀疏专家、习惯路由、状态/情感/记忆、训练路线、Adhara2 迁移表、N0–N4 |
| [NATLIFE_ACCEPTANCE.md](NATLIFE_ACCEPTANCE.md) | 验收矩阵（A0–A9）、DoD、证据、资源门槛项与当前进度 |
| [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md) | 最终验收报告（原型范围）：结论、实测、诚实边界、R1–R3 资源门槛 |
| [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) | 用户架构设想逐条覆盖审计（15 项适用；安全限制不适用/已移除）：实现位置、测试证据、未验证项 |
| [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md) | 上下文验收：RX 5500 XT 三模型 + 自研 Galaxy v0.1 多轮接续/遗忘曲线/概念上下文；A10 通过（patch_memory） |
| [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md) | 25 题身份、情感、关系与扮演及 8 个情境的实测对照 |
| [ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md) | 为什么 Adhara2 作为工程底座够用、作为目标架构不够；方案 B 决策依据 |
| [EMOTION_CORE_DESIGN.md](EMOTION_CORE_DESIGN.md) | 统一架构与 AI 情感核心设计、片状记忆/背书/权重更新边界 |
| [MY_ARCHITECTURE_VISION.md](MY_ARCHITECTURE_VISION.md) | 早期个人 AI 架构总览与 Phase 0 背景 |
| [ADHARA2_FUSION_PLAN.md](ADHARA2_FUSION_PLAN.md) | 与 Adhara2 融合的 Phase 0 计划与实测记录 |
| [ADHARA2_ANALYSIS.md](ADHARA2_ANALYSIS.md) | Adhara2 源码/实测评估（记忆、自进化、训练、局限） |
| [fusion/PHASE0_REPORT.md](fusion/PHASE0_REPORT.md) | 独立宿主包 Phase 0 实测报告 |
| [fusion/LORA_FEASIBILITY.md](fusion/LORA_FEASIBILITY.md) | 纯自研 Adhara2 自定义 LoRA 与外部参照探测 |

## 代码与目录

```text
natlife/                 Natlife 新核心原型
  sparse_core.py         共享专家 + 可增长 Top-k 稀疏专家（惰性出生、晋升、路由缓存支持）
  router.py              HabitRouteCache 习惯路由缓存
  model.py               NatlifeModel：Adhara2 ByteBPE/GQA 注意力/RMSNorm + Natlife 稀疏 FFN + StateAdapter
  emotion.py             一个情感核心 + 喜/怒/哀/惧四通道 + 四个表达头/行为倾向/语气（无激素模拟）
  adapters.py            零初始化 StateAdapter；PatchMemoryBridge（gist-first/冲突/删除/特征）；compose_state_vector
  hierarchical.py        层级分组路由（G×S 容量；miss 每层 ≤ G+top_groups·S；习惯命中 k 行）
  habits.py              HabitLibrary（SQLite/版本/过期/回滚）+ HabitArbiter（habit/verify/clarify/deliberate）
  runtime.py             HabitRuntime：仲裁 → route_hint/模型执行 → 结果反馈
  consolidation.py       OfflineConsolidator：记忆/习惯巩固、adapter 验证门控/回滚、专家候选晋升/回滚、审计
  behavior.py            A6 受控合成训练/评测：状态→动作 ActionHead、模板 response rubric、情感/记忆/习惯评测
  personal_state.py      稳定锚点 + 结构化自我模型 + 情感 + 片状记忆 → 状态向量；有界上下文构建
  real_model_eval.py     26 道通用能力题
  galaxy_runtime.py      本地聊天、记忆和学习入口
  autonomy.py            模型调度与空闲联想
  experience.py          核验反馈、候选训练及回滚
  context_eval.py        上下文验收：多轮接续/遗忘曲线/概念上下文（llama GPU 或 Adhara2 CPU）
  persona_eval.py        Galaxy v0.1 人格/情感验收：身份、不自我认同 AI、情绪回应
  distill.py             DeepSeek 教师蒸馏：数据生成、Adhara2 LoRA 训练、SVD 合并（key 仅环境变量）
  adhara_lora.py         Adhara2 自定义 LoRA（冻结基座，2.61M 可训练参数）
  paging.py              A2 专家 LRU 热集 + 磁盘冷存储分页原型
  cost_benchmark.py      A8 tiny 实测 + personal-v0 解析预算 + 能量代理
  benchmark.py           N0 稀疏核心容量/active 峰值探针
  model_benchmark.py     N1 接线、出生安全、晋升/回滚、习惯缓存探针
  hierarchical_benchmark.py  Round 2 层级路由/成本/RSS/habit 探针
  habit_benchmark.py     Round 3 习惯形成/仲裁/路由/失败回滚探针
  consolidation_benchmark.py Round 4 离线巩固/成长闭环探针
  behavior_benchmark.py  Round 5 行为/情感/记忆/习惯训练与 held-out 评测探针
  results/               上述探针 JSON
fusion/                  Phase 0 独立宿主包：锚点、SQLite 事件/检查点、状态投影、工作集预算、
                         控制器、片状记忆接口、冻结模型对照与基准
tests/                   确定性测试（fusion / patch memory / Natlife）
assets/                  ByteBPE tokenizer（小文件，供测试/探针使用；不含权重）
external/Adhara2/        Adhara2 上游工程（git submodule，仅作工程底座/依赖）
```

## 快速开始

环境：Python 3.12、PyTorch CPU 可运行（本项目测试在 Windows/MSYS Bash、torch 2.15.0+cpu 下验证）。

```bash
git clone --recursive <repo-url> Natlife
cd Natlife

# 若克隆时未带 --recursive
git submodule update --init --recursive

# 有本地 Adhara2 权重时启用冻结模型测试
FUSION_TEST_FROZEN=1 python -m pytest tests -q

# N0 稀疏核心 / N1 模型接线 / Round 2 层级路由 / Round 3 习惯仲裁 / Round 4 离线巩固 /
# Round 5 行为评测 / Round 6 成本探针
python -m natlife.benchmark
python -m natlife.model_benchmark
python -m natlife.hierarchical_benchmark
python -m natlife.habit_benchmark
python -m natlife.consolidation_benchmark
python -m natlife.behavior_benchmark
python -m natlife.cost_benchmark
# 需要本地基座、适配器及评测记录，复现步骤见 GALAXY_RUN.md
python -m natlife.verify_release role_upgrade
python -m natlife.galaxy_runtime
```

说明：

- `tests/test_natlife_model.py` 与 `fusion` 的 tokenizer 测试优先使用 `external/adhara2_hf_artifacts/.../tokenizer.json`，缺失时回退到仓库内 `assets/adhara2_bytebpe_tokenizer.json`；
- `fusion` 的冻结 0.3B 对照测试/完整基准需要 Adhara2 权重 `external/adhara2_hf_artifacts/hf_soul_full/soul.pt`，该权重**不在本仓库**；
- 若未初始化 `external/Adhara2` 子模块，`natlife/model.py` 无法导入 Adhara2 注意力/分词器，请先执行 `git submodule update --init --recursive`。

## 当前验证边界（诚实声明）

- **已验证**：稀疏 FFN 只计算 Top-k；惰性新专家零输出且不参与路由，出生 logits 不变；总专家增长时 active expert 参数不变；晋升/回滚可恢复输出；习惯缓存命中只读 k 行 router（单 token 下与普通路由 logits 差约 1e-7）；masked CE（`-100` 忽略 prompt）可反向；片状记忆接口 7 项测试通过；Phase 0 宿主控制器 7/7 动作、67/67 检查；情感核心/四通道/表达头、StateAdapter（零初始化出生安全，训练后状态影响输出）、PatchMemoryBridge（gist-first/冲突/删除/长度上界）接入模型，6 项适配器测试通过；层级路由在 G=4/S=4/容量 16 下 miss 每层 ≤8 行（flat 16 行），active 上界不随 promoted 增长，习惯命中只读 k 行，7 项测试通过；习惯库/仲裁/运行时闭环：重复核验成功才 active、冲突/HCE/不确定/低 P/A 切 verify/deliberate、失败降级/退休、版本回滚、过期/重置、habit 路径 route_hint 生效，4 项测试 + habit_probe 通过；离线巩固/成长闭环：记忆 consolidate/冲突/背书/删除、习惯固化/过期、adapter held-out 验证通过才接受且基座冻结、失败恢复快照、专家候选受控验证晋升/回滚、JSONL 审计/版本，4 项测试 + consolidation_probe 通过；A6 受控合成评测：状态→动作 held-out **0.95 vs 多数类 0.25**（train 1.0，仍有模板偏置），模板 response-plan rubric 0.95、执行声称违规 0，情感四通道/行为倾向 held-out 1.0，记忆接地 5 主题全 1.0，习惯 5 模式全 1.0，训练约 18.8s CPU，4 项测试 + behavior_probe 通过。
- **A8/A2 收尾已验证**：成本探针 tiny 实测 forward mean 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB、能量代理 0.305/0.914mJ（15W/45W 假设），personal-v0 解析 active 52.0M / capacity 833.4M（6.24%）；专家 LRU 热集 + 磁盘冷存储分页原型，热集≤max_hot、选中专家必为热、与无分页输出一致。
- **Vision closure 已验证**：[natlife/personal_state.py](natlife/personal_state.py) 将只读 Anchor、结构化自我模型（目标栈/能力边界/偏好/置信度）、情感状态与片状记忆合成状态向量，并提供有界、始终保留用户请求的上下文构建；Anchor 冻结且文件不被改写；3 项测试；[NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) 逐条覆盖 15 项适用设想，未发现完全缺失的架构支柱；安全限制按用户指示不适用/已移除。
- **Galaxy 实测**见 [最新报告](GALAXY_VALIDATION.md)。RX 5500 XT 上的原生 DirectML 对照覆盖四份适配器，另有 Vulkan 外部模型对照。默认聊天和训练用 CPU。
- **未完成**的 R1 涉及真实规模预训练和可靠通用能力，R3 涉及真实专家分页、量化和能耗。百轮以上人格与跨会话记忆尚未验证。
- **不包含**：Qwen 或其他外部基座；Adhara2 权重/训练数据；个人数据；任何“已实现强能力”的宣称。

## 路线

- N0：架构规格、片状记忆接口、情感设计、自定义 LoRA 探针、稀疏核心原型（已完成首轮）
- N1：ByteBPE/注意力/稀疏 FFN 接线、出生安全、晋升/回滚、习惯缓存（已完成首轮）
- N1b：状态/情感/片状记忆适配器接入（Round 1）；层级路由/成本（Round 2）；习惯/路径与深思仲裁（Round 3）；离线巩固/成长（Round 4）；受控合成行为/情感/记忆/习惯训练评测（Round 5）；成本/专家分页与最终验收（Round 6）——**原型级 A0–A6、A8、A9 Done；安全限制不适用/已移除**
- N2+：小规模 Natlife 预训练、真实设备部署与评测（R1/R3 资源门槛项，见验收清单/最终报告）

## 许可

当前为私有研究仓库，尚未选择开源许可证；`external/Adhara2` 遵循其上游许可证。
