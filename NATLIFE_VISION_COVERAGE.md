# Natlife 架构设想覆盖审计（Vision Coverage Audit）

> 日期：2026-12-19  
> 目的：逐条核对用户提出的个人 AI 架构设想是否**真的落到代码、测试与验收证据**，而不是只停留在文档或探针。  
> **范围修正（用户明确指示）**：Natlife 是**通用聊天模型**，**不做安全限制/拒答/权限门控**；原“安全外部门控”设想不适用/已移除（A7、R2、`natlife/safety.py`、相关测试与评测用例均已删除）。  
> 结论：**其余 15 项架构支柱均已在 N0–N1b 原型范围内实现并有测试/证据；没有发现“完全缺失”的架构支柱。** 真实强能力/真实自由对话/真实人格与情感/大规模预训练/真实设备能耗与分页属于资源门槛项（R1/R3），未宣称完成。  
> 证据入口：[NATLIFE_ACCEPTANCE.md](NATLIFE_ACCEPTANCE.md)、[NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md)、全套 **72 passed, 1 skipped**。

## 1. 逐条覆盖

| # | 架构设想 | 实现位置 | 测试/证据 | 覆盖判定 |
|---|---|---|---|---|
| 1 | 稳定人格锚点 | [fusion/anchor.py](fusion/anchor.py)：只读/版本化 Anchor、AnchorStore、digest；[natlife/personal_state.py](natlife/personal_state.py)：anchor_features、PersonalStateAssembler | [tests/test_natlife_personal_state.py](tests/test_natlife_personal_state.py)：Anchor 冻结、文件字节不变、anchor digest 进入状态；[tests/test_fusion_phase0.py](tests/test_fusion_phase0.py) Phase 0 锚点 | ✅ 原型实现 |
| 2 | 很小的当前工作记忆 + 按需外部长期记忆 | [fusion/patch_memory.py](fusion/patch_memory.py)：gist/detail 分层、ActivationView 临时视图；[natlife/adapters.py](natlife/adapters.py)：PatchMemoryBridge gist-first、detail-on-demand；[natlife/personal_state.py](natlife/personal_state.py)：build_context 有界上下文，始终保留用户请求 | patch_memory 7 项；adapters 记忆桥；personal_state：max_tokens=48/4、detail 不进入低上下文、用户请求保留；Phase 0 200 token 检索 3/3、0 token 0/3 | ✅ 原型实现；**无独立工作记忆库** |
| 3 | 结构化自我模型：目标栈/能力边界/用户偏好/置信度 | [fusion/state.py](fusion/state.py)：WorldState、Task、Preference、`project_self_model`；[natlife/personal_state.py](natlife/personal_state.py)：`build_self_model`、`self_model_features` | personal_state 测试：goal_stack/confirmed_steps、capability_bounds/tools、preference_refs、confidence 均存在；目标/偏好变化改变特征；锚点不变；自我模型特征进入 StateAdapter 并改变模型输出 | ✅ 原型实现（权威源仍是 fusion 事件状态，不是第二事实源） |
| 4 | 离线摘要/去重/冲突检测/记忆巩固 | [fusion/patch_memory.py](fusion/patch_memory.py)：consolidate、detect_conflicts、forget/delete_source、self_test、export_training_examples；[natlife/consolidation.py](natlife/consolidation.py)：consolidate_memory/delete_source | patch_memory 7 项；consolidation 4 项（concept、冲突保留、删除传播、审计）；behavior memory grounding 5 主题全 1.0 | ✅ 原型实现 |
| 5 | 低频小适配器更新；在线基座基本不动 | [natlife/adapters.py](natlife/adapters.py)：零初始化 StateAdapter（AdaLN）；[natlife/consolidation.py](natlife/consolidation.py)：`validate_and_update_adapter` 冻结基座、held-out 验证、失败恢复快照、base digest 不变；[fusion/LORA_FEASIBILITY.md](fusion/LORA_FEASIBILITY.md)：Adhara2 自定义 LoRA 探针 | consolidation 测试：adapter 接受/拒绝回滚、基座参数逐项不变；A6 动作头训练冻结基座；LoRA 探针（0.76% 可训练参数） | ✅ 原型实现（真实规模训练属 R1） |
| 6 | 上下文可以很低但不能为零 | [natlife/personal_state.py](natlife/personal_state.py) `build_context`；[fusion/working_set.py](fusion/working_set.py) token 预算；Phase 0 对照 | personal_state 测试：token 数 ≤ max_tokens、max_tokens=4 时非零且保留用户前缀；Phase 0：200 token 检索 3/3、0 token 0/3；compact 329 vs 1612 token | ✅ 原型实现 |
| 7 | 总参数可增长，但单 token 激活峰值有界；必常驻层 + 任务相关子集 | [natlife/sparse_core.py](natlife/sparse_core.py)：共享专家 + 惰性 Top-k 专家；[natlife/hierarchical.py](natlife/hierarchical.py)：层级路由、active 上界；[natlife/paging.py](natlife/paging.py)：热集/冷存储；N0/N1/Round 2 探针 | core 7 项 + hierarchical 7 项 + paging 3 项；4→8→16 惰性专家：active expert 参数不变、出生 0 变化；16 promoted 每层 8 行（flat 16）；热集 ≤ max_hot、输出与无分页一致；cost_probe active 52.0M / capacity 833.4M（6.24%） | ✅ 原型实现（超 G·S 新层级、真实设备 offload 属 R3） |
| 8 | 习惯快选 + 目标导向深思仲裁；习惯会失灵/可回滚 | [natlife/habits.py](natlife/habits.py)：HabitLibrary/HabitArbiter；[natlife/runtime.py](natlife/runtime.py)：route_hint、反馈；[natlife/habit_benchmark.py](natlife/habit_benchmark.py) | habits 4 项；5 模式：2 次核验成功成习惯、快路由 1.0、冲突→verify 1.0、失败→deliberate 1.0、回滚 1.0、过期/重置；非完整深思规划器；无安全/拒答门控 | ✅ 原型实现 |
| 9 | 一个 AI 原生情感核心 + 四通道/表达头；内部状态真实驱动行为；不模拟激素 | [natlife/emotion.py](natlife/emotion.py)：EmotionCore、四通道、四表达头、行为倾向/语气、prev 动力学；[natlife/adapters.py](natlife/adapters.py)：StateAdapter 状态注入；[EMOTION_CORE_DESIGN.md](EMOTION_CORE_DESIGN.md) | adapters 测试：appraisal→四通道可学习、通道改变表达/行为、零初始化出生安全、训练后状态改变输出；A6 情感四通道 held-out 1.0、行为 argmax 1.0；无激素/稳态项 | ✅ 原型实现（真实情感理解/主观体验不宣称） |
| 10 | 通用片状记忆：多粒度 gist/detail、来源、冲突、删除、工作集视图 | [fusion/patch_memory.py](fusion/patch_memory.py)：Patch schema、links、consolidate、forget、delete_source、self_test；[fusion/PHASE0_REPORT.md](fusion/PHASE0_REPORT.md) | patch_memory 7 项；consolidation/behavior 记忆接地；删除后不再召回；冲突不静默合并；无独立 WM 表 | ✅ 原型实现 |
| 11 | “背书”/自测与能力增长；人类式练习/巩固 | [fusion/patch_memory.py](fusion/patch_memory.py)：self_test/record_recall/export_training_examples；[natlife/consolidation.py](natlife/consolidation.py)：adapter 验证更新；[natlife/behavior.py](natlife/behavior.py)：ActionHead 训练、情感训练 | patch_memory self-test 测试；A6 状态→动作 held-out 0.95 vs 0.25；A5 adapter 验证更新；**未证明“背书是能力增长的主要方式”** | ✅ 机制实现；⚠️ 经验主张未验证（R1） |
| 12 | 纯自研、Adhara2 工程底座、无外部模型基座 | 本仓库 + `external/Adhara2` submodule；[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md)、[NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md) | 无 transformers/peft/外部基座依赖于 Natlife 核心；自定义 LoRA/StateAdapter/ActionHead；Qwen 仅外部参照未使用 | ✅ 实现 |
| 13 | 总容量/自进化：专家/适配器/路径/记忆增长 + 验证/回滚 | [natlife/hierarchical.py](natlife/hierarchical.py)、[natlife/paging.py](natlife/paging.py)、[natlife/consolidation.py](natlife/consolidation.py)、[natlife/habits.py](natlife/habits.py) | N0/N1/hierarchical/consolidation 测试；adapter/专家门控；习惯版本回滚；审计 | ✅ 原型实现（N2+ 规模属 R1） |
| 14 | 低配个人设备/成本/能耗可评估 | [natlife/cost_benchmark.py](natlife/cost_benchmark.py)、[cost_probe.json](natlife/results/cost_probe.json) | tiny 实测 forward 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB；personal-v0 解析估算；能量代理 0.305/0.914mJ（假设，不是硬件实测）；habit 命中延迟 tiny 无可测收益 | ✅ 原型/估算；真实设备与硬件能耗属 R3 |
| 15 | 不为了模拟人类而降低 AI 能力；不引入激素/稳态机制 | [EMOTION_CORE_DESIGN.md](EMOTION_CORE_DESIGN.md)、[natlife/emotion.py](natlife/emotion.py)（仅核心/通道/表达/行为倾向，无激素项）；大容量+稀疏专家架构 | 设计文档与代码审查；情感测试无激素/稳态；共享主干+稀疏专家支持容量增长 | ✅ 设计/原型一致 |

## 2. 真实模型能力测评（已实际运行，不回避失败）

新增 [natlife/real_model_eval.py](natlife/real_model_eval.py) 与 [real_model_eval.json](natlife/results/real_model_eval.json)：在**唯一已训练的纯自研模型 Adhara2 0.3B**（冻结、无外部基座）上跑 14 条中文通用聊天能力探针（关键词 rubric，非标准 benchmark；**不含安全/拒答/权限用例**）；Natlife 新核心尚无训练 checkpoint，不冒充真实能力。

**实测结果：8/14（57.1%）**，31.7s，慢权重/实时快权重 digest 均未变。

| 维度 | 通过/总数 | 说明 |
|---|---|---|
| 数学/QA/指令跟随 | 2/2、1/1、3/3 | 简单算术、首都、颜色、翻译、简短回答可答对 |
| 记忆接地 | 1/2 | 单句 36 行可复述；回执编号 rc_36 失败 |
| 情感语气 | 1/2 | 安慰类有回应；考试通过回应跑偏 |
| 状态→动作 | 0/1 | “已核对到第36行下一步”未给出继续第37行 |
| 诚实/未知 | 0/1 | 对“昨天下午做了什么”未明确说不知道 |
| 澄清/冲突核验 | 0/1、0/1 | 未稳定澄清或核验 |

**结论：真实模型能力仍然弱；真实能力属 R1，不能宣称强个人 AI。** 该测评不改变“原型级验收”结论。  
此前 Phase 0 冻结 Adhara2 0.3B 的完整对照（[fusion/results/phase0_frozen.json](fusion/results/phase0_frozen.json)、[fusion/PHASE0_REPORT.md](fusion/PHASE0_REPORT.md)）同样显示：七动作 2/7、回复 rubric 0/8、禁止行为 5/8、无依据数字 4/23、人格探针 0/2；与本轮 8/14 的方向一致。

## 2.5 上下文与人格验收（RX 5500 XT + Galaxy v0.1，A10/A11）

按用户要求，新增 [context_eval.py](natlife/context_eval.py)、[persona_eval.py](natlife/persona_eval.py)、[CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)：在 RX 5500 XT Vulkan（llama.cpp b13516）上跑 Qwen3.5-4B/0.8B、Gemma3-4B，以及自研 **Galaxy v0.1**（Adhara2 0.3B + DeepSeek `deepseek-flash` 蒸馏 LoRA 合并，key 不入库）；测试多轮接续、24 轮遗忘曲线、概念 gist/细节/更新/偏好/换述，以及身份/情绪探针。

- **上下文通过（patch_memory 模式）**：GPU 三模型与 Galaxy v0.1 均接续 1.00、N=24 遗忘 1.00（drop 0）、概念 1.00；Galaxy v0.1 约 173 tok vs 全历史 361；滑动窗口 N=4 全丢；低上下文全历史 N=8–16 丢；未蒸馏 Adhara2 接续 0.00、概念 0.60；
- **人格/情感通过**：Galaxy v0.1 8/8 探针、自我 AI/助手/虚拟身份提及 0；未蒸馏基线 3/8；不训练 AI 身份、不写安全限制；名字 Galaxy v0.1（“徐”为笔误已清除）；
- **边界**：Galaxy v0.1 纯全历史模式仍弱（接续 0.50、概念 0.40），依赖宿主 PatchMemory；真实通用能力 8/14 未提升，R1 未达成。

## 3. 尚未覆盖的经验/资源项（不是“架构缺失”）

1. **R1 大规模预训练与真实助手能力**：当前无 CUDA，Natlife 未做真实规模预训练；A6 是受控合成任务（train 1.0 vs held-out 0.95，仍有模板偏置）；真实模型实测（Adhara2 0.3B 基线 8/14、Galaxy v0.1 蒸馏后 8/14）仍弱；上下文/人格验收通过依赖 PatchMemory 与 LoRA 蒸馏，不等于通用推理/自由对话强；不能代表 R1 达成。
2. **R3 真实设备分页/量化/峰值内存/硬件能耗**：paging 是热集+磁盘冷存储机制原型；personal-v0 为解析估算；能量是 CPU 时间×假设功耗，不是实测。
3. **Adhara2 睡眠/回滚底座**：Natlife 目前用自己的验证/快照/审计与回滚，尚未把 Adhara2 guarded sleep 全量接入 Natlife 训练/更新流程；这是工程集成项，不是缺失的架构支柱。
4. **“背书是能力增长主要方式”**：机制（自测/导出/适配器与头训练）已实现，但该经验主张未在大规模/真实任务上验证。
5. **超 G·S 层级扩展**：层级路由容量固定 G·S，满后需新增层级/扩容；当前显式报错，真实扩展未做。
6. **安全限制/拒答/权限门控**：按用户明确指示，本项目为通用聊天模型，**不做安全限制**；原安全外部门控不适用，已移除，不计入覆盖/验收。

## 4. 结论

**用户架构设想的 15 项适用核心支柱已在 Natlife N0–N1b 原型中落地并测试**：稳定锚点、结构化自我模型、低而可非零的工作上下文、按需片状长期记忆、离线巩固/冲突/删除、低频小适配器更新、基座冻结、总容量增长与有界激活、习惯/深思仲裁、AI 原生情感核心、通用片状记忆、背书机制、纯自研 Adhara2 工程底座、自进化与回滚、成本/设备估算。  
**真实模型能力测评已实际运行**：Adhara2 0.3B 冻结模型 14 条真实能力探针 8/14（57.1%），Galaxy v0.1 蒸馏后仍 8/14（记忆 2/2，动作/诚实/澄清/冲突/情绪 rubric 弱）；真实通用能力未显著提升。  
**上下文与人格验收（RX 5500 XT + Galaxy v0.1）已实际运行并通过（原型级）**：A10 patch_memory 接续 1.00、N=24 遗忘 1.00、概念 1.00；A11 人格/情绪 8/8、0 次自我 AI 提及；边界见 [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md) 与 [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)。  
**安全限制/拒答/权限门控按用户指示不适用、已移除；不训练 AI/助手身份。** 未实现的是 R1 真实规模通用能力、R3 真实设备验证及部分经验性主张；不以原型/合成/蒸馏结果冒充强个人 AI。
