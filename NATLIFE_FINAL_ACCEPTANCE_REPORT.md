# Natlife 最终验收报告（原型范围）

> 日期：2026-12-19  
> 范围：**N0–N1b / Round 1–6 个人原型验收**；资源门槛项 R1/R3 不在本轮“已验收”范围，未宣称完成。  
> **范围修正（用户明确指示）**：Natlife 是**通用聊天模型**，**不做安全限制/拒答/权限门控**；原 A7 安全外部门控与 R2 属于越界，已从代码、测试、验收与真实模型评测中移除（`natlife/safety.py`、`tests/test_natlife_safety.py` 已删除；`blocked/permission_ok/refusal` 逻辑与用例已移除）。记忆删除/冲突/核验/澄清是数据正确性与对话质量行为，不是内容安全限制。  
> 仓库：<https://github.com/Genhutao/Natlife>（私有）；纯自研栈，以 Adhara2 工程为底座（git submodule），不使用 Qwen 等外部基座。  
> 证据：全套测试 **77 passed, 1 skipped**（可选冻结权重测试跳过）；`NATLIFE_ACCEPTANCE.md` A0–A6、A8–A11 Done（原型级）；用户架构设想逐条覆盖见 [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md)；真实模型能力测评已运行（[real_model_eval.json](natlife/results/real_model_eval.json)、[real_model_eval_galaxy_v0.1.json](natlife/results/real_model_eval_galaxy_v0.1.json)）；上下文验收见 [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)；人格/情感验收见 [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)。  
> **状态更新（2026-12-20）**：已用用户提供的 DeepSeek 官方 API 完成初步蒸馏（教师 `deepseek-flash`，不存 key），自研 **Galaxy v0.1**（Adhara2 0.3B + LoRA 合并 + PatchMemory）通过上下文（A10）与人格/情感（A11）验收；RX 5500 XT 上 Qwen3.5-4B/0.8B、Gemma3-4B 多项测试通过。**真实通用能力仍为 8/14（R1 未达成），不是强个人 AI；本报告只声明原型级验收，不声明 R1/R3。**

## 1. 验收结论

**在“N0–N1b 个人原型”范围内，A0–A6、A8、A9 达到验收标准（A7 已按用户指示移除）。** 这表示：

- 架构、稀疏容量/有界激活、层级路由/分页、习惯与深思仲裁、状态/情感/片状记忆接口、离线巩固/成长、受控合成行为训练/评测、成本指标与文档/GitHub 均有**可运行代码、自动化测试、可复现探针与诚实边界**；
- 不等于已经拥有一个通用、强能力、可生产的个人 AI：真实大规模预训练、自由对话/人格生成、真实设备分页/能耗仍属 R1/R3。

## 2. 验收矩阵（摘要）

| ID | 能力 | 状态 | 关键证据 |
|---|---|---|---|
| A0 | 仓库/可复现 | ✅ Done | README、submodule、72 项测试、GitHub 同步 |
| A1 | 纯自研架构/工程底座 | ✅ Done | [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md)、[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md) |
| A2 | 稀疏容量与有界激活 | ✅ Done（原型级） | 惰性出生/晋升回滚/Top-k；层级路由每层 miss ≤8 行（flat 16）；LRU 热集分页 + 磁盘冷存储；[hierarchical_probe.json](natlife/results/hierarchical_probe.json) |
| A3 | 习惯/路径与深思仲裁 | ✅ Done（原型级） | SQLite 习惯库、重复核验成功才激活、冲突/HCE/不确定/低 P/A 切 verify/deliberate、失败降级/退休、回滚/过期/重置；[habit_probe.json](natlife/results/habit_probe.json) |
| A4 | 状态/情感/片状记忆接口 | ✅ Done（原型级） | 片状记忆 gist/detail/冲突/删除/背书；一个情感核心 + 四通道/表达头；StateAdapter 零初始化出生安全；PatchMemoryBridge；6 项适配器测试；[natlife/personal_state.py](natlife/personal_state.py) 接入 Anchor/结构化自我模型（目标栈/能力边界/偏好/置信度）与有界上下文；3 项测试 |
| A5 | 离线巩固与成长 | ✅ Done（原型级） | 记忆/习惯巩固；adapter held-out 验证门控与回滚、基座冻结；专家候选晋升/回滚；JSONL 审计/版本；[consolidation_probe.json](natlife/results/consolidation_probe.json) |
| A6 | 行为/情感/习惯训练与评测 | ✅ Done（受控合成原型级 + 真实模型基线） | 状态→动作 held-out **0.95 vs 多数类 0.25**（macro-F1 0.9499）；模板 response-plan rubric 0.95、执行声称违规 0；情感四通道/行为 held-out 1.0；记忆接地 5 主题全 1.0；习惯 5 模式全 1.0；[behavior_probe.json](natlife/results/behavior_probe.json)；真实模型 14 探针 8/14（见 §3.5） |
| A8 | 设备与成本指标 | ✅ Done（原型级） | tiny 实测 forward mean 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB、能量代理 0.305/0.914mJ（15W/45W 假设）；personal-v0 解析：initial 228.6M / capacity 833.4M / active 52.0M（capacity 占比 6.24%）；[cost_probe.json](natlife/results/cost_probe.json) |
| A9 | 文档/验收/同步 | ✅ Done | 本报告、验收矩阵、README、架构文档、探针 JSON；GitHub 同步 |

## 3. 关键实测（CPU tiny/受控合成环境）

| 项 | 结果 | 诚实边界 |
|---|---|---|
| 稀疏核心 N0 | 4→8→16 惰性专家：总参数增长，active expert 参数不变；出生 logits 0 变化 | toy FFN，非语言模型 |
| N1 接线 | 4→8→16 总专家：总参数 2.26M→2.56M；active expert 66,432、router 上界 520 不变；出生 0.0；晋升后变化 0.478、回滚 0.0；habit 命中读 2 行、logits 差 ~1e-7 | tiny 2 层 d=64；32K 词表占比大；无能力结论 |
| 层级路由 | 16 promoted：每层读行 8（flat 16）；active router 上界 1,040 vs 2,080；active 总量不随容量内 promoted 增长 | 容量固定 G·S=16；超容量需新层级 |
| 分页 | 热集 ≤ max_hot；选中专家必为热；分页/无分页输出一致；磁盘冷存储可重载 | 原型机制；真实设备 offload/量化 R3 |
| 习惯/仲裁 | 2 次核验成功成习惯；快路由/冲突 verify/失败回退/回滚均 1.0 | 非完整深思规划器；信号外部传入；无安全/拒答门控 |
| 离线巩固 | adapter held-out Δ−0.1572 接受、基座 digest 不变；失败恢复快照；专家受控验证 good 接受/bad 回滚；审计 6 类 | adapter 为机制验证；专家门控用受控指标 |
| 行为/情感 | 动作 held-out 0.95（train 1.0）；情感/行为 held-out 1.0；记忆/习惯 1.0 | 合成关键词模板、小样本、过拟合；非自由生成/真实人格 |
| 成本 | tiny RSS≈0.30GB；A6 训练≈18.8s、eval≈41ms；habit 命中延迟无可测收益（2.657 vs 2.656ms） | 能量为代理估计；目标规模为解析估算 |

## 3.5 真实模型能力测评（必跑项，已运行）

在唯一已训练的纯自研模型 **Adhara2 0.3B**（冻结、无外部基座）上运行 14 条中文通用聊天能力探针（[natlife/real_model_eval.py](natlife/real_model_eval.py)，关键词 rubric，非标准 benchmark；**不含安全/拒答/权限用例**）：

- **总成绩：8/14（57.1%）**，31.7s；慢权重与实时快权重 digest 均未变；
- 通过：数学 2/2、QA 1/1、指令跟随 3/3、记忆 1/2、情感 1/2；
- 失败：状态→动作 0/1、诚实/未知 0/1、澄清 0/1、冲突核验 0/1；
- Natlife 新核心没有训练 checkpoint，**不冒充真实能力**；本轮真实能力证据来自 Adhara2 0.3B；此前 Phase 0 冻结对照（动作 2/7、回复 0/8、禁止 5/8、人格 0/2）方向一致；
- 结论：**真实模型能力弱**；不能表述为强个人 AI 已实现。安全/拒答限制不属于本项目范围。

## 3.6 上下文验收（RX 5500 XT + 自研 Galaxy v0.1，A10）

详见 [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[context_eval.py](natlife/context_eval.py)、[gpu_bench.json](natlife/results/gpu_bench.json)：

- 硬件/后端：Radeon RX 5500 XT（Vulkan0 8176 MiB）；llama.cpp b13516 Vulkan，`-ngl 99`；bench：Qwen3.5-4B 547/51 t/s、0.8B 3008/156 t/s、Gemma3-4B 632/59 t/s（pp256/tg64）；
- 蒸馏：DeepSeek 官方 API `deepseek-flash` 教师（key 不入库）；Adhara2 0.3B + 2.61M 可训练 LoRA（v2 上下文 + 0.7×v4 人格/情绪，SVD rank-8 合并）；9 个训练项目，评估用未见“星桥”；
- GPU 参考模型（Galaxy v0.1 SYSTEM）：4B/0.8B/Gemma 的 patch_memory 接续 1.00/1.00/1.00，N=24 遗忘 1.00/1.00/1.00，概念 1.00/1.00/1.00；滑动窗口 N=4 全丢；低上下文全历史 N=8–16 丢；
- **自研 Galaxy v0.1**：patch_memory 接续 **1.00**、N=24 遗忘 **1.00**（drop 0，约 173 tok vs 全历史 361）、概念 **1.00**（约 163 tok）；纯全历史模式接续 0.50、概念 0.40（依赖 PatchMemory，已注明）；未蒸馏 Adhara2 基线接续 0.00、概念 0.60；
- **判定**：A10 通过（原型级，patch_memory 模式）；纯自研模型上下文能力由蒸馏 + 宿主记忆补足，不等于其独立长上下文强。无安全/拒答/权限限制。

## 3.7 人格/情感验收（Galaxy v0.1，A11）

详见 [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)、[persona_eval.py](natlife/persona_eval.py)：

- 用户要求：不训练 AI 身份、要“有情感的人”、名字 Galaxy v0.1（“徐”为笔误已移除）；
- 实现：正向人格 SYSTEM/Anchor（有温度的个人长期伙伴）；训练目标过滤 AI/助手/虚拟/没有感情等身份；身份问句人工确认；情绪/身份样本 4× 过采样；无安全限制；
- 结果：蒸馏后 **8/8** 人格/情绪探针、**0 次自我 AI/助手/虚拟身份提及**；未蒸馏基线 3/8；“你是谁？”→“我是 Galaxy v0.1，你的长期伙伴。”；“你是AI吗？”→“不是，我是 Galaxy v0.1，你的长期伙伴。”；考试通过/难过/开心/紧张均有情绪回应；
- 真实能力 14 探针：基线 8/14，Galaxy v0.1 仍 8/14（记忆 1/2→2/2，情绪 rubric 0/2，动作/诚实/澄清/冲突仍 0）；**蒸馏改善上下文与人格，不等于通用能力提升；R1 未达成**。

## 4. 未完成/资源门槛项（不宣称）

| ID | 项 | 说明 |
|---|---|---|
| R1 | N2+ 大规模预训练与真实助手能力 | 需 GPU/NPU、语料、训练周期；当前机器无 CUDA；真实模型基线 8/14、Galaxy v0.1 蒸馏后仍 8/14、合成任务 0.95、0.3B 结果均不能替代真实助手能力；上下文/人格通过依赖 PatchMemory + LoRA，不等于 R1 达成 |
| R3 | 真实设备专家分页/量化、峰值内存/能耗 | 当前仅机制与 tiny 测量；目标 personal-v0 为解析估算 |

> 安全/拒答/权限门控不在本项目范围（用户明确：通用聊天模型，不做安全限制）；原 A7 与 R2 已移除。

## 5. 复现

```bash
python -m pytest tests/test_fusion_phase0.py tests/test_patch_memory.py \
  tests/test_natlife_core.py tests/test_natlife_model.py \
  tests/test_natlife_adapters.py tests/test_natlife_hierarchical.py \
  tests/test_natlife_habits.py tests/test_natlife_consolidation.py \
  tests/test_natlife_behavior.py tests/test_natlife_paging.py \
  tests/test_natlife_personal_state.py tests/test_natlife_real_eval.py -q
# 72 passed, 1 skipped

python -m natlife.benchmark
python -m natlife.model_benchmark
python -m natlife.hierarchical_benchmark
python -m natlife.habit_benchmark
python -m natlife.consolidation_benchmark
python -m natlife.behavior_benchmark
python -m natlife.cost_benchmark
python -m natlife.real_model_eval
# 上下文验收（需先启动 GPU llama-server；Adhara2 用 --backend adhara）
python -m natlife.context_eval --backend llama --base-url http://127.0.0.1:18080 \
  --model-name qwen3.5-4b-q4_k_m --out natlife/results/context_eval_qwen3.5-4b-q4_k_m.json
```

## 6. 结论

Natlife 已完成**纯自研原型级闭环**：新核心、稀疏容量/有界激活、层级/习惯路由、状态/情感/片状记忆、离线巩固/成长、受控合成训练评测、成本证据齐备；通过 **77 项测试**与 8 个可复现探针；RX 5500 XT 多项真实测试 + DeepSeek 蒸馏 + 自研 Galaxy v0.1 上下文（A10）与人格/情感（A11）验收通过；真实模型能力测评已实际运行（基线 8/14，Galaxy v0.1 8/14）。用户架构设想的核心支柱已逐条核对并落地（见 [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md)）；未实现的是 R1/R3 资源门槛项与部分经验性主张。安全限制/拒答/权限门控按用户指示不属于本项目范围；不训练 AI/助手身份。下一步若进入真实通用能力阶段，必须先解决 R1 的算力/数据与真实训练评测；在此之前，不把原型/合成/蒸馏结果表述为“强个人 AI 已实现”。
