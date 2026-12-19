# Natlife 验收清单（Acceptance Matrix）

> 目标：把 [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md) 的能力逐项做成**可运行、可测试、可复现**的验收证据；未达标项保持 `Partial`/`Planned`，不以探针或文档代替能力。
>
> 验收口径：**当前阶段为 N0–N1b 个人原型验收**（单机 CPU、可复现测试、接口/闭环/小规模行为训练与评测）；N2+ 大规模预训练与生产级部署需算力/数据决策，单独列为资源门槛项，不混入本轮“已验收”结论。
>
> 每项验收必须同时具备：① 可运行代码/接口；② 自动化测试；③ 可复现命令与结果；④ 文档/限制说明。
>
> **范围修正（用户明确指示）**：Natlife 是**通用聊天模型**，**不做安全限制/拒答/权限门控**；此前 A7 安全外部门控属于越界，已从代码、测试、验收与真实模型评测中移除（`natlife/safety.py`、`tests/test_natlife_safety.py` 已删除）。记忆删除/冲突/核验/澄清属于数据正确性与对话质量行为，不是内容安全限制。

## 1. 验收项

| ID | 能力 | 验收标准（Definition of Done） | 当前状态 | 证据/缺口 |
|---|---|---|---|---|
| A0 | 仓库与可复现 | GitHub 私有仓库同步；README 含快速开始；全套测试通过；无权重/密钥入库 | ✅ Done | [README.md](README.md)、GitHub `Genhutao/Natlife`；`72 passed, 1 skipped` |
| A1 | 纯自研架构与工程底座 | 新核心架构文档；纯自研、无外部基座；Adhara2 作为工程 submodule；明确复用/替换边界 | ✅ Done | [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md)、[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md)、`.gitmodules` |
| A2 | 稀疏容量与有界激活 | 真 Top-k 稀疏；惰性出生零扰动；总专家增长而 active expert 参数不变；习惯快路径只读 k 行；**miss 路径有界/层级路由**；晋升/回滚；专家分页/按需加载 | ✅ Done（原型级） | [natlife/hierarchical.py](natlife/hierarchical.py)（G=4/S=4/top_groups=1 每层 miss ≤8 行，flat 16 行；active 上界不变；7 项测试 + [hierarchical_probe.json](natlife/results/hierarchical_probe.json)）；[natlife/paging.py](natlife/paging.py)：LRU 热集 + 磁盘冷存储 + 可选 FFN 集成（选中专家必为热、热集≤max_hot、输出与无分页一致；3 项测试）；容量固定 G·S，超容量需新层级；真实设备 offload/量化属 R3 |
| A3 | 习惯/路径与深思仲裁 | 习惯/路径库（情境签名、P/A、版本、过期）；从重复成功轨迹离线形成；快路由命中；不确定/冲突/低 P/A 切深思；失效/回滚 | ✅ Done（原型级） | [natlife/habits.py](natlife/habits.py)、[natlife/runtime.py](natlife/runtime.py)、[tests/test_natlife_habits.py](tests/test_natlife_habits.py) 4 项 + [habit_probe.json](natlife/results/habit_probe.json)：重复核验成功才 active；冲突→verify、HCE/困惑→verify、不确定/新异/情境切换/低 P/A→deliberate、同分歧义→clarify；失败降级/退休、版本回滚、过期/重置；habit 路径 route_hint 生效。边界：不是完整深思规划器；P/A/HCE/困惑为外部信号；无安全/拒答门控；真实习惯获得曲线待 A6 |
| A4 | 状态/情感/片状记忆接口 | 片状记忆接口（gist/detail、冲突、删除、自测）；一个情感核心 + 四通道/表达头，内部状态驱动表达/行为；StateAdapter 将个人状态/情感/证据注入 NatlifeModel；零初始化出生安全；不模拟激素 | ✅ Done（原型级） | 片状记忆 7 测试；[natlife/emotion.py](natlife/emotion.py) + [natlife/adapters.py](natlife/adapters.py)；6 项适配器测试（情感映射可学习、状态出生安全、训练后状态改变输出、记忆删除改变状态/输出）；A6 受控合成情感/行为 held-out（四通道 1.0、行为 argmax 1.0）；真实个人情感/状态效果仍属 R1 资源门槛 |
| A5 | 离线巩固与成长 | 记忆摘要/去重/冲突/删除传播；背书/自测；习惯固化；适配器/专家仅在验证通过后晋升；版本化、回滚；个人数据不进共享基座 | ✅ Done（原型级） | [natlife/consolidation.py](natlife/consolidation.py)、[tests/test_natlife_consolidation.py](tests/test_natlife_consolidation.py) 4 项 + [consolidation_probe.json](natlife/results/consolidation_probe.json)：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter held-out 验证通过才接受（Δ−0.1572，base_unchanged=true），失败恢复快照；专家候选受控验证 good 接受/bad 拒绝回滚；JSONL 审计/版本；基座冻结。边界：tiny 未训练模型；专家门控用受控指标；真实能力提升/专家训练属 A6 |
| A6 | 行为/情感/习惯训练与评测 | 纯自研数据上的小规模训练；评测状态→动作、回复 rubric、记忆接地、情感表达/行为、习惯获得/失效、成本；独立 held-out；**真实模型能力测评**；不夸大能力 | ✅ Done（受控合成原型级 + 真实模型基线） | [natlife/behavior.py](natlife/behavior.py) 4 项测试 + [behavior_probe.json](natlife/results/behavior_probe.json)：合成状态→动作 held-out **0.95 vs 0.25**，macro-F1 0.9499，模板 rubric 0.95、执行声称违规 0，情感/行为 held-out 1.0，记忆/习惯 5 模式全 1.0；**真实模型** [real_model_eval.py](natlife/real_model_eval.py) 在 Adhara2 0.3B（冻结）**14 条**真实探针 **8/14（57.1%）**，动作/诚实/澄清/冲突 0；Natlife 新核心无训练 checkpoint。**边界**：合成任务过拟合；真实模型能力弱，R1 未达成；无安全/拒答限制；不能宣称强个人 AI |
| A8 | 设备与成本指标 | 定义目标配置；测 active 参数/峰值 RSS/延迟/能耗估计；习惯快路径相对普通路由的收益；容量增长下 active 峰值不升；给出诚实边界 | ✅ Done（原型级） | [natlife/cost_benchmark.py](natlife/cost_benchmark.py)、[cost_probe.json](natlife/results/cost_probe.json)：tiny 实测 forward mean 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB、能量代理 0.305/0.914mJ（15W/45W 假设，非硬件实测）；habit 命中只读 2 行但 tiny 延迟无可测收益（2.657 vs 2.656ms）；personal-v0 解析估算：initial 228.6M、capacity 833.4M、active 52.0M（capacity 占比 6.24%）、fp32 capacity 3.33GB/active 0.21GB；A6 训练≈18.8s、eval≈41ms；真实设备峰值/能耗/规模属 R3/R1 |
| A9 | 文档/验收/同步 | 验收矩阵、测试命令、结果 JSON、限制说明；GitHub 同步 | ✅ Done | 本文件 + [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md) + [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) + [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md) + README + 架构文档 + 各 probe JSON；GitHub `Genhutao/Natlife` 同步 |
| A10 | 上下文验收（接续/遗忘/概念） | RX 5500 XT 上多项测试；多轮接续正常；24 轮干扰后不快速遗忘；概念 gist/细节/更新/偏好/换述；自研模型同样达标；可复现 | ✅ Done（原型级，patch_memory 模式） | [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[context_eval.py](natlife/context_eval.py)、[gpu_bench.json](natlife/results/gpu_bench.json)、[context_eval_galaxy_v0.1_final.json](natlife/results/context_eval_galaxy_v0.1_final.json)：RX 5500 XT Vulkan 上 Qwen3.5-4B/0.8B、Gemma3-4B 与自研 Galaxy v0.1（Adhara2 0.3B + DeepSeek 蒸馏 LoRA）patch_memory 接续 1.00、N=24 遗忘 1.00、概念 1.00；滑动窗口 N=4 全丢；低上下文全历史 N=8–16 丢；自研模型纯全历史模式仍弱（0.5/0.4），已在报告注明 |
| A11 | Galaxy v0.1 人格/情感 | 不训练 AI/助手身份；有情感的人；名字 Galaxy v0.1；情绪探针通过；可复现 | ✅ Done（原型级） | [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)、[persona_eval.py](natlife/persona_eval.py)、[persona_eval_galaxy_v0.1_final.json](natlife/results/persona_eval_galaxy_v0.1_final.json)：蒸馏后 8/8 探针、自我 AI/助手/虚拟身份提及 0；未蒸馏基线 3/8；身份/情绪样本 4× 过采样；AI/助手/虚拟身份目标过滤；未写入 API key |

## 2. 资源门槛项（不混入本轮原型验收）

| ID | 项 | 说明 |
|---|---|---|
| R1 | N2+ 大规模 Natlife 预训练/继续训练 | 需 GPU/NPU、语料与训练预算；当前机器无 CUDA；不能声称已完成或已具备强语言/助手能力 |
| R3 | 设备端专家分页/量化实测 | 需目标设备与真实模型规模；原型只验证机制与计数 |

> 安全/拒答/权限门控不在本项目范围（用户明确：通用聊天模型，不做安全限制）；原 A7 与 R2 已移除。

## 3. 本轮目标（Round 1）

- [x] A0 仓库初始化并 push
- [x] A4（接口/接线）：EmotionCore + 四通道/表达头、StateAdapter、PatchMemory 状态桥接接入 NatlifeModel；零初始化出生安全；测试（`tests/test_natlife_adapters.py` 6 项）
- [x] A9：验收矩阵、README、架构文档更新；GitHub push
- 下一轮：A2 miss 路径/层级路由与专家分页；A3 习惯/深思仲裁闭环；A5 离线巩固闭环；A6 行为训练/评测；A8 成本指标

> 当前全套测试：**77 passed, 1 skipped**（`test_fusion_phase0.py`、`test_patch_memory.py`、`test_natlife_core.py`、`test_natlife_model.py`、`test_natlife_adapters.py`、`test_natlife_hierarchical.py`、`test_natlife_habits.py`、`test_natlife_consolidation.py`、`test_natlife_behavior.py`、`test_natlife_paging.py`、`test_natlife_personal_state.py`、`test_natlife_real_eval.py`、`test_natlife_context_eval.py`、`test_natlife_persona_eval.py`）。  
> **验收结论（原型范围）**：A0–A6、A8–A11 Done（原型级）；A7 安全外部门控按用户指示移除；**真实模型能力测评**：Adhara2 0.3B 基线 8/14，Galaxy v0.1 蒸馏后 8/14（记忆 2/2 改善，情绪/动作/诚实/澄清/冲突仍弱，R1 未达成）；**A10 上下文验收通过**：RX 5500 XT 三模型 + 自研 Galaxy v0.1（Adhara2 0.3B + DeepSeek 蒸馏 LoRA + PatchMemory）在 patch_memory 模式下接续 1.00、N=24 遗忘 1.00、概念 1.00；**A11 人格/情感通过**：8/8 探针、0 次自我 AI 提及、未蒸馏基线 3/8；**R1/R3 仍未达成，不是强个人 AI**；用户架构设想逐条覆盖见 [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md)。详见 [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md)、[CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)。

## 4. 进度日志

- **Round 1（完成）**：验收矩阵；N1b 情感核心/四通道/表达头、StateAdapter、PatchMemoryBridge 接入；6 项适配器测试；GitHub 同步。
- **Round 2（完成首轮）**：A2 层级分组路由 `router_mode="hierarchical"`，容量 16 内 miss 每层 ≤8 行、active 上界不随 promoted 增长；习惯命中只读 k 行；成本/RSS 探针；7 项测试；GitHub 同步。剩余：专家分页/超容量层级、A3/A5/A6 闭环。
- **Round 3（完成）**：A3 习惯库/仲裁/运行时闭环；持久化、形成、快路由、冲突/HCE/不确定/低 P/A 切深思/核验、失败降级/退休、版本回滚、过期/重置；4 项测试 + habit_probe；GitHub 同步。
- **Round 4（完成）**：A5 离线巩固/成长闭环：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter 验证门控/回滚/基座冻结；专家候选晋升/回滚；审计/版本；4 项测试 + consolidation_probe；GitHub 同步。
- **Round 5（完成）**：A6 受控合成小规模训练/评测：状态→动作 held-out **0.95 vs 0.25**（移除 blocked 类后）；模板 response-plan rubric 0.95；情感四通道/行为倾向；记忆接地 5 主题；习惯 5 模式；成本；4 项测试 + behavior_probe；GitHub 同步。
- **Round 6（完成，后按用户指示移除安全部分）**：A8 成本/设备探针（tiny 实测 + personal-v0 解析 + 能量代理）；A2 专家热集分页原型；A4/A2/A8/A9 收尾；最终验收报告；GitHub 同步。
- **Vision closure（完成）**：[natlife/personal_state.py](natlife/personal_state.py) 把 Anchor + 结构化自我模型（目标栈/能力边界/偏好/置信度）+ 情感 + 片状记忆组成状态向量，并提供有界、始终保留用户请求的上下文构建；3 项测试；[NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) 逐条核对架构设想；R1/R3 与经验主张仍列为未宣称。
- **安全范围修正（用户指示）**：Natlife 是通用聊天模型，不做安全限制/拒答/权限门控；已删除 `natlife/safety.py`、`tests/test_natlife_safety.py`、A7/R2，移除 `blocked/permission_ok/refusal` 逻辑与评测用例；真实模型评测改为 14 条一般能力探针。
- **真实模型能力测评（完成）**：[natlife/real_model_eval.py](natlife/real_model_eval.py) 在 Adhara2 0.3B（冻结）上跑 14 条真实探针：**8/14（57.1%）**；数学/QA/指令可答，动作/诚实/澄清/冲突 0；慢权重/快权重 digest 未变；约 32s；[real_model_eval.json](natlife/results/real_model_eval.json)。结论：真实能力弱；Natlife 新核心无训练 checkpoint；R1 未达成，不宣称强能力；无安全/拒答限制。
- **后续资源门槛项（未宣称完成）**：R1 N2+ 大规模预训练与真实助手能力；R3 真实设备专家分页/量化与峰值能耗实测。

## 5. 复现命令

```bash
python -m pytest tests/test_fusion_phase0.py tests/test_patch_memory.py \
  tests/test_natlife_core.py tests/test_natlife_model.py \
  tests/test_natlife_adapters.py tests/test_natlife_hierarchical.py \
  tests/test_natlife_habits.py tests/test_natlife_consolidation.py \
  tests/test_natlife_behavior.py \
  tests/test_natlife_paging.py tests/test_natlife_personal_state.py \
  tests/test_natlife_real_eval.py tests/test_natlife_context_eval.py \
  tests/test_natlife_persona_eval.py -q
python -m natlife.benchmark
python -m natlife.model_benchmark
python -m natlife.hierarchical_benchmark
python -m natlife.habit_benchmark
python -m natlife.consolidation_benchmark
python -m natlife.behavior_benchmark
python -m natlife.cost_benchmark
python -m natlife.real_model_eval
# 上下文验收（需先启动 GPU llama-server 或使用 --backend adhara）
python -m natlife.context_eval --backend llama --base-url http://127.0.0.1:18080 \
  --model-name qwen3.5-4b-q4_k_m --out natlife/results/context_eval_qwen3.5-4b-q4_k_m.json
python -m natlife.context_eval --backend adhara --model-name adhara2-0.3b --fast \
  --out natlife/results/context_eval_adhara2_base.json
# 自研 Galaxy v0.1 上下文/人格（需先按 CONTEXT_ACCEPTANCE.md 蒸馏/合并）
python -m natlife.context_eval --backend adhara --lora natlife/adapters/adhara_galaxy_v0.1_lora.pt \
  --model-name galaxy-v0.1 --out natlife/results/context_eval_galaxy_v0.1_final.json
python -m natlife.persona_eval --backend adhara --lora natlife/adapters/adhara_galaxy_v0.1_lora.pt \
  --model-name galaxy-v0.1 --out natlife/results/persona_eval_galaxy_v0.1_final.json
python -m natlife.real_model_eval --lora natlife/adapters/adhara_galaxy_v0.1_lora.pt \
  --out natlife/results/real_model_eval_galaxy_v0.1.json
```

> 每次能力变更后更新本表与证据；只有全部在范围项（A0–A6、A8、A9；A7 已按用户指示移除）达到 Done 才可宣告本轮验收完成。
