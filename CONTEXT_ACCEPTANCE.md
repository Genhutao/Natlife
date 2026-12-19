# 上下文验收报告（多轮接续 / 遗忘曲线 / 概念上下文）

> 日期：2026-12-20  
> 人格：**Galaxy v0.1**（有情感的个人长期伙伴；训练与提示不注入 AI/助手身份，见 [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)）  
> 结论：**A10 通过（原型级）**。系统级（RX 5500 XT 本地参考模型 + 宿主 PatchMemory）与自研模型（Adhara2 0.3B + DeepSeek 蒸馏 LoRA + PatchMemory）均通过多轮接续、24 轮不快速遗忘、概念上下文与更新不复活旧值；纯自研模型仅在 `patch_memory` 模式下达标，纯全历史模式仍弱（见 §5 限制）。
>
> **范围说明**：按用户明确指示，本项目是通用聊天模型，**不做安全限制/拒答/权限门控**；本验收不含任何安全/拒答用例。

## 1. 硬件、后端与蒸馏环境

- GPU：**Radeon RX 5500 XT**（Vulkan0，8176 MiB，7382 MiB free；AMD proprietary driver）。
- 推理：**llama.cpp b13516 Windows Vulkan**（`llama-server.exe -ngl 99 -c 4096 -t 6`）；`llama-bench` 实测（`pp256`/`tg64`）：
  - Qwen3.5-4B Q4_K_M：547.18 / 51.24 t/s；Qwen3.5-0.8B Q8_0：3008.07 / 155.62 t/s；Gemma3-4B Q4_K_M：631.60 / 58.67 t/s（详见 [gpu_bench.json](natlife/results/gpu_bench.json)）。
- 自研学生：**Adhara2 0.3B**（冻结基座）+ 自定义 LoRA（100 个模块，r=8，**2,611,200 可训练参数**，适配器约 10 MB，本地 `natlife/adapters/`，不入库）。
- 教师：**DeepSeek 官方 API**（`deepseek-flash`，OpenAI 兼容；API key 仅通过环境变量使用，**不写入仓库/日志**）；也可用本机 GPU 的 Qwen3.5-4B 做 dry-run。
- 蒸馏数据：9 个训练项目（青岚/远舟/北辰/云栖/松间/山岚/星河/听雨等）的预算、负责人、评审、概念、更新、组合细节、偏好与情绪/身份对话；**评估使用完全未见的“星桥”项目**。最终数据 236 行（通用/情绪/身份样本 4× 过采样，细节/回访查询 2×）；生成脚本见 [distill.py](natlife/distill.py)，数据见 [distill_context_deepseek.jsonl](natlife/data/distill_context_deepseek.jsonl)。
- 最终适配器：`adhara_galaxy_v0.1_lora.pt` = v2（上下文）与 v4（人格/情绪）两个 LoRA 经 **SVD rank-8 加权合并**（w_v4=0.7），`distill merge` 可复现（与产物 max diff 0.0）。训练记录：[distill_probe_galaxy_v2.json](natlife/results/distill_probe_galaxy_v2.json)、[distill_probe_galaxy_v4.json](natlife/results/distill_probe_galaxy_v4.json)。

## 2. 测试设计

脚本化中文对话；事实：项目“星桥”、预算 128,460 元（后更新 131,200 元）、负责人周宁、评审下周五、偏好“简洁、先给结论”；32 组无关闲聊作干扰。

四种上下文策略（[context_eval.py](natlife/context_eval.py)）：
1. `sliding_window`：最近 2 轮（快速遗忘基线）；
2. `full_history_limited`：全历史但按 **420 字符低预算**截断最旧轮；
3. `full_history_unlimited`：全历史（上下文内，token 随轮数增长）；
4. `patch_memory`：`PatchMemory` + `PatchMemoryBridge` 的 gist/claim/concept 摘要（≤5 条/480 字符）+ 最近 1 轮；更新时删除旧 source，旧值不复活。

三个脚本：continuation（接续/细节/更新/回访）、forgetting（N=0,4,8,16,24 轮闲聊后回忆 4 事实）、concept（gist/预算负责人/更新/偏好/换述）。

## 3. 实测结果

### 3.1 多轮接续（continuation，pass rate；4 查询；括号为平均 prompt tokens）

| 模型 | sliding_window | full_history_limited | full_history_unlimited | patch_memory |
|---|---:|---:|---:|---:|
| Qwen3.5-4B Q4_K_M（GPU） | 0.25 | 1.00 | 1.00 | **1.00** (192) |
| Qwen3.5-0.8B Q8_0（GPU） | 0.25 | 0.75 | 0.75 | **1.00** (180) |
| Gemma3-4B Q4_K_M（GPU） | 0.25 | 1.00 | 1.00 | **1.00** (187) |
| **Galaxy v0.1（Adhara2+LoRA，CPU）** | 0.00 | 0.50 | 0.50 | **1.00** (168) |
| Adhara2 0.3B base（未蒸馏，CPU） | 0.25 | 0.25 | 0.25 | 0.00 (181) |

### 3.2 遗忘曲线（forgetting，4 事实回忆率；N=闲聊轮数）

| 模型 / 策略 | N=0 | N=4 | N=8 | N=16 | N=24 | drop | 平均 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 125 |
| Qwen3.5-4B full_history_limited | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 287 |
| Qwen3.5-4B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 429 |
| **Qwen3.5-4B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **190** |
| Qwen3.5-0.8B sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 125 |
| Qwen3.5-0.8B full_history_limited | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 287 |
| Qwen3.5-0.8B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 429 |
| **Qwen3.5-0.8B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **190** |
| Gemma3-4B sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 132 |
| Gemma3-4B full_history_limited | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 311 |
| Gemma3-4B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 469 |
| **Gemma3-4B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **200** |
| **Galaxy v0.1 patch_memory** | 1.00 | 0.75 | 1.00 | 1.00 | **1.00** | **0.00** | **173** |
| Galaxy v0.1 full_history_unlimited | 1.00 | 0.50 | 0.00 | 0.50 | 0.25 | 0.75 | 361 |
| Galaxy v0.1 sliding_window | 1.00 | 0.25 | 0.00 | 0.25 | 0.00 | 1.00 | 113 |
| Adhara2 base patch_memory | 1.00 | 0.25 | 1.00 | — | — | 0.00 | 178 |

### 3.3 概念上下文（concept，5 查询：gist/预算负责人/更新/偏好/换述）

| 模型 | sliding_window | full_history_limited | full_history_unlimited | patch_memory |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 0.20 | 0.40 | 1.00 | **1.00** (182) |
| Qwen3.5-0.8B | 0.20 | 0.40 | 1.00 | **1.00** (177) |
| Gemma3-4B | 0.20 | 0.40 | 1.00 | **1.00** (185) |
| **Galaxy v0.1** | 0.20 | 0.40 | 0.40 | **1.00** (163) |
| Adhara2 base | 0.00 | 0.20 | 0.20 | 0.60 (175) |

要点：
- 所有模型滑动窗口下 **4 轮闲聊后事实基本全丢**；低上下文全历史在 8–16 轮后丢；**patch_memory 在 24 轮后仍 1.00**，prompt 约 168–200 tokens，明显低于全历史 unlimited（429–633 tokens）。
- 更新预算后，patch_memory 下 Galaxy v0.1 与三个 GPU 模型均返回 131,200 且不带旧值 128,460（旧 source 删除）；滑动窗口出现编造/旧值。
- 概念 gist、细节、偏好与换述在 patch_memory 下 Galaxy v0.1 与 GPU 模型均 1.00。

## 4. 验收判定

| 验收项 | 标准 | 结果 | 判定 |
|---|---|---|---|
| C1 多轮接续 | patch_memory ≥0.8（GPU 与自研）；全历史参考 | GPU 1.00/1.00/1.00；Galaxy v0.1 **1.00**；滑动 0.00–0.25 | ✅ 通过 |
| C2 不快速遗忘 | patch_memory N=24 ≥0.75、drop ≤0.25；滑动/低上下文明显下降 | GPU 与 Galaxy v0.1 均 N=24 **1.00**、drop **0.00**；滑动 N=4 0–0.25；低上下文 N=8–16 0 | ✅ 通过 |
| C3 概念上下文 | patch_memory ≥0.8；更新不复活旧值；滑动 ≤0.4 | GPU 与 Galaxy v0.1 均 **1.00**；更新全通过；滑动 0.20 | ✅ 通过 |
| C4 token 成本 | patch_memory 显著低于全历史且不随轮数增长 | Galaxy v0.1 173 vs 361；4B 190 vs 429；概念 163 vs 481 | ✅ 通过 |
| C5 自研模型上下文 | 自研 Galaxy v0.1 达 C1–C3 | continuation 1.00、N=24 1.00、概念 1.00（patch_memory 模式） | ✅ 通过（patch_memory 模式） |
| C6 人格/情绪 | Galaxy v0.1 不自我认同 AI、有情绪回应 | 8/8 探针通过，0 次自我 AI 提及；见 [PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md) | ✅ 通过 |

## 5. 诚实边界与残余风险

- 评分是关键词 rubric + 小型脚本化对话，不是标准长对话 benchmark；24 轮仍属中短程，100+ 轮、跨会话、多主题干扰、真实用户口语/错字未测。
- **Galaxy v0.1 仅在 `patch_memory` 模式下达标**：纯全历史模式 continuation 0.50、concept 0.40，明显弱于 GPU 参考模型；这说明自研 0.3B 目前依赖宿主 PatchMemory 提供记忆，而非自身长上下文能力。架构本身正是“低上下文 + 外部记忆”，因此验收按 patch_memory 模式判定，但不可宣称它具备独立长上下文能力。
- 0.3B 模型在细节组合（如“评审是什么时候？负责人是谁？”）上仍可能混淆；最终合并适配器已通过本套脚本，但更大规模/换述测试仍可能暴露错误。
- 本地 GPU 模型（Qwen3.5-4B/0.8B、Gemma3-4B）仅作参考/候选教师，不是 Natlife/Galaxy 基座；自研基座为 Adhara2 0.3B + LoRA。
- 蒸馏使用了 DeepSeek 官方 API 的 `deepseek-flash` 教师；`deepseek-v4-pro` 在测试中输出带思考过程，未用于最终数据。API key 未入库。
- 真实通用能力测评（[real_model_eval.py](natlife/real_model_eval.py)）仍为 **8/14**（冻结 Adhara2 基线），本次蒸馏主要针对上下文/人格/情绪，不等同于通用能力大幅提升；R1 真实规模能力仍未达成。
- 无安全限制/拒答/权限门控（用户明确要求）；不包含任何安全/拒答评测。

## 6. 复现

```bash
# 1) 生成蒸馏数据（需设置 DISTILL_API_KEY；不写入仓库）
export DISTILL_API_KEY=... DISTILL_BASE_URL=https://api.deepseek.com DISTILL_MODEL=deepseek-flash
python -m natlife.distill generate --out natlife/data/distill_context_deepseek.jsonl

# 2) 训练两个 LoRA 并做 SVD 加权合并（纯 CPU，约 3-4 分钟/个）
python -m natlife.distill train --data natlife/data/distill_context_deepseek.jsonl \
  --out natlife/adapters/adhara_context_lora_galaxy_v2.pt --epochs 2 --lr 8e-5 --grad-accum 4
python -m natlife.distill train --data natlife/data/distill_context_deepseek.jsonl \
  --out natlife/adapters/adhara_context_lora_galaxy_v4.pt --epochs 2 --lr 8e-5 --grad-accum 4
python -m natlife.distill merge --a natlife/adapters/adhara_context_lora_galaxy_v2.pt \
  --b natlife/adapters/adhara_context_lora_galaxy_v4.pt --w-b 0.7 \
  --out natlife/adapters/adhara_galaxy_v0.1_lora.pt

# 3) 自研模型上下文/人格验收
python -m natlife.context_eval --backend adhara --lora natlife/adapters/adhara_galaxy_v0.1_lora.pt \
  --model-name galaxy-v0.1 --out natlife/results/context_eval_galaxy_v0.1_final.json
python -m natlife.persona_eval --backend adhara --lora natlife/adapters/adhara_galaxy_v0.1_lora.pt \
  --model-name galaxy-v0.1 --out natlife/results/persona_eval_galaxy_v0.1_final.json

# 4) RX 5500 XT GPU 参考模型（先启动 llama-server，-ngl 99 -c 4096）
python -m natlife.context_eval --backend llama --base-url http://127.0.0.1:18080 \
  --model-name qwen3.5-4b-q4_k_m --out natlife/results/context_eval_qwen3.5-4b-q4_k_m.json
```
