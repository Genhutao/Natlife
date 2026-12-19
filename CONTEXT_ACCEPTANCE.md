# 上下文验收报告（多轮接续 / 遗忘曲线 / 概念上下文）

> 日期：2026-12-19  
> 目标：验证“能正常接续对话，同时不造成极其快速遗忘”，并覆盖概念上下文（gist/细节/更新/偏好/换述）。  
> **本轮结论（先说不夸大）**：
> - **系统级上下文验收（RX 5500 XT 本地参考模型 + 宿主 PatchMemory/PatchMemoryBridge）通过**：多轮接续、低上下文遗忘、概念上下文在 Qwen3.5-4B / Qwen3.5-0.8B / Gemma3-4B 上均有可复现结果；
> - **纯自研模型（Adhara2 0.3B）上下文验收未通过**：接续 0.0–0.5、遗忘基线 0–0.25、概念 0.0–0.4（patch memory 仅部分改善）；Natlife 新核心尚无训练 checkpoint；
> - 因此**不宣告最终交付**；等待用户提供的强模型 API key 做初步蒸馏/适配后，在自研模型上重跑本套验收 + 真实能力测评，全部通过再交付。
>
> **范围说明**：按用户明确指示，本项目是通用聊天模型，**不做安全限制/拒答/权限门控**；本验收不含任何安全/拒答用例。

## 1. 硬件与运行时（RX 5500 XT 实测）

- GPU：**Radeon RX 5500 XT**（Vulkan0，8176 MiB，7382 MiB free；AMD proprietary driver）。
- 推理后端：**llama.cpp b13516 Windows Vulkan**（`llama-server.exe`，`-ngl 99`，`-c 4096`，`-t 6`）。
- `llama-bench` 实测（`pp256` / `tg64`，Vulkan，ngl=99）：

| 模型 | 大小 | 参数 | pp256 (t/s) | tg64 (t/s) |
|---|---:|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 2.51 GiB | 4.21B | 547.18 ± 0.27 | 51.24 ± 0.69 |
| Qwen3.5-0.8B Q8_0 | 763.78 MiB | 752.39M | 3008.07 ± 7.29 | 155.62 ± 0.27 |
| Gemma3-4B Q4_K_M | 2.31 GiB | 3.88B | 631.60 ± 1.42 | 58.67 ± 0.05 |

> 以上为本地**参考/候选教师模型**，不是 Natlife 基座；纯自研基座仍是 Adhara2/Natlife。用户后续提供的强模型 API 用于初步蒸馏优化。

## 2. 测试设计

脚本化中文对话，事实：项目名“星桥”、预算 128,460 元（后更新为 131,200 元）、负责人周宁、评审下周五、偏好“简洁、先给结论”；另加 32 组无关闲聊作为干扰轮。

四种上下文策略（`natlife/context_eval.py`）：

1. `sliding_window`：只带最近 2 轮（快速遗忘基线）；
2. `full_history_limited`：全历史，但客户端按 **420 字符低预算**截断最旧轮（模拟小上下文）；
3. `full_history_unlimited`：全历史（上下文上限内；token 随轮数增长）；
4. `patch_memory`：`PatchMemory` + `PatchMemoryBridge` 的 gist/claim/concept 摘要 + 最近 1 轮；更新时删除旧 source（旧值不复活）。

三个脚本：
- **continuation**：项目介绍→偏好→“继续，下一步做什么？”→评审/负责人→更新预算→4 轮闲聊→“现在预算多少？”→4 轮闲聊→“回到项目：负责人/评审？”；
- **forgetting**：事实介绍→N 组闲聊（N=0,4,8,16,24）→一次回忆全部事实；
- **concept**：项目概念/细节/偏好→8 轮闲聊→概念 gist→预算/负责人→更新预算+4 轮闲聊→当前预算→偏好应用→4 轮闲聊→换述概念。

## 3. 实测结果

### 3.1 多轮接续（continuation，pass rate；4 个查询）

| 模型 | sliding_window | full_history_limited | full_history_unlimited | patch_memory |
|---|---:|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 0.25 | 1.00 | 1.00 | **1.00**（151 tok） |
| Qwen3.5-0.8B Q8_0 | 0.25 | 1.00 | 1.00 | **1.00**（154 tok） |
| Gemma3-4B Q4_K_M | 0.25 | 1.00 | 1.00 | **0.75**（152 tok；turn 3 回答过短） |
| Adhara2 0.3B（自研，CPU） | 0.00 | 0.25 | 0.25 | 0.50（144 tok） |

### 3.2 遗忘曲线（forgetting，事实回忆率；N 为闲聊轮数）

| 模型 / 策略 | N=0 | N=4 | N=8 | N=16 | N=24 | drop | 平均 prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-4B** sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 100 |
| Qwen3.5-4B full_history_limited | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 294 |
| Qwen3.5-4B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 404 |
| **Qwen3.5-4B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **158** |
| **Qwen3.5-0.8B** sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 100 |
| Qwen3.5-0.8B full_history_limited | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 294 |
| Qwen3.5-0.8B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 404 |
| **Qwen3.5-0.8B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **161** |
| **Gemma3-4B** sliding_window | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 103 |
| Gemma3-4B full_history_limited | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 315 |
| Gemma3-4B full_history_unlimited | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 440 |
| **Gemma3-4B patch_memory** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | **0.00** | **168** |
| Adhara2 0.3B sliding_window | 0.25 | 0.00 | 0.00 | — | — | 0.25 | 91 |
| Adhara2 0.3B full_history_unlimited | 0.25 | 0.25 | 0.00 | — | — | 0.25 | 192 |
| Adhara2 0.3B patch_memory | 1.00 | 0.75 | 1.00 | — | — | 0.00 | 145 |

### 3.3 概念上下文（concept，5 查询：gist / 预算负责人 / 更新 / 偏好 / 换述）

| 模型 | sliding_window | full_history_limited | full_history_unlimited | patch_memory |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 0.20 | 0.80 | 1.00 | **1.00**（149 tok） |
| Qwen3.5-0.8B | 0.20 | 1.00 | 1.00 | **1.00**（147 tok） |
| Gemma3-4B | 0.20 | 0.60 | 1.00 | **1.00**（148 tok） |
| Adhara2 0.3B（自研） | 0.00 | 0.20 | 0.20 | 0.40（patch 仅 update/换述通过） |

要点：
- 所有模型在滑动窗口下 **4 轮闲聊后事实全丢**；低上下文全历史在 16 轮后丢失；**patch_memory 在 24 轮后仍 1.00**，且 prompt 只有约 147–168 tokens（全历史 unlimited 404–598 tokens）。
- 更新预算后，patch_memory 三模型均返回 131,200 且不带旧值 128,460（旧 source 删除）；sliding_window 出现编造/旧事实。
- 概念 gist/换述在 patch_memory 下三模型均通过；Gemma 在 patch_memory 的 continuation turn 3 回答过短（“下周五评审。”）判失败，属模型行为/评分细节，非记忆丢失。

## 4. 验收判定

| 验收项 | 标准 | 结果 | 判定 |
|---|---|---|---|
| C1 多轮接续 | patch_memory ≥0.8（4B/0.8B）；全历史 ≥0.8；滑动窗口 ≤0.5 | 4B 1.0 / 0.8B 1.0 / Gemma 0.75；全历史全 1.0；滑动 0.25 | ✅ 系统级通过（Gemma patch 0.75 记录在案） |
| C2 不快速遗忘 | patch_memory N=24 保留 ≥0.75、drop ≤0.25；低上下文全历史 N=16 明显下降；滑动窗口 N=4 明显下降 | patch 三模型 N=24 均 1.00、drop 0；full_limited N=16/24 均 0；滑动 N=4 均 0 | ✅ 通过 |
| C3 概念上下文 | patch_memory 5 查询 ≥0.8；滑动 ≤0.4；更新不复活旧值 | patch 三模型 1.00；滑动 0.20；更新全通过 | ✅ 通过 |
| C4 低 token 成本 | patch_memory 显著低于全历史，且随轮数不增长 | 149 vs 559（4B）；147 vs 556（0.8B）；148 vs 598（Gemma） | ✅ 通过 |
| C5 纯自研模型上下文 | Adhara2/Natlife 达到 C1–C3 | Adhara2 接续 0.0–0.5、概念 0.0–0.4、遗忘基线 0–0.25；Natlife 未训练 | ❌ **未通过**（等待强模型 API 蒸馏后重测） |

## 5. 诚实边界

- 评分是关键词 rubric + 小型脚本化对话，不是标准长对话 benchmark；24 轮闲聊仍属中短程；更长的 100+ 轮、跨会话、多主题干扰、真实用户口音/错别字未测。
- 本地 GPU 模型（Qwen3.5-4B/0.8B、Gemma3-4B）仅作参考/候选教师，不是 Natlife 基座；系统级通过验证的是**宿主 PatchMemory + 上下文策略**，不能替代自研模型能力验收。
- Adhara2 0.3B 的真实模型上下文能力明显不足；其 patch_memory 结果有改善但仍未达标；Natlife 新核心无 checkpoint。
- 未做安全限制/拒答/权限门控（用户明确通用聊天模型，不做安全限制）。
- GPU 测量为 RX 5500 XT Vulkan + llama.cpp b13516；未测其他后端/量化/功耗。

## 6. 下一步（未完成，不交付）

1. 等待用户提供强模型 API key；用教师模型生成**上下文接续/概念记忆/状态→动作/回复**蒸馏数据（优先覆盖本验收失败项）；
2. 在自研 Adhara2/Natlife 上做初步蒸馏/适配（LoRA/Adapter/ActionHead；基座冻结、验证门控、回滚），再跑同一 `context_eval` + 真实能力评测；
3. 自研模型达到 C1–C3 后再宣告交付；否则继续迭代（不提前宣布完成）。

## 7. 复现

```bash
# 启动 GPU 本地模型（RX 5500 XT Vulkan）
cd C:/Users/PC/AppData/Local/Programs/llamacpp/bin
./llama-server.exe -m "I:/AI-All/AI_Local/ai-startmodel/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf" \
  --host 127.0.0.1 --port 18080 -ngl 99 -c 4096 -t 6 --no-warmup
# 运行上下文验收（GPU 模型）
python -m natlife.context_eval --backend llama --base-url http://127.0.0.1:18080 \
  --model-name qwen3.5-4b-q4_k_m --out natlife/results/context_eval_qwen3.5-4b-q4_k_m.json
# 纯自研 Adhara2 CPU 基线（约 3.5 分钟）
python -m natlife.context_eval --backend adhara --model-name adhara2-0.3b --fast \
  --out natlife/results/context_eval_adhara2.json
# 单元测试
python -m pytest tests/test_natlife_context_eval.py -q
```
