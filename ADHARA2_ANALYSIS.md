# Adhara2（弧矢七）仓库全面分析

> 分析对象：<https://github.com/umr-xiaomai/Adhara2>  
> 克隆位置：`external/Adhara2/`（commit `800b7ee8475013a758451072fa1da386181cac15`，tag `v1.0.1`/`v2`，2026-12-16）  
> 权重与评测产物：Hugging Face `hoilai-ltd/Adhara2-0.3B`；已通过代理下载 0.3B 权重并校验 SHA256，评测 JSON 与运行日志存于 `external/adhara2_hf_artifacts/` 与 `hf_soul_full/`  
> 本报告基于：源码静态阅读、实际运行 128 项测试、tiny 模型 CPU 冒烟/性能测试、HF 上已发布的评测 JSON 与作者额外审计文件 `eval_results/v101_continual_growth_audit.json`，以及**代理多连接下载 0.3B 权重后的本机 CPU 独立复跑**（`eval_recall` 4 pairs、`eval_lifetime` 2 pairs；SHA256 与 `SHA256SUMS.txt` 一致）。大样本 0.3B 指标仍以作者公开产物为准，本机小样本用于一致性验证。

---

## 0. 一页结论（TL;DR）

**它是什么**：一个 **100% 从零实现的纯 PyTorch「活体记忆神经大脑」研究原型**：自研 ByteBPE 分词、GQA 混合注意力（局部 4K/全局 YaRN）、Titans 风格在线快权重、反事实无原文回忆训练、可生长深度/宽度/记忆脑区/路由微专家、保护性睡眠（回放 + SimPO + 64 探针 + 原子回滚）、每用户证据账本、限预算自主实验台、多租户隔离、写入准入门禁、完整服务端与 Web UI。代码约 **1.95 万行 Python**，**128 项测试在 CPU 上 30.55s 全部通过**。

**最强的地方**：
1. **工程完整度极高**：从分词、模型、训练、推理、服务、UI、多租户、安全门禁、部署脚本到测试与文档一体，依赖极少（torch/numpy/fastapi 等），无 transformers/vLLM 等外部 LLM 框架。
2. **保护性睡眠/回滚设计是亮点**：全量 CPU 快照覆盖参数/buffer/模块/生长脑区/微专家冻结标志；旧题 64 探针 + 近期巩固样本；慢路径与实时快权重路径双测；任一退化 >0.05 nats 即整包原子回滚；新回放必须带来平均损失下降；等。测试严格。
3. **无遗忘结构生长有严格不变量测试**：微专家输出投影零初始化，出生前后 **bit-for-bit** 一致；加层/加宽保函数；文档级 BOS 隔离与 KV-cache 等价性测试；v1.0.1 修复了 v1.0.0 的严重前向泄漏/birth 不一致（审计 exp3/3b 可证）。
4. **持续学习闭环与治理意识强**：证据账本（provenance/as_of/冲突/歧义拒答）、限预算自主实验台（先扣费后执行、独立场景复验才发布）、隐式不满/偏好对、写入准入与信任分、多租户快权重隔离、审计与遥测。
5. **诚实度总体高于一般开源项目**：MODEL_CARD 明确写 `memory_only=50%`、`corrected` 睡后降到 25%、0.3B 是 compact research preview；HF 还有一份自我审计，暴露了大量负结果。

**最需要警惕的地方（按严重程度）**：
1. **“权重记忆”远未达到宣传印象**：`eval_recall` 中 `memory_only = 50.0%`（= chance），`both` 与 `history_only` 完全相同（79.17%）；`eval_lifetime` 中睡后 retained 33%→67%，但 corrected 58%→25%；作者自己的多 seed 审计（exp1）也未显示睡眠/保护性睡眠稳定优于 no-sleep，且修正能力下降。`read_gate≈0.085`、`mem_to_h_ratio≈2.7%`、`mem/hist margin ratio≈0.5%` 从机制上解释了为什么纯权重几乎不影响输出。**当前真正有效的“记忆”主要是对话历史 + JSON 证据账本，不是纯神经权重。**
2. **若干文档声明与代码/数据不一致**：
   - 文档宣称微专家/记忆脑区是 **Top-2/Top-K 稀疏路由**；代码中 `top_k_experts=2`、`top_k_banks=2` 被定义但从未使用，实际是**独立 sigmoid 门控叠加所有激活专家/脑区**（soft 稀疏，读开销随数量线性增长）。commit 信息也写明 “non-competing micro-expert/bank gates”；文档未同步。
   - GitHub README/MODEL_CARD 宣称 `eval_recall.json`、`eval_lifetime.json` 已包含在仓库中，**GitHub 克隆里没有**；它们只在 HF 权重包中。`sleep_anchors.jsonl`、`tokenizer.json`、`soul.pt` 也只在 HF。
   - 文档版本/测试数仍是 `v1.0.0 / 125 tests`；实际仓库 tag 为 `v1.0.1`/`v2`，测试 **128** 项。
   - 1B/0.3B 参数量表个别行与代码实算有 0.2%–0.4% 小偏差；KV 表用 GiB 数值但标 GB（数值可对上，需注意单位）。
3. **证据账本的语义召回对真正改写失败**：作者自审 exp6 用 15 条真实同义改写测试，**所有阈值下召回 0/15**；因为真改写的词面相似度低（lex≈0.02）、余弦虽高（0.825）但被防误判守卫 `lex<0.20 and cos<0.92 → score=lex` 压回 0.02。测试里的 `lookup_semantic` 只验证了标点/包装词改写（例如“问一下…呀”），而非真正语义改写。
4. **SimPO 对齐报告的是训练集指标**：`preference.py` 的 `_eval_margin()` 直接在训练用的 459 对偏好上评估；MODEL_CARD 的 `-1.024→+5.374 / 100% win rate` 是训练拟合。作者审计 exp4 的 held-out（n=8）显示各 regime 的 test win rate 基本停在 **0.75**（与 base 相同），只有 margin 上升；样本也很小。
5. **训练不可从 GitHub 独立复现**：仓库只有种子数据/偏好对/探针/评测题（`config/`，约 1.5k 行），不含 3.11B token 训练语料、训练日志、0.3B 权重；`scripts/build_corpus.py` 需要从 ModelScope 下载多个外部数据集，且 `synthesize_corpus.py` 支持调用外部 OpenAI 兼容 API 合成语料（若使用会削弱“零教师/纯自产”叙事）。val_loss、参数量、NPU 训练时长等只能采信作者元数据。
6. **安全/多租户是“本地单进程研究原型”级别**：写入端点无鉴权，`user_id` 由客户端自报；`WriteAdmissionGate` 是 regex 规则而非语义级防护；`EvidenceLedger` 仅进程内锁，多写进程需外部串行（文档已注明）；`reset_user` 不能撤回已进共享慢权重的信息；`_embed_cache`/`_turn_records` 为进程级共享（逻辑按 user 隔离，但文本/嵌入在内存中）。官方 README 也明确警告不要裸露写入接口。
7. **1M/2M 上下文是容量设计而非质量验证**：`config.kv_cache_bytes_for_context` 只是 KV 算术；模型训练长度 4096，`extend_context` 只改 `max_seq_len`/`rope_theta`；没有任何 128K/1M 长上下文质量评测。不能把“1M/2M ready”理解为已验证长上下文能力。
8. **AI 自主性有限**：“自主思考”是单模型在 `<MEM>` vs `<AI>` 两个 token 上的 logits 二选一 + 一段思考 token 生成，不是多轮递归/潜状态反思；`learning_lab` 只是 `switch`/`pattern` 两个玩具沙箱；默认 `auto_learn_every=0`；没有空闲调度/反事实复盘/元策略/候选审批的完整自我审视闭环（详见第 7 节）。

**总体评价**：这是一个**雄心很大、完成度很高、工程与安全不变量做得非常认真的研究平台/技术展示**；但就“从零自生长活体大脑”的核心承诺而言，**纯神经记忆/自进化的实证仍处于早期**，当前可验证的收益更多来自历史上下文、JSON 证据账本、结构生长不变量与睡眠回滚保护，而不是“权重自己记住并持续变强”。适合作为持续学习/活体记忆/受保护自修改的研究基座，不适合当作生产/前沿能力模型。

**参考评分（主观）**

| 维度 | 分数 | 理由 |
|---|---:|---|
| 工程完整度/可运行性 | 8.5/10 | 代码、测试、服务、UI、部署齐全；128 tests 30s 通过；依赖极简 |
| 架构雄心/原创性 | 9/10 | 从 tokenizer 到快权重、生长、睡眠、账本、多租户全栈自研 |
| 安全/回滚/不变量 | 8.5/10 | 快照回滚、双路径探针、出生等价、BOS 隔离、预算先扣费；但安全门禁 regex/无鉴权 |
| 实证强度（记忆/自进化） | 4/10 | memory_only 50%；睡眠/SimPO held-out 收益弱；语义改写 0/15；样本小/部分不可复现 |
| 文档与实际一致性 | 6/10 | 文档很详细，但存在 Top-K、版本/测试数、产物位置、宣传口径等偏差 |
| 生产就绪度 | 3/10 | 0.3B 研究预览；无鉴权；单写进程；无标准能力评测；训练成本高 |
| 综合 | **7.2/10** | 作为研究原型非常值得读/跑/借鉴；作为“活体大脑”证据仍不充分 |

---

## 1. 仓库事实与实测

### 1.1 基本事实

| 项 | 值 |
|---|---|
| GitHub | `umr-xiaomai/Adhara2`，Apache-2.0 |
| Commit | `800b7ee`（2026-12-16，`fix(routing): v1.0.1 strict causal prefix routing and non-competing micro-expert/bank gates`） |
| Tags | `v1.0.1`、`v2`（同 commit）；文档仍写 `v1.0.0` |
| 体积 | 克隆约 2.6 MB（不含 HF 权重/产物）；80 个文件；Python 约 **19,521 行** |
| 主要模块 | `neural/`（13,248 行，25 个模块）、`tests/`（4,079 行）、`config/`（种子/偏好/探针 1,575 行）、`scripts/`、`deploy/hf_space/`、`spec/` |
| 依赖 | `torch>=2.4`（CPU 可跑）、`numpy`、`fastapi`、`uvicorn`、`pydantic`、`websockets`；dev 加 `httpx`/`pytest` |
| 权重 | HF `hoilai-ltd/Adhara2-0.3B`：`soul.pt` 768,851,795 bytes（约 733 MiB），BF16，363.37M 活体参数；**不在 GitHub** |
| 评测产物 | HF 包含 `eval_recall.json`、`eval_lifetime.json`、`eval_results/v101_continual_growth_audit.json`、SHA256SUMS；**GitHub 没有** |

### 1.2 我实际运行了什么

```text
1) git clone --depth 1 https://github.com/umr-xiaomai/Adhara2.git  -> 成功
2) python -B -m pytest -q -p no:cacheprovider tests
   => 128 passed in 30.55s（Python 3.12.10 / torch 2.15.0+cpu / CPU）
3) tiny 模型 CPU 冒烟：
   - slow params 1,510,640；live fast weights 65,536；total live 1,576,176
   - 32-token prefill 4.08 ms ≈ 7.8k tok/s；autonomous generation ≈ 264 tok/s（随机 tiny）
   - 挂载微专家出生前后 logits 最大差 = 0.0（与测试一致）
4) 参数/KV 实算核对：
   - mid 实际 slow 342,402,160 + live fast 20,971,520 = 363,373,680
     （与 HF meta.json / MODEL_CARD 完全一致）
   - 128K KV ≈ 0.684 GiB / 1M ≈ 5.06 GiB / 2M ≈ 10.06 GiB（README 数值为 GiB，标 GB）
5) HF 产物下载：
   - eval_recall.json、eval_lifetime.json、SHA256SUMS、meta.json、config.json、tokenizer.json 成功；
   - eval_recall/eval_lifetime 的 SHA256 与 SHA256SUMS 完全匹配；
6) 0.3B 权重下载（代理 + 32 路 Range 并行）：
   - soul.pt 768,851,795 bytes 成功下载；SHA256 = c70a557... 与 SHA256SUMS 完全匹配；
   - 独立复跑（CPU，训练好的 tokenizer）：eval_recall 4 pairs、eval_lifetime 2 pairs；结果见 §3.4。
```

### 1.3 测试覆盖（128 项，30.55s）

- 核心不变量：AST 防火墙（`neural/` 禁止 transformers/huggingface_hub/openai/ollama/vllm/tiktoken/sentencepiece/jieba/sqlite3 等，禁止硬编码中文回复）；ByteBPE 中英/emoji/代码零 `<UNK>` 往返；文档/注意力/Titans BOS 隔离；微专家/记忆脑区出生等价、前向因果性、KV-cache 等价；Titans 分块与在线写等价；梯度覆盖；16D/4D 兼容；128K 短时流/三时间窗淘汰；跨硬件/NPU/DDP 分支（monkeypatch）。
- 持续学习与治理：证据账本精确/语义/冲突/as_of/并发/损坏恢复；学习实验台预算持久化/中断扣费/独立复验/取消隔离；保护性睡眠（新回放准入、探针回退、无新收益回退、非有限值回退、异常回滚、剪枝回退、跳过）；隐式不满/偏好对/SimPO margin/专家-only 睡眠。
- 服务与多租户：scratch trainer + live server 端到端；每用户快权重隔离/LRU/磁盘恢复；写入准入门禁与隔离；记忆转译器注入；流式/OpenAI 兼容；demo/tiny 全流程。
- **覆盖局限**：测试几乎全部使用 `tiny`（1.5M）随机/小训练模型；**没有**对已发布 0.3B 权重的回归、标准能力、长上下文、held-out 偏好、真实语义改写、真实 GPU/昇腾性能测试；没有大规模训练/吞吐测试。测试强在“机制不变量”，不强在“模型效果”。

---

## 2. 架构拆解（源码级）

### 2.1 分叉定位：不只是“又一个 LLM”

Adhara2 属于“**从零训练 + 快权重 + 持续学习 + 自生长**”路线，和常规“预训练大模型 + RAG/Agent”不同：

- **慢权重**：标准 decoder-only Transformer（GQA、RoPE/YaRN、SwiGLU）作为长期 consolidated backbone。
- **快权重**：每层旁挂 `NeuralLongTermMemory`，在线把对话流写入显存 `W1/W2`，不依赖 KV 扩展；会遗忘/动量/锚定约束。
- **生长**：可加层、加宽 FFN、生长记忆 bank、挂接低秩路由微专家。
- **睡眠**：把快记忆/偏好对在保护下回放到慢权重。
- **外部账本/实验台**：对需要可靠来源的事实与待求证问题用 JSON 账本；带独立验证的限预算探索。
- **服务化**：一人一脑隔离、Web UI、OpenAI 兼容、写入门禁、遥测。

### 2.2 分词与词表（`neural/tokenizer.py`）

- 从零训练 UTF-8 字节级 ByteBPE，主力词表 32,768；8 个结构 token（PAD/BOS/EOS/USER/AI/SYS/MEM/SEP），字节 0..255 映射到 [8,263]，**无 `<UNK>`**。
- 优点：任意文本/emoji/错别字可逆；BOS/SEP 支持文档边界与文档内上下文；`encode_conversation_prompt` 支持多轮、锚点、时间间隔、自主思考标签。
- 注意：BPE 训练数据来自语料，非预训练 tokenizer；对低资源/新语言仍依赖字节回退；32K 词表主要用于中文效率。

### 2.3 注意力与潜状态（`neural/config.py`, `neural/model.py`）

- `AdharaBlock = GQA 因果注意力 + Titans 记忆层 + SwiGLU FFN`，由 16D 连续潜态经 `AffectEncoder` 做 AdaLN 调制（兼容 4D 旧版）。
- `mid/pro/1b/xl`：`local_window_size=4096`，`global_attn_every=4` 的 3:1 局部滑窗/全局 YaRN；`rope_theta=500000`；GQA 4:1（mid/pro/xl）或 7:1（1b）。
- 局部层在自回归 decode 时只保留最近 4K KV；多 token prefill 用 exact sliding-window mask；全局层保留全长 KV。KV 计算与 README 的 GiB 数值一致。
- `forward` 支持 `doc_ids=(input_ids==BOS).cumsum` 的块对角文档隔离掩码；`isolate_documents` 在 packed 训练中防跨文档泄漏。
- **自主思考**（`generate_autonomous`）：同一模型在 prompt 末尾比较 `logit[<MEM>]` 与 `logit[<AI>]`，若选 `<MEM>` 则先自回归生成最多 `max_think_tokens`（默认 96）的思考 token，直到 `<AI>`/stop，再生成回复；不是双模型，也不是多轮潜状态递归。
- **评价**：Transformer 实现完整、工程细节（RoPE 缓存、SDPA、NPU mask、KV 等价）认真；但“思考”是 token 级 once-through，不是论文意义上的连续 latent recursion；“1M/2M”只是 KV 容量设计，非质量验证。

### 2.4 Titans 风格快权重（`neural/memory_layer.py`）

实现要点：

- 每层维护慢投影 `q/k/v/o_proj`、可学习先验 `W1_init/W2_init`、在线 `live_W1/live_W2` 与动量 `S1/S2`、可电导门控 `alpha/eta/theta/read_gate`。
- 写入：分块计算 `pred = SiLU(kW1)W2` 与 `v` 的关联误差，解析梯度更新 W1/W2（带梯度范数裁剪、锚定 `W_init` 的弹性衰减、drift cap）；`memorize_online` 使用较小在线门控（alpha≤0.10、eta≤0.15）与 `max_drift_from_init` 信任域。
- 读取：`live` 模式读取核心快权重，再对 `grown_banks` 按前缀均值余弦做独立 sigmoid 门控叠加；`forward(use_live_memory=True)` 只读不写，`memorize_online` 才写。
- 文档隔离：训练分块前向通过 `carry_mask` 只让最后一个文档的写入跨块；注意力用 doc mask。**注意**：`use_live_memory=True` 的 grown bank 路由前缀均值未显式使用 `doc_ids`（`memory_layer.py:407-420`），在 packed 多文档实时模式下可能串味；常规单对话推理不触发，属边缘问题。
- 脑区生长/修剪：`spawn_memory_bank` 新 bank 复制 `W1_init`、`W2_init*1e-4`，近零扰动；`prune_weak_banks` 按年龄/更新数/W2 范数/空闲时间淘汰。*代码称“near-zero”，不是严格零；测试 `test_grown_memory_banks...` 在特定输入上 bit-exact，但一般输入不保证严格等价。*
- **核心问题（由作者审计 exp2 证明）**：训练后模型的 `alpha≈0.017`、`eta≈0.065`、`read_gate≈0.085`、`mem_to_h≈2.7%`、`w1/w2 rel drift≈2.9%/2.7%`；快权重对输出 margin 的贡献只有历史上下文的 **0.5%**。因此“读/写机制存在”不等于“训练后真的在用”。

### 2.5 无原文反事实回忆训练/评测（`neural/recall.py`, `trainer.py`, `eval_recall.py`）

- 训练：每 8 步注入一组成对反事实练习；每对正反事实写入同一问题；写入过程可导；查询不提供原文/历史/KV；损失 = `-answer_lp + softplus(foil_lp - answer_lp)`。
- 评测（`eval_recall`）：4 条件 `baseline/history_only/memory_only/both`；留出 eval 题池；36 对/72 例；`paired_flip_rate` 为核心；支持 greedy generation exact match。
- 结果：`baseline 50%`，`memory_only 50%`，`history_only 79.17%`，`both 79.17%`；exact generation 全 0。**纯快权重无原文回忆没有超过随机**；`both` 并没有比 `history_only` 好。
- 作者多 seed 审计复现同样结果：`memory_only 0.500±0.000`；`history_only 0.796±0.035`；`both 0.796±0.035`；`write_steps=1/3/10` 都不改变 memory_only=0.5。
- 结论：机制/梯度/因果性测试很扎实，但**训练后的 0.3B 没有把“可检索记忆”有效写进快权重**；README 标题“无原文反事实回忆”容易被误解为已实现强回忆，实际最多算“具备训练接口与机制验证”。

### 2.6 终身生长接口（`neural/model.py`）

提供五类扩容：

1. `grow_backbone_layers`：在末尾加 `AdharaBlock`，将新层 `attn.o_proj`、`memory.o_proj`、`ffn.w2` 置零 → 出生瞬间残差输出为 0（测试/审计验证）；新层输入投影非零，可继续训练。
2. `widen_ffn`：Net2WiderNet 式加宽 SwiGLU，旧列复制、新列 `w2` 置零；保函数。
3. `grow_memory_banks` / `prune_memory_banks`：显存神经发生/突触修剪。
4. `extend_context`：调整 `max_seq_len` 与 `rope_theta`（仅配置/RoPE 外推，无继续训练）。
5. `grow_micro_experts`：在指定层（默认上半层）的 SwiGLU 旁挂 `SwiGLUMicroExpert`，`up` 零初始化；
   - 路由：`_causal_prefix_query` 用严格因果前缀均值，与各专家 unit centroid 余弦；`sigmoid(6*(sim-0.25))` 独立门控；**没有 Top-K 选择**，所有门控非零专家都被叠加。
   - `top_k_experts=2` 是死字段；`memory_layer.top_k_banks=2` 同样未使用。文档中“Top-2/Top-K cosine routing”与代码不符；commit v1.0.1 明确是 “non-competing” 设计（为出生零扰动/因果性），但文档没更新。
   - 成本：门控对所有专家计算并逐个叠加；专家数增长时前向开销线性增长（作者 exp5：0→32 专家/层，fwd 39.5→105.5 ms，约 2.7×）。若真按 Top-2 稀疏，本应更平缓；当前是“软门控稀疏”，不是严格 Top-K。

### 2.7 睡眠巩固与回滚（`neural/sleep_replay.py`, `sleep_guard.py`）

**这是全仓库最扎实的部分之一**：

- `SurpriseReplayBuffer`：三层时间窗（72h 内 short_term 全保留；过窗后高 salience/pin/重复/正反馈晋升 long_term_important；否则 long_term_unimportant 最旧先淘汰）；`ReplayEpisode.priority = salience × recency × rehearsal decay`；支持偏好对队列（≤512）、原子落盘、as_of/来源过滤。
- `SleepConsolidator.consolidate`：AdamW 慢回放（lr 5e-5，anchor L2，grad clip），可选 anchor episodes（25%）；`train_experts_only` 冻结主干只训活跃微专家；可选无参考 SimPO 偏好损失（`-logsigmoid(β·(c_lp−r_lp)−γ)`）；`relax_live_memory` 把快权重压力轻微释放回慢先验。
- `guarded_sleep`：
  - 校验探针/来源/新回放；`probe` 与 `live` 双路径评估 64 条中英探针 + 至多 8 条近期巩固样本；
  - 全量 `_SleepSnapshot` 保存参数/buffer/模块结构/grown banks/微专家 frozen 标志；
  - 新回放平均损失必须下降 >1e-6；任一旧题 loss 增加 >0.05 nats、非有限值、偏好 margin 未升 → **整包回滚**（含结构生长、剪枝、replay 计数）；
  - 测试覆盖：无新收益回滚、单探针退化回滚、非有限值/异常/剪枝回滚、跳过逻辑；做得很细。
- **实证局限**：
  - 公开 `eval_lifetime.json` 用的是**raw sleep（8 steps，无 guard）**：retained 33.3→66.7%，但 corrected 58.3→25.0%，unwritten 50→41.7；说明睡眠偏向“保留/旧答案”，会损害“更正后新答案”。
  - 作者多 seed 审计 exp1（3 seeds × 12 pairs）：no_sleep retained .444/corrected .583；raw sleep .611/.444；reconciled unprotected .583/.611；guarded full backbone .500/.556（3/3 接受）；guarded micro-expert .444/.583（3/3 接受）。**没有一种睡眠方案在 retained+corrected 上稳定超过 no-sleep**；样本小、方差大；guarded 只保证探针不退化，不等于任务能力提升。
  - 64 探针 + 8 条近期样本的回归面很窄；对未覆盖能力的退化无法检测；`max_loss_increase=0.05` 是固定阈值；没有统计显著性/多 seed 门槛（审计是用多 seed 另做的）。
- 结论：睡眠的**工程安全机制**（快照/回滚/来源过滤/双路径探针）非常值得借鉴；但“睡眠让模型持续变强”在现有 0.3B 证据中**不成立/很弱**，且存在保留-修正权衡。

### 2.8 SimPO 偏好对齐（`neural/preference.py`）

- 无参考 SimPO/ORPO：`margin=β(c_lp−r_lp)−γ`，`loss=-logsigmoid(margin)`，加 chosen SFT anchor；支持梯度累积、余弦 lr、FP16 scaler/NPU overflow 清理。
- **评测方法缺陷**：`_eval_margin()` 在训练用的同一 459 对 preference 上评估；MODEL_CARD 的 margin −1.024→+5.374、100% win rate 是**训练集拟合**。
- 作者审计 exp4 的 held-out（n=8）：
  - base：train win 0.75 / margin 1.066；test win 0.75 / margin 0.308；
  - ME-Gentle、ME-MultiStep、ME-HighLR、FB-Gentle 的 test win 仍为 0.75–0.775，只有 test margin 上升（0.319/1.072/0.950/0.442）；FB-Aggressive 5/5 被探针拒绝。
  - n=8 很小；但至少说明“偏好 margin 提升”不等于 held-out 偏好胜率提升，更不等于通用质量提升。

### 2.9 证据账本、学习实验台、写入准入门禁（`neural/evidence.py`, `learning*.py`, `tenant_memory.py`）

**证据账本**：
- 每用户独立 JSON（原子临时文件 + fsync + replace；≤512 证据/128 gap/10 MiB）；来源封闭（verified_lab/human_correction/positive_feedback/testimony）；冲突 `conflict`；`human_correction` 覆盖并保留 provenance；`as_of` 时间点快照；`request` 合并知识缺口；损坏检测/恢复；单进程锁。
- `lookup_semantic`：精确优先；否则 canonicalize/标点折叠/字元 n-gram 包含度 + 自身句向量余弦；防歧义 margin；`unknown/ambiguous` 拒答。
- **实测缺陷**：作者 exp6 真实改写 0/15 命中；防误判守卫把高余弦真改写压回词面分。也就是说：**它擅长标点/包装词变体，不擅长真正同义改写**；当前语义召回能力被高估。

**学习实验台（`learning_lab.py`, `_lab_runtime.py`）**：
- 自研 `LabGraph`/`DecisionEngine`/`InquiryEngine` + 两个 bench（`switch` 开关、`pattern` 规律）；预算 1–128；每步先原子扣费后执行（崩溃不退费）；发现后在独立验证场景用未见输入/规划动作复验，通过才以作用域 `[task_id]` 发布 `verified_lab` 证据；支持重启恢复/取消/跨进程文件锁。
- 优点：预算/验证/防作弊/恢复做得很好；是“自主实验”的一个严格小闭环。
- 局限：**只有两个玩具任务**；没有真实文档阅读、假设生成、工具使用、开放式科学发现；默认 `auto_learn_every=0`，不是空闲自主探索。

**写入准入门禁（`WriteAdmissionGate`）**：
- 基于 `config/write_guard_rules.json` 的 regex：prompt injection/unsafe poison/spam/low entropy/output degeneration/extreme surprise；trust 动态加减；<0.25 沙盒；拒绝写但可回复。
- 优点：默认信任、简单快速、可观测；缺点：**纯规则/正则易被改写绕过**；没有语义分类器或来源验证；测试只覆盖常见模式；不能视为强安全边界。

**多租户（`tenant_memory.py`, `serve.py`）**：
- 公共慢权重在线只读；每用户独立 `live_W1/W2/S1/S2`、grown banks、16D latent、128K short-term stream、replay buffer、trust；三级 Active VRAM ↔ RAM LRU ↔ 磁盘。
- `grow_expert` 仅 owner；`auto_sleep` 只对 default owner 更新共享慢权重；guest 记忆留在个人 slot；`_owner_memory` 防挂载冲突；session `_lock` 串行化。
- 隐私/隔离注意：`user_id` 非认证；`_turn_records`/`_embed_cache` 进程级共享（逻辑按用户）；reset 不能撤回已进共享慢权重的信息（spec 注明）；JSON/磁盘无加密；证据账本多进程需外部串行。作为本地单进程 demo 合理，公网需反向代理认证/限流/隔离。

### 2.10 服务、OpenAI 兼容、Web UI、训练/硬件

- `serve.py`（1,668 行）：`/chat`、`/api/chat`、`/api/chat/stream`、`/ws`；`/api/feedback`、`/feed`、`/api/sleep`、`/api/brain/grow|prune|save`、`/api/learning/*`、`/api/evidence`?（ledger via learning）、`/api/security/status`、`/api/users/{id}/memory`、`/api/brain/telemetry`、`/api/overview`；OpenAI `/v1/models`、`/v1/chat/completions`（单一自主模型 `adhara`，按 header/user 隔离，屏蔽后台标题生成）。
- `static/chat.html`、`brain.html`、`monitor.html`；`monitor_app.py` 训练期零显存大屏。
- 训练：`trainer.py` 流式 memmap、多 worker tokenization、DDP/NCCL/HCCL、梯度检查点、`torch.compile`、早停/最优检查点、反事实 recall 辅助损失；`preference.py`；`scripts/train_a800.sh/4090/ascend`；`deploy/hf_space`。
- 训练数据配方：`config/` 只含原创种子（约 500 条）+ 459 偏好对 + 18 场景回忆题 + 64 睡眠探针；完整 `stage1/stage2` 语料由 `build_corpus.py` 从 ModelScope 外部公开数据构建（70% 中/25% 英/5% 其他），可选 `synthesize_corpus.py` 调外部 OpenAI 兼容 API。**完整 3.11B token 语料与训练日志不在仓库**；GitHub 无法一键复现 0.3B。

---

## 3. 已发布 0.3B 的公开评测（HF 产物核验）

### 3.1 `eval_recall.json`（36 对 / 72 例；CUDA；3 write steps）

| 条件 | ranking accuracy | paired flip rate | mean margin | 生成 exact match |
|---|---:|---:|---:|---:|
| baseline（不写不历史） | 0.500 | 0.000 | 0.000 | 0.0% |
| history_only（有历史、不写） | **0.792** | 0.583 | +1.935 | 0.0% |
| memory_only（写快权重、无原文） | **0.500** | 0.000 | −0.0006 | 0.0% |
| both（历史 + 快权重） | **0.792** | 0.583 | +1.934 | 0.0% |

分场景（history_only/both）：direct 0.875，distractor 0.875，correction 0.625。

→ 纯权重回忆 = 随机；历史 + 权重不比仅历史好；生成精确匹配 0%。

### 3.2 `eval_lifetime.json`（12 对 / 36 探针；raw sleep 8 steps；CUDA）

| 阶段 | retained acc / margin | corrected acc / margin | unwritten acc / margin |
|---|---:|---:|---:|
| baseline | 0.333 / −0.938 | 0.417 / −0.099 | 0.500 / −0.671 |
| after_write | 0.333 / −0.899 | 0.417 / −0.067 | 0.500 / −0.639 |
| after_interference | 0.333 / −0.901 | 0.417 / −0.066 | 0.500 / −0.639 |
| after_correction | 0.333 / −0.913 | 0.583 / +0.075 | 0.500 / −0.632 |
| **after_sleep** | **0.667 / +0.054** | **0.250 / −0.316** | 0.417 / −0.394 |
| after_reload | 0.667 / +0.054 | 0.250 / −0.316 | 0.417 / −0.394 |

→ 睡眠提升 retained（33→67%），但 corrected 从 58→25%；unwritten 也降（50→42%）；12 对样本小、raw sleep 无 guard。不能据此说“睡眠普遍增强记忆”。

### 3.3 HF 额外审计 `eval_results/v101_continual_growth_audit.json`

这是作者在 HF 附带的深入自审（RTX 4090，362M/363.37M 参数，`part2_elapsed_s≈2780s`），信息量很大，**GitHub 没有**：

**(a) exp1 生命周期 4-way（3 seeds × 12 pairs）**

| 方案 | retained | corrected | written_total | unwritten | probe drift |
|---|---:|---:|---:|---:|---:|
| no_sleep | .444±.127 | .583±.000 | .514 | .583 | .307 |
| raw_unprotected_sleep | **.611±.048** | .444±.173 | .528 | .556 | .022 |
| reconciled_unprotected_sleep | .583±.144 | **.611±.048** | **.597** | .556 | .058 |
| reconciled_guarded_full_bb | .500±.083 | .556±.048 | .528 | .472 | −.038（3/3 接受） |
| reconciled_guarded_micro_expert | .444±.127 | .583±.000 | .514 | .556 | .039（3/3 接受） |

→ 睡眠在 retained 与 corrected 之间存在明显 tradeoff；guarded 版本并未优于 no-sleep；样本小、方差大；探针 drift 被 guard 控制但任务收益不稳定。

**(b) exp2 快权重机制诊断**

- 多 seed `eval_recall`：memory_only **0.500±0.000**；history_only 0.796±0.035；both 0.796±0.035。
- 机制量：`read_gate≈0.0846`、`mem_to_h_ratio≈2.69%`、`alpha≈0.0173`、`eta≈0.0654`、`theta≈0.743`；`mem_to_hist_margin_ratio≈0.516%`。
- `write_steps` 1/3/10 对 memory_only 无改善（仍 0.5）。
→ 快权重“读出门”和“写入强度”训练后都很小，几乎不参与输出；这就是纯权重回忆失败的机制解释，而不是评测 bug。

**(c) exp3 / exp3b v1.0.0 vs v1.0.1 路由修复**

- v1.0.0 legacy（softmax/序列均值）：birth 差异 1.18–2.59，future-token prefix leak 0.138–0.161，full vs KV-cache diff 0.226–0.335；
- v1.0.1 独立因果门控：birth 差异 8e-6–8.6e-3，future leak **0**，KV-cache diff 1.9e-5–9.3e-3。
→ v1.0.1 的修复非常关键，修掉了真实的前向泄漏/出生不等价 bug；GitHub 文档版本号/测试数没同步。

**(d) exp4 多 seed SimPO（5 seeds，held-out n=8）**

- base train win 0.75 / test win 0.75 / test margin 0.308；
- ME-Gentle：test win 0.75 / margin .319；ME-MultiStep：test win 0.75 / margin 1.072；ME-HighLR：test win 0.775 / margin .950；FB-Gentle：test win 0.75 / margin .442；FB-Aggressive：**0/5 接受**（探针回退）。
→ margin 可提升，但 held-out 偏好胜率基本不变（0.75）；“100% win rate”仅是训练集拟合；样本小。

**(e) exp5 长程持续学习（5 领域 × 200 turns = 1000 turns，50 次 sleep，3 seeds）**

- 主动领域测试 win rate：D1 1.0、D2 **.25**、D3 1.0、D4 1.0、D5 .583；seen domains 0.625→0.8125；old-domain forgetting 按该指标为 0；专家/层 2→10；probe drift（both）0.020–0.059。
- 未保护 full-backbone 对照：active domain wr 0.75–1.0，但 probe drift **0.49–1.55**（严重旧能力漂移）。
- 专家扩展性：0→32 experts/layer：fwd(seq64, BF16) **39.5→105.5 ms**（约 2.7×），GPU 显存 4615→4649 MiB。
- 15 次覆盖写：ledger latest/as_of 15/15；replay buffer 剩 1 条、stale 0；**raw fast-weight new-vs-prev 7/14 = 50%**。
→ 微专家能保持旧域、限制探针漂移，但**并不保证主动域都学会（D2 只有 .25）**；建议“自生长=持续变强”需谨慎；expert 数增长带来明显前向成本（与未用 top-k 相符）。

**(f) exp6 真实同义改写（15 对 + 15 干扰）**

- 正例：lex mean 0.021、cos mean 0.825、hybrid mean 0.021；
- 干扰：lex 0.049、cos 0.772；
- 阈值 0.78/0.65/0.55/0.50：**paraphrase 召回全部 0/15**，distractor 误报 0/15。
→ 说明证据账本的“语义召回”只对浅层变体有效；防误报守卫杀死了真改写；`lookup_semantic` 被过度宣传。

### 3.4 本机独立复跑（0.3B 权重，CPU，trained ByteBPE tokenizer）

下载并校验权重后，在 CPU 上独立复跑（小样本，仅用于一致性验证；非完整 36/12-pair 统计）：

**eval_recall（4 pairs / 8 cases，seed42，CPU，no-generation）**

| 条件 | ranking accuracy | paired flip | mean margin |
|---|---:|---:|---:|
| baseline | 0.500 | 0.000 | 0.000 |
| history_only | **0.875** | 0.75 | 1.783 |
| memory_only | **0.500** | 0.000 | −0.001 |
| both | **0.875** | 0.75 | 1.779 |

→ 与作者 36-pair 结果方向完全一致：纯权重 = 随机；历史+权重不优于仅历史。

**eval_lifetime（2 pairs，seed42，CPU，no-generation）**

| 阶段 | retained acc / margin | corrected acc / margin | unwritten acc / margin |
|---|---:|---:|---:|
| baseline | 0.00 / −2.377 | 0.00 / −0.935 | 0.50 / +0.12 |
| after_correction | 0.00 / −2.257 | **1.00 / +0.899** | 0.50 / +0.178 |
| after_sleep（raw 8 steps） | **1.00 / +2.159** | **0.00 / −2.487** | 0.50 / +0.071 |
| after_reload | 1.00 / +2.159 | 0.00 / −2.487 | 0.50 / +0.071 |

→ 与作者 12-pair 结果一致：睡眠显著提升 retained，但把 corrected 打回 0；unwritten 不变。小样本 2 pairs 波动大，但**保留-修正 tradeoff 真实存在**。

*说明：首次运行时若目录缺 `tokenizer.json`，`load_soul` 会回退到空 ByteBPE（仅字节级），结果不可靠；补上 `tokenizer.json` 后才是上述正式复跑结果。*

---

## 4. 文档/声明 vs 代码/产物：不一致清单

| # | 文档/宣传 | 实际 | 影响 |
|---|---|---|---|
| 1 | “Top-2 / Top-K 稀疏路由”（README.md:53、ARCHITECTURE.md:99） | `top_k_experts=2`、`top_k_banks=2` 从未使用；独立 sigmoid 门控叠加所有激活专家/bank（model.py:306/398-433；memory_layer.py:66-69/407-435） | 高：读开销随专家数线性增长；doc 误导架构理解；exp5 32 experts/layer 2.7× 前向 |
| 2 | “eval_recall.json / eval_lifetime.json 已包含在仓库”（MODEL_CARD.md:103） | GitHub 克隆无；仅在 HF 权重包；`sleep_anchors.jsonl`/`tokenizer.json`/`soul.pt` 亦只在 HF | 中：GitHub 不可复现核心 eval；需去 HF |
| 3 | 版本 v1.0.0 / 125 tests（README 多处） | commit/tag v1.0.1、v2；实际 **128 tests** 30.55s 通过 | 低：文档滞后；也说明 v1.0.1 重要修复未写入文档 |
| 4 | 参数量表：base 慢 138.47M、1b 慢 1033.69M | 实算/模型：base 慢 138.86M；1b 慢 1035.72M（mid 精确 342.402M） | 低：0.2–0.4% 误差；mid 正确 |
| 5 | “1M/2M KV 就绪”（README/ARCHITECTURE） | 仅 KV-cache 公式与 `extend_context` 配置/RoPE；无 128K/1M/2M 质量评测；训练长度 4K | 高：容量 ≠ 能力 |
| 6 | “无原文反事实回忆 / 直接写权重回忆”（README 标题/卖点） | `memory_only=50%`，`both=history_only`；作者审计显示 read_gate/mem 贡献极小 | 高：核心卖点未被 0.3B 实证支持；应表述为“机制/训练接口” |
| 7 | “100% 从零 / 零教师蒸馏” | `neural/` 确实无外部 LLM 库；但训练语料由 ModelScope 外部公开数据构建，`synthesize_corpus.py` 可选外部 LLM API 合成；完整语料/日志不在仓库 | 中：架构从零可信；数据来源与是否用合成教师不可独立验证 |
| 8 | “语义化证据账本”（v4.5） | 真改写 0/15（作者 exp6）；仅标点/包装变体有效 | 中高：功能被高估；需要真正语义模型/阈值重设计 |
| 9 | “SimPO 对齐 100% win rate” | 训练集 459 对自评；held-out n=8 仍 0.75 | 中：指标口径需注明训练集；无 held-out 大评测 |
| 10 | 一键复现 0.3B（README 训练命令） | 需要上传/构建完整语料；脚本硬编码 `/workspace/adhara2`；依赖 ModelScope 下载；无训练日志/权重校验在 GitHub | 中高：仅脚本可复现，端到端训练不可从 GitHub 独立复现 |
| 11 | “保护性睡眠防止遗忘/持续增强” | 探针/回滚机制扎实；但 exp1 多 seed 无稳定任务收益；raw sleep 伤 correction；64 探针面窄 | 高：安全机制 ≠ 能力提升；需更大评测 |
| 12 | “安全/防投毒/多租户隔离” | 写入端无鉴权、user_id 自报、regex 准入、单进程锁、reset 不撤回共享慢权重；README 有警告 | 中高：本地 demo 可，公网必须外置鉴权/隔离 |

---

## 5. 与你的架构构想（`MY_ARCHITECTURE_VISION.md`）的对照

Adhara2 和你的构想**相关但不同层**：你侧重「**多能力专家池 + P/A 路由 + 路径 + HCE + 版本/新能力/审计/校准**」的**系统层/路由层**；Adhara2 侧重「**单个模型的权重级活体记忆 + 结构生长 + 睡眠巩固 + 多租户服务**」的**基座层/权重层**。二者可以互补。

| 你的构想 | Adhara2 对应 | 评价 |
|---|---|---|
| MoE × MoA 深度交织、独立单能力专家 | `SwiGLUMicroExpert` + 记忆 bank + 主模型；微专家是**低秩 persona/domain 适配器**，按 centroid 软门控叠加，不是独立单能力专家池；没有 MoA 多专家竞争/聚合/辩论（`<MEM>` 只是单模型 thinking token） | **弱/不同**：它是“模型内生长适配器”，不是“多专家 MoA 路由系统”；可借用其零遗忘生长机制 |
| 熟练度 P / 适用性 A 正交 | 无显式 P/A；有 trust_score（用户信任）、micro-expert centroid gate、memory gate；没有“专家长期可靠度 vs 当前输入适用性”分离 | **缺**：你的 P/A/HCE 路由层可叠在 Adhara2 专家/微专家之上 |
| 输入条件化局部适用性惩罚 | 无局部 A 惩罚；写入准入门禁是输入级规则；sleep 是全局回滚；微专家门控是 centroid 相似度 | **缺**：可把 R3 的连续门控/局部负原型引入其微专家/记忆选择 |
| 高置信失败 HCE | 无 HCE 概念；sleep 探针用 loss drift；无“高置信错误”检测、局部惩罚/路径竞争 | **缺**：你的 HCE 机制是明显增量 |
| 自适应稀疏 | 无 top-k；门控阈值软稀疏；读所有激活专家/bank；sleep 可剪枝 | **弱**：需要实现真正的 Top-K/自适应 k，可借鉴你的稀疏路由 |
| 路径固化/压缩/价值/版本 | 无路径概念；天然生成轨迹只有 thinking token；睡眠回放可看作“经验固化”，不是路径 | **缺**：你的路径库/压缩/版本可补 |
| 连续潜状态递归/自触发停止 | `<MEM>` thinking tokens 是单轮；16D latent 是 AdaLN 调制，不是递归潜状态；无 value-of-computation | **部分/弱**：可把你的连续状态/停止策略接在其 `<MEM>` 上 |
| 冷启动/探索/恢复 | 有 replay、睡眠回放、trust、lab 预算探索；无 UCB/局部恢复；微专家出生零遗忘但不会自动发现新能力 | **部分**：其预算/回滚纪律值得学；探索/恢复可用你的机制 |
| 自进化：版本/晋升/回滚 | 有 sleep 快照回滚、budget/guard、结构生长；**无专家版本化、验证门控晋升、损坏版本回滚**；生长只增不版本化 | **部分**：你的版本/rollout/rollback 是增量 |
| 新能力发现/注册 | `grow_expert`（owner 手动，基于 seed_text）与 `LearningLab`（switch/pattern）；无未知聚类/新技能发现/门控扩展 | **弱**：你的 R8–R11 发现/注册可补 |
| 置信度校准/拒答/防博弈 | 无校准层；evidence `ambiguous` 拒答；lab `unknown`；没有 HCE/置信度校准/防压低置信度 | **部分/缺**：你的校准/博弈/拒答可补 |
| 空闲自我审视/巩固（§2.14） | `guarded_sleep` = 回放+SimPO+剪枝+探针+回滚；`auto_sleep_every` 每 64 owner 轮；`auto_learn_every`（默认 0）跑 lab；**无空闲调度、错误归因、反事实/影子重放、候选 staging/审批/灰度、元策略复盘、人工审批流** | **部分**：它是最好的“睡眠巩固 + 安全回滚”工程参考；但离完整 §2.14 还远 |
| 可审计/治理 | 审计 JSON/遥测/日志/证据 provenance/as_of/guard 报告/rollback；无完整审批/权限/合规模块 | **中**：可借鉴其快照/回滚/证据账本/预算扣费审计 |
| 性能/工程 | 极简依赖、完整服务、批处理/GPU/昇腾脚本、turbotiny CPU 可跑；无 top-k 稀疏、无 batch 路由 benchmark、long-context 未验 | **中**：工程完整度高；稀疏/路由性能可借你的引擎 |

**最有价值的互补点**：
- **Adhara2 → 你的架构**：真实训练/推理/部署全栈；Titans -style 可导快权重、结构零遗忘生长、guarded sleep 快照/回滚、证据账本/实验台、多租户/写入闸门、严格不变量测试——可直接作为你 §2.14 空闲自审/巩固、§2.5 HCE 回滚、§2.12 审计、§2.13 工程的参考实现。
- **你的架构 → Adhara2**：把其 `SwiGLUMicroExpert`/memory bank 纳入独立能力卡与版本化；加 P/A + 连续门控 + 局部 A 惩罚 + HCE；加路径库/压缩；把 `<MEM>` thinking 升级为连续潜状态/自触发停止；把 sleep 升级为 §2.14 完整 idle self-review 闭环（反向/反事实/候选审批/灰度）；把 evidence semantic 换成更强语义/改写增强（R14 经验）；加 top-k/自适应稀疏降低 32 experts/layer 的 2.7× 开销。

---

## 6. 关键风险与攻击面（安全视角）

1. **无认证的写入端点**：`/api/learning/*`、`/api/sleep`、`/api/brain/*`、`/api/feedback`、`/api/users/{id}/memory` 等；`user_id` 客户端自由指定；公网暴露可被任意写/删/触发睡眠；README 明确警告，但代码没有默认鉴权。
2. **写入准入门禁是 regex 启发式**：`write_guard_rules.json` 规则；语义改写/多语言/编码绕过可能通过；trust/quarantine 可被长期污染策略绕过；无速率限制、无来源认证。
3. **在线快权重可被用户数据直接写入**；`live_chat` 虽不进入共享慢权重（`_TRUSTED_SOURCES` 排除），但会写用户快权重；恶意/错误信息可污染个人记忆；`reset` 可清用户槽但不能撤回已进入共享慢权重的所有权重（spec 注明）。
4. **多进程一致性**：证据账本单进程锁 + 原子写；多写进程需外部串行（docstring 注明）；`LearningLab` 有跨进程文件锁；`serve` 单进程 `threading.Lock`；若多 worker 运行同一 `soul-dir`，可能状态竞争；README 警告每 soul 只允许一个写进程。
5. **隐私**：`_embed_cache`、`_turn_records` 进程级保存用户文本/嵌入；`short_term_stream`/replay 以明文 JSON/磁盘 `.pt` 存储（未见加密）；`reset_user` 不清共享 slow weights；审计/备份文件可能含敏感对话；生产需加密/租户隔离/保留策略。
6. **自修改安全**：睡眠/可生长结构都有回滚快照；但在线快权重写入、micro-expert 生长（owner）没有 64 探针式的即时 guard；`grow_expert` 先过 admission gate + owner only，但之后直接影响共享模型；需审计/灰度。
7. **提示注入/越狱**：正则防注入只是基础；模型可能被诱导输出/写入不安全内容；admission gate 会拦截部分；无独立安全模型/内容审核。
8. **供应链/依赖**：`neural/` 纯 torch/numpy/fastapi 等；`scripts/build_corpus.py` 依赖 ModelScope；`synthesize_corpus.py` 可用外部 API；需校验外部数据/模型/依赖哈希（HF 有 SHA256SUMS，GitHub 无 lockfile）。

---

## 7. 独立验证建议（如何把 Adhara2 用于你的项目）

1. **先跑小模型/测试**：`pip install -r requirements-dev.txt`；`pytest`（本机 128 pass/30s）；`neural.serve --preset tiny` 体验 UI/证据账本/睡眠 API。
2. **下载 HF 完整包**（含 `soul.pt`/`tokenizer.json`/`eval_*.json`/`sleep_anchors.jsonl`）到独立目录，校验 `SHA256SUMS.txt`；本机因网络未跑 0.3B，建议在带宽/GPU 可用环境复跑 `eval_recall`、`eval_lifetime`（至少 3 seeds × 36 pairs）。
3. **补做作者审计缺失的评测**：
   - held-out 偏好集（非训练 459 对）与成对比较；SimPO/SFT 消融；
   - 真实同义改写/改写增强语义账本（参考你 R13/R14 的改写模板/融合门控）；
   - 多 seed、更多 pairs 的 lifetime/guarded sleep 统计功效；保留-修正联合指标；
   - 长上下文（8K/32K/128K）实际质量；1B/更大的训练消融；
   - top-k 路由 vs 全叠加的稀疏性/延迟/精度对比；32 experts/layer 的 2.7× 前向是否可接受；
   - 纯权重记忆为何 read_gate 学小：loss/梯度消融（放大 recall loss、改 read_gate 初始化/架构、独立 memory decoder 等）。
4. **借用 vs 重写**：
   - 值得直接借：`sleep_guard` 快照/回滚/探针框架、`SleepConsolidator` 回放/SimPO、证据账本 schema/原子写/歧义拒答、`LearningLab` 预算/复验/恢复、BOS/doc 隔离、零遗忘生长（微专家/加宽/加层）及其测试模式。
   - 需重写/加强：Top-K 稀疏路由、P/A/HCE/路径/版本/新能力发现、语义召回、置信度校准、认证/安全、长上下文验证、可复现训练/数据/日志。

---

## 8. 结论

Adhara2 是一个**非常认真、完成度罕见地高的从零持续学习研究工程**：它不是把外部 LLM 包一层，而是真的把 ByteBPE、混合注意力、快权重、反事实回忆训练、零遗忘生长、睡眠回滚、证据账本、自主实验台、多租户、Web 服务与 128 项不变量测试都写了出来。睡眠/回滚/结构生长/测试纪律尤其值得学习。

但就**“活体大脑/纯权重记忆/自生长持续变强”**这一核心叙事，公开 0.3B 证据仍明显不足：纯权重回忆 = 50%（随机），睡眠只在 retained 上有波动收益且伤 correction，SimPO held-out 胜率未变，真同义改写语义召回 0/15，长程中主动域也并非都能学会，且若干文档口径（Top-K、100% 对齐、仓库含评测、1M/2M 质量、从零可复现）与代码/产物不一致。**我下载 0.3B 权重后在本机 CPU 独立复跑小样本（recall 4 pairs、lifetime 2 pairs），方向与作者一致：memory_only=50%、history/both=87.5%；睡眠后 retained 0→100% 而 corrected 100→0%，再次印证“保留-修正”tradeoff 而非全面变强。** 它更像一个很有潜力的研究平台和工程参考实现，而不是已经兑现“自进化活体大脑”承诺的成品。

对我的架构构想而言，Adhara2 的最大价值不是“它已经做到了你的 MoE×MoA 自进化”，而是：
- 提供了**权重级连续学习/快权重/睡眠巩固/回滚/证据账本/预算实验台**的扎实工程底座；
- 用它的**自我审计**暴露了纯权重记忆与睡眠的真实难点，避免我们重犯“机制存在≠效果成立”的错误；
- 它的 `guarded_sleep` 与不变量测试，是把我们 §2.14「空闲自我审视/巩固」做成可执行系统的很好起点——但完整的 idle 自审闭环（错误归因、反事实/影子评估、候选 staging/审批/灰度、元策略复盘）仍需我们自己补。

---

## 附录 A：本次分析实际执行的命令/产物

```bash
# 克隆与测试
git clone --depth 1 https://github.com/umr-xiaomai/Adhara2.git external/Adhara2
cd external/Adhara2
python -B -m pytest -q -p no:cacheprovider tests      # 128 passed in 30.55s

# 参数 / KV / tiny 冒烟（见正文）
python - <<'PY' ... NeuralBrainConfig.from_preset(...).estimate_params() ... PY

# HF 产物（SHA256 已匹配）
python - <<'PY' ... urllib download eval_recall.json/eval_lifetime.json/... PY
sha256sum eval_recall.json eval_lifetime.json
```

- 源码克隆：`external/Adhara2/`
- HF 评测产物：`external/adhara2_hf_artifacts/`（`eval_recall.json`、`eval_lifetime.json`、`eval_results__v101_continual_growth_audit.json`、`SHA256SUMS.txt`、`meta.json`、`config.json`、`tokenizer.json`）
- 0.3B 权重与运行产物：`external/adhara2_hf_artifacts/hf_soul_full/`（`soul.pt` 768,851,795 bytes，SHA256 已校验；`eval_recall_4pairs_btok.log`、`eval_lifetime_2pairs_btok.log` 为本机 CPU 独立复跑结果）。下载使用 32 路 Range 并行（经 `127.0.0.1:7890` 代理）；原 `hf_soul/eval_recall_2pairs.log`/`eval_lifetime_2pairs.log` 未带 trained tokenizer，仅作流程日志，不用于结论。

## 附录 B：关键源码位置索引

| 主题 | 位置 |
|---|---|
| 预设/参数/KV 估算 | `neural/config.py:48-291` |
| ByteBPE | `neural/tokenizer.py:53-488` |
| 微专家/零遗忘生长 | `neural/model.py:231-433`, `1561-1746` |
| 自主 `<MEM>/<AI>` 思考 | `neural/model.py:1354-1503` |
| Titans 快权重/在线写/脑区 | `neural/memory_layer.py:30-799` |
| 反事实回忆训练/评测 | `neural/recall.py`, `neural/trainer.py:297-330, 632-714`, `neural/eval_recall.py` |
| 睡眠回放/SimPO | `neural/sleep_replay.py:129-761` |
| 保护性睡眠/回滚 | `neural/sleep_guard.py:37-385` |
| 偏好对齐 | `neural/preference.py:150-310`（`_eval_margin` at 208） |
| 证据账本/语义召回 | `neural/evidence.py:237-482`（`lookup_semantic` at 302） |
| 学习循环/微专家注册 | `neural/learning.py:103-453` |
| 预算实验台 | `neural/learning_lab.py`, `neural/_lab_runtime.py` |
| 多租户/写入闸门 | `neural/tenant_memory.py:117-654` |
| 服务/路由/UI | `neural/serve.py`, `neural/static/` |
| 训练/评测/部署脚本 | `neural/trainer.py`, `scripts/train_*.sh`, `deploy/hf_space/` |
| 作者自审 JSON | `external/adhara2_hf_artifacts/eval_results__v101_continual_growth_audit.json` |
