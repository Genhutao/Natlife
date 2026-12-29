# 本地翻译课程引导集

2026-12-29。N1 当前仍不能稳定完成日语翻译，这是基座语言能力缺口。仓库外本机已有 Qwen3.5-4B-Q4_K_M GGUF 与 llama.cpp，可用作离线合成教师，不消耗外部教师额度，也不写入 `broad110` 账本。

`natlife/translation_distill.py` 以 32 个日常中文种子生成日语和英语译文，执行目标语言文字检查、去引号／前言清洗、回译以及主语保持检查。首轮 64 个请求中接受 55 条，拒绝 9 条回译不一致样本。检查曾发现“你还记得我说过的话吗”被译成“あなたが言ったことを覚えていますか”的主谓互换错误，增加“我说／你说”和第一、第二人称交换门控后该样本被拒绝。

合格材料写入本机被忽略的 `natlife/adapters/studio/translation_bootstrap.jsonl`，格式与 `distill.train_lora` 兼容。公开仓库只提交统计与哈希报告 [translation_bootstrap.json](natlife/results/translation_bootstrap.json)，不提交原始教师输出。当前数据集为日语 25 条、英语 30 条，训练／开发按稳定哈希划分，标签仍是本地合成引导材料，不代表模型翻译通过率。后续需要把这份数据与更大多语言课程合并，训练 Adhara 候选并做独立测试。


## 扩展与双教师精选

v1 保留为 55/64 条的可复现引导集。v2 在 32 个种子基础上增加 62 条，覆盖日常、情绪、会议、报告、出行、澄清和角色语域，共 94 个中文种子、188 个请求；目标脚本、回译与主语保持门控接受 152 条、拒绝 36 条。

随后对 152 条候选使用本机 Gemma3-4B 独立重译并回译。仅当 Gemma 的目标语言脚本正确、回译保义且主语没有交换时才采用；否则保留已验证 Qwen 候选。共选出 Gemma 116 条、Qwen 回退 36 条，报告见 [translation_bootstrap_v3.json](natlife/results/translation_bootstrap_v3.json)。

抽检发现 Gemma 也会把“请扮演一位耐心的老师”当作指令直接执行，Qwen 会把“热水”译成“热咖啡”，Gemma 还出现过以「まだ」结尾的不完整句。最终过滤器丢弃全部 Qwen 回退行，并检查常用实体词保义与日文句尾完整性，保留 **112 条**（英语 66、日语 46），拒绝 36 条回退、3 条实体不一致与 1 条不完整句。最终公开报告见 [translation_bootstrap_v4.json](natlife/results/translation_bootstrap_v4.json)。私有材料仍只在本机忽略目录，仍未训练进 Adhara。


## 小规模 LoRA 候选结果

新增 `translation_fit.py` 与 `translation_eval.py`，只用 v4 的 101 条训练分片训练 Adhara LoRA，11 条开发分片完全不进入训练。先是秩 8、1 epoch、2 线程，训练损失从 1.9082 降到 1.1598，开发集精确 0/11、近似 0/11，平均字符相似度从基座 0.2095 提到 0.2886。再做秩 16、3 epoch、lr 5e-4 的受控迭代，可训练参数 9,529,600，训练 76 步、损失最低 0.114，开发相似度提高到 0.3897，但仍为精确 0/11、近似 0/11。检查输出发现模型会把训练集中的其他日文句子套到新输入，例如把“今天路上有点堵”生成为与阻塞无关的“今日はとても面白い”。这证明仅 112 条引导样本不足以建立可靠多语言条件生成，候选未晋升、未替换任何聊天权重。训练与评测汇总见 `train_translation_v4.json`、`train_translation_v4_e3_r16.json`、`translation_eval_base_translation_v4.json`、`translation_eval_translation_v4.json`、`translation_eval_translation_v4_e3_r16.json`。


## v5 自动扩展与 v6 合并候选

为扩大语言蒸馏规模，`translation_expand.py` 用本地 Qwen3.5-4B 按 10 类主题各生成 8 个中文口语句子，共 80 个种子（80 行全部通过格式检查）。对这些种子请求日语和英语译文并回译，160 个请求接受 124 条，拒绝 34 条回译不一致与 2 条目标脚本非法。Gemma3-4B 独立重译后选出 80 条，44 条回退 Qwen；保守过滤器丢弃全部回退，再以实体保义检查拒绝 3 条，最终 v5 保留 77 条（英语 44、日语 33）。v4 与 v5 去重合并为 v6，共 **189 条**，其中训练 169、开发 20（英语 110、日语 79）。

用 v6 训练秩 16、2 epoch、lr 5e-4 的小 LoRA候选，训练 85 步、损失最低 0.6304，第二 epoch 抖动最高 4.2925，耗时 345 秒。开发集无适配器基座精确 0/20、近似 0/20、平均相似度 0.2546；候选精确 0/20、近似 0/20、平均相似度 0.3226。候选仍未通过门控，未晋升。公开报告见 `translation_bootstrap_v5_qwen.json`、`translation_bootstrap_v5_review.json`、`translation_bootstrap_v5_filtered.json`、`translation_bootstrap_v6_merged.json`、`train_translation_v6.json`、`translation_eval_base_translation_v6.json` 与 `translation_eval_translation_v6.json`。

另测试了两种提示格式：系统角色提示使基座平均相似度从原格式 0.2095 降到 0.1135，简单“中文：/日语：”模板降到 0.0614。因此没有采用这两种训练格式。两次负结果报告为 `translation_eval_base_translation_v4_sys_base.json` 与 `translation_eval_base_translation_v4_simple_base.json`。


## lr 1e-4 对照

v6 同一 169/20 划分再做低学习率对照：秩 16、2 epoch、lr 1e-4、2 线程，训练 85 步耗时 331.5 秒，瞬时损失最低 0.6304、最高 5.3652。开发集精确 0/20、近似 0/20，平均字符相似度 0.3105，低于 lr 5e-4 的 0.3226，也不足以保留。报告见 `train_translation_v6_lr1e4.json` 与 `translation_eval_translation_v6_lr1e4.json`。
