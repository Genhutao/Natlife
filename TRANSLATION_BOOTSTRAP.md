# 本地翻译课程引导集

2026-12-29。N1 当前仍不能稳定完成日语翻译，这是基座语言能力缺口。仓库外本机已有 Qwen3.5-4B-Q4_K_M GGUF 与 llama.cpp，可用作离线合成教师，不消耗外部教师额度，也不写入 `broad110` 账本。

`natlife/translation_distill.py` 以 32 个日常中文种子生成日语和英语译文，执行目标语言文字检查、去引号／前言清洗、回译以及主语保持检查。首轮 64 个请求中接受 55 条，拒绝 9 条回译不一致样本。检查曾发现“你还记得我说过的话吗”被译成“あなたが言ったことを覚えていますか”的主谓互换错误，增加“我说／你说”和第一、第二人称交换门控后该样本被拒绝。

合格材料写入本机被忽略的 `natlife/adapters/studio/translation_bootstrap.jsonl`，格式与 `distill.train_lora` 兼容。公开仓库只提交统计与哈希报告 [translation_bootstrap.json](natlife/results/translation_bootstrap.json)，不提交原始教师输出。当前数据集为日语 25 条、英语 30 条，训练／开发按稳定哈希划分，标签仍是本地合成引导材料，不代表模型翻译通过率。后续需要把这份数据与更大多语言课程合并，训练 Adhara 候选并做独立测试。
