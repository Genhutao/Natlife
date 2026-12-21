# Galaxy N1 训练与实测记录

## 聊天界面

使用 `natlife.dialogue_web` 的成长、思考摘要和活动通道。摘要默认展开，提供该条回答的判断、复查和实际耗时。依据来自本轮模型选择、记忆路径和只读反事实复查，中文说明由这些字段生成。它不代表模型生成过一段逐字独白，也不能证明模型有主观体验。复制、导出和纠正仅处理正文。

```powershell
python -B -m natlife.dialogue_web --port 18150 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles
python -B -m natlife.activity_browser --port 18150
python -B -m natlife.open_dialogue_audit --port 18150 --tag local_trial
```

这些命令需要本地模型和对应适配器。仓库不发布本机权重、聊天档案、API 凭据和私有合成语料。网页的纠正和撤销会同步更新摘要。页面活动显示并行预判、取消、继续考虑、主动补发或等待。跨日会清理短期发言计划。

在三种屏幕尺寸下验证了 15 条真实回复。另用 8 组自由对话检查了 38 轮。见 [独立实测记录](natlife/results/open_dialogue_public_depth.json)。下列判断来自逐轮阅读，报告中的人工签核仍待用户自己复核。

- 在场景中能从容器找到铜哨并跟随容器移位，随后也能查回另一件物品。追问依据时，正文仍给出空泛解释。
- 骑士能接收扮演和退出指令，但没有按具体动机说服守门人。多人转述会把委托关系错当成姓名。
- 能听取情绪修订，但“紧张”被泛化成“担心”。口语追问里出现一次应当作答却保持沉默。换话题后没算出棋子数量，也没找回浇花所受的限制。
- 概念、经验和依据用不同指标检查。首次听说、线索传播、跨日同类累积和权重消融的含义见 [模型成长说明](N1_GROWTH.md)。短句微调的口语忠实率从 191/198 退到 168/198，当前网页保留前一版。

## 蒸馏与独立阅读试验

使用教师生成原创场景，另做逐轮质检。相同开头的对话归入同一分区。冲突的前缀和依赖该前缀的训练样本一起排除。长文的人工构造世界有已知答案和必要段落。开放材料走另一条流程，第二次答题只看材料与问题，必须精确同意答案和来源才可进入共同集合。

```powershell
python -B -m natlife.studio_collect --credentials $TeacherFile --batch demo --limit 50000 --count 10
python -B -m natlife.studio_collect --credentials $TeacherFile --batch grade --limit 50000 --count 10 --judge
python -B -m natlife.studio_train --help
python -B -m natlife.paragraph_audit --model n1_range
python -B -m natlife.reader_transfer --model n1_range
```

`$TeacherFile` 为用户自己设置的本地变量。前两项会向用户自行指定的教师服务发送合成任务并可能计费。账本按请求先预留，失败且缺少有效用量时保留预留额。上限包含重试。各批次上限和全局上限同时生效。不要提交凭据、请求数据库或原始训练数据。

- 342M Adhara2 原生聊天编码，64 秩 LoRA，220 个模块。38,118,400 个参数可训练，实际记录到梯度的有 34,186,240 个。第一批 1,351 个样本，1,024 个有历史对话。相同的 120 个留出答案，平均负对数似然从 5.679 降到 3.189。自由生成却仍会颠倒教与学、捏造生日和重复句子。这个学生模型单独评测，暂未用于替换网页。
- 句段记忆模型首版只用九段训练。225 道已见结构的新题有 121 道答对。第二版加入不同长度的干扰材料，对必要证据缺失采用等长替换。225 道均通过答案、支持段、删证据、改名和无关段删除测试，其中最长 16,811 个字符。两版都在同一套独立撰写的新材料中答对 0/57 道可答题，12 道缺信息题选择弃答。见[独立报告](natlife/results/reader_transfer_n1_range.json)。该结果只能说明对训练句式的适应，不能证明自然语言迁移。
- 构造程序的单次答卷先封存，使用隔离的 Pyodide 检查。48 个留出组合从 26 题增至 41 题。20 道独立难题两版均 0 题全过，单个测试点的进步不等价于整题达标。见[来源和判题审计](natlife/results/construct_audit.json)。技术目标仍为独立高难组 90%。
