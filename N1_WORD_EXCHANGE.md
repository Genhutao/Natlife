# 从复述转到模仿，以及对互动反馈的短期适应

[本机试聊](http://127.0.0.1:18260/) · [网页记录](natlife/results/word_exchange_browser_social60c.json) · [上轮追问](N1_WORD_USE.md)

## 同一个声音可以有两种来源

实测先学一次狗叫，再复述「嘎嘎」。下一句如果要求照着读过的声音模仿，答鸭叫，依据是第二轮。改成照着之前实际学过的叫两声，答两声狗叫，依据是第一轮。只有复述、还没模仿就追问叫过几声，会说明缺少对应的动作记录。后续再模仿时，记录新动作的轮号，并保留它引用的示例。

模型读入当前短句和五个条件，区分角色、引语、已做过的动作以及哪种线索更新。负责听懂问题的网络和管理动作证据的程序分开。[短期状态](natlife/word_exchange_session.py)只记录模仿类别、动作和来源编号。引语须先由实际发出的逐字复述提供，并且识别为单纯的拟声内容。改名、话题切换、主动插话和到期都会中断承接。提到「我叫汪汪」不构成声音示例。收件人和日期隔离沿用原有会话状态。

## 同一句「喵！」在不同处境下的回应

[动作策略](natlife/word_acting.py)从当前互动和最近几次动作读出三个连续状态，分别模拟亲近、活跃和对纠正的反应。近期用过的动作也影响选择。这些信号按时间和轮次衰减。策略头选择十二种动作中的一种，再以有限的角色语句表现。「不要一直重复」本身有专门的反馈类别，回复由表达模型生成。训练监督来自模拟偏好，状态没有写入长期个人权重。不能由这项实验推出主观情感或自我意识。

实际连续八次发送同样的招呼，前六次依次回应、碰手、邀玩、探看、前扑、追逐。第七和第八次又用到了开头的表达。另一组先顺毛再打招呼，会出现呼噜、靠近或蹭手等动作。动作变化有上限。「你摸摸我」还会误答成等对方摸自己，「来玩逗猫棒」有时只应一句话。单独的「上一次是几次」仍有被识别成题目版本的情况。

## 测量

| 证据 | 结果 |
| --- | --- |
| [语义读出](natlife/results/train_n1_word_exchange.json) | 390,424 行含上下文复用。152 句各自组合 20 种前情，2,925/3,040 |
| [词元识别](natlife/results/train_n1_word_sound_units.json) | 同一批开发组合 2,991/3,040。只看拟声类别 152/152。短语与复杂请求仍有误判 |
| [动作训练](natlife/results/train_n1_word_acting.json) | 6,000 个模拟状态中 5,875 次选择与教学目标一致。表达部分有 42 条教学语句 |
| [DirectML](natlife/results/gpu_word_exchange_cat58.json) | Radeon RX 5500 XT 上，语言四个输出、拟声、动作与表达均与 CPU 对齐。连续状态最大绝对误差低于 0.000001 |
| 浏览器 | [角色和引语 41/41](natlife/results/word_exchange_browser_social60c.json)、[短期焦点 57/57](natlife/results/word_use_browser_exchange60.json)、[时序及感受 79/79](natlife/results/moment_browser_exchange60.json) |
| 其他 | 旧 API 15 组 57 步已复核。433 项自动测试和 297 个子测试通过。开发题用于迭代，不能代表开放对话的成功率 |

## 复现

依赖[上一轮](N1_WORD_USE.md)已有本机模型。依次训练 `word_exchange_fit`、`word_acting_fit`、`word_phonation_fit` 和 `word_sound_units_fit`，用 `python -B -m natlife.<模块>` 运行。拟声第一版只作对照。训练和评测不会覆盖同名报告。

```powershell
python -B -u -m natlife.dialogue_web --port 18260 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --outcomes n1_outcome_observed_edges
```

另开终端，浏览器测试采用临时档案。DirectML 需要匹配的 PyTorch，本机用独立环境目录。

```powershell
python -B -m natlife.word_exchange_browser --port 18260 --tag isolated1
python -B -m natlife.word_use_browser --port 18260 --tag isolated1
python -B -m natlife.moment_browser --port 18260 --tag isolated1
python -B -m pytest -q tests/test_word_exchange.py tests/test_word_episode.py tests/test_word_use.py
$env:PYTHONPATH=(Resolve-Path .tools/torch241).Path
python -B -m natlife.word_exchange_gpu --tag isolated1
```
