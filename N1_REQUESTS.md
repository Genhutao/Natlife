# N1 从理解题意到选择回应

[本机试聊](http://127.0.0.1:18216/) · [持续关注](N1_IMPULSE.md) · [跨日经历](N1_OCCASIONS.md) · [交接计划](HANDOVER_PLAN.md)

## 行为边界

在相同角色中问同一题，近期互动能改变执行选择。网页实测中，普通小猫直接给出 62，刚被邀请俏皮一些的小猫先指出 43+19 是加法并选择不算。追问原因仍没有运算。随后要求结果才得到 62，再说“乘以四”得到 248。两个分支提取的算式一致。测试还会把执行器替换成一调用就报错的对象，验证拒绝、解释、询问意愿和静默时没有偷算。

1. [语言读取](natlife/expression.py)与[语气识别](natlife/response_attitude.py)分别学习数字边界、运算、复述或转述、续算及当前要求。[程序表示](natlife/request_program.py)只收有类型的操作和数字，校验完整性与优先级。
2. [意愿网络](natlife/willingness.py)读取角色、前一选择、情感、任务状态和近期倾向。[会话层](natlife/request_session.py)检查有效性、绑定原问题来源并决定是否调用算术模块。结果必须经运算和校验才能作为后继操作数。角色或日期变更会失效，短时记录还受六轮和十分钟上限约束。当前实现不把这道题固化成长期偏好。
3. [动作记忆](natlife/action_follow.py)区分复述、已经执行的运算、记下经历和主动发言。指针保留完成动作的轮次，能够区分“你为什么做”和“我为什么让你做”。猜测、用户说明和撤回有不同状态。现阶段还容易混淆假设与真实原因，未执行的任务也需要更完整的动机跟踪。
4. [社交状态](natlife/invite_session.py)把情绪、关系和亲历事件用于接过话题及后续的主动表达。当前输入和既有联系共同改变信号。关闭主动发言时仍有后台观察。顶部和活动记录提供可核对的事件、引用和是否执行的摘要。没有从模型读取隐藏推理文本。
5. [经历读取](natlife/occasion_link.py)让姓名、地点、天气等线索各自有边界。题目涉及食物或活动类别时再启用问法解析。额外的[类别索引](natlife/occasion_hint_index.py)指向原观察，继承相同见证、纠正和过期条件。某次吃了香菇面可以支持“跟谁吃的面”，却不能证明吃过牛肉面。候选冲突时保留未知。读档时重建类别地址，持久化格式沿用旧版。

本轮用本机合成材料训练 N1 专项网络，没有把聊天日志交给教师或塞进提示词。有限的意图集合、证据槽位、运算校验和发言约束仍在运行时。该实验证明了部分可控行为和近期状态的作用。不能据此推断主观意识、自主欲望或任意语言任务的理解。高难独立编程仍需单独验证。

## 实测及反例

| 检查 | 观察 |
| --- | --- |
| [同题、不同倾向和后续追问](natlife/results/requests_browser_linked15.json) | 6 段共 29 轮，题意、动作、来源、执行与页面均符合检查。一次“回应”与“反应”的字面差异在报告保留，同时要求当前语义与后续回忆一致 |
| [邀请接话](natlife/results/invitation_live_linked15.json)与[经历回忆](natlife/results/occasion_browser_linked15.json) | 隔离 Chromium 中 11/11 和 9/9 组。未写入用户档案 |
| [静置](natlife/results/impulse_browser_linked15.json) | 10 个独立会话，8 项约束通过。31 次关联回看、8 次自由联想。陪伴场景第二次主动说话约在第 124 秒，静音仍连续更新。时间为当次观测 |
| [动作语义](natlife/results/audit_n1_action_direction.json) | 公开诊断 59/85 到 77/85。重合的简短拟声已列出。只考查理解头 |
| [记忆对照](natlife/results/occasion_link_linked14.json) | 公开题关闭类别路径为 7/16，打开为 16/16。48 组人名和天气对照同时满足写入、提问和取回从 21 到 36。更宽的 71 题单独考查字面解析和查找，严格通过仍为 48，误答从 3 降至 2，答对数从 22 降至 21 |
| [GPU 前向](natlife/results/gpu_contact.json) | RX 5500 XT 上 14 组已训练模块与 CPU 一致性通过。参数数目相加为 8,454,040，含已有模块。分词、检索和最终选择在主机进行 |
| [开放问法](natlife/results/open_dialogue_linked15.json)、[参与者](natlife/results/participant_conversation_linked15.json)、[情绪次序](natlife/results/temporal_chat_linked15.json) | 93 轮与上一个候选的文字及来源一致，属于回归对照。逐项计数不等同于语义全部正确 |

独立旧 API 的 15 段 57 轮通过并已逐段检查。它与 N1 网页使用不同模型路径。自由追问仍暴露问题，例如换用“喝汤”询问同伴会丢失事件，核对天气会误读成惊讶，否认测试动机时偶尔转入感情回答。下一步应保留没有执行的动作提议，按立场和来源区分否认、假设、观察与猜测，验证新组合上的迁移。

## 复现

沿用 [N1 运行环境](N1_EXPERIENCE_SPEAKERS.md#复现网页) 和 [持续关注的权重](N1_IMPULSE.md#复现)。依赖本地词表和此前各阶段的本机权重，仓库不分发私人权重和日志。训练器以新文件写入，已有对应权重时跳过该步。

```powershell
$stages = @(
  'invitation_fit', 'invitation_roles', 'invitation_turn_fit',
  'contact_fit', 'contact_short_fit', 'contact_transfer_fit', 'concern_fit', 'invite_voice_fit',
  'action_cue_fit', 'action_perspective_fit', 'action_direction_fit', 'action_voice_fit',
  'occasion_hint_fit', 'occasion_hint_scope', 'occasion_hint_precision',
  'occasion_binding_fit', 'occasion_clause_fit', 'occasion_hint_clauses', 'occasion_subject_fit',
  'expression_fit', 'response_attitude_fit', 'response_scope_fit', 'expression_frame_fit',
  'expression_scope_fit', 'expression_ellipsis_fit', 'response_ellipsis_fit', 'response_tone_fit',
  'willingness_fit', 'willingness_carry_fit', 'request_voice_fit'
)
foreach ($stage in $stages) {
  python -B -m "natlife.$stage"
  if ($LASTEXITCODE) { throw $stage }
}
```

在原网页参数中保留 `--quantities n1_quantity_context --autonomy n1_tempo --practical-v2 --occasions`。测试时省略个人档案及日志并选空闲端口。以下命令假定本次隔离端口为 18215，报告标签须更换为未使用的名称。完整静置测试独占该隔离服务，需等待十个会话自然推进。

```powershell
python -B -m pytest tests/test_invite_contact.py tests/test_request_decisions.py tests/test_occasion_hint.py tests/test_impulse.py
python -B -m natlife.occasion_link_audit --tag repeat02
python -B -m natlife.request_browser --port 18215 --tag repeat02
python -B -m natlife.invitation_browser --port 18215 --tag repeat02
python -B -m natlife.occasion_browser --port 18215 --tag repeat02 --seed 2593801
python -B -m natlife.impulse_browser --port 18215 --tag repeat02
```

已安装匹配的 torch 和 torch-directml 时再运行 `python -B -m natlife.contact_gpu`。该命令更新本机一致性报告。
