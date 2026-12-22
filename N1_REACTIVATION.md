# 持续回忆与自主补答

本地 [N1 试聊](http://127.0.0.1:18165/) 中的持续思考和主动发言可独立开关。顶部固定区域显示已完成的观察、来源和耗时。新问题可以同步完成一次快速核验。后台读与对话输出分别调度。一个问题可能经历多次核验，也可能直接回答或暂时保持安静。没有线索时允许休息。该实验描述可测量的行为，不能据此推断主观意识。

## 数据通路

1. [索引](natlife/cue_index.py)属于当前观察版本。归档、近期事件和固化权重都有单独的入口。同一条线索能唤起多个相邻对象和并列来源。更新后重建索引，查询之间复用。容量和路径长度仍有上限。
2. [回忆网络](natlife/reactivation.py)在已有相邻事件之间双向传递激活。训练使用随机图上的阶段性激活目标，未使用私人对话。它只改变本次读取的显著程度。原始先后次序、来源和习惯权重保持不变。训练目标是对一种假设的模拟，无法从中推断人的遗忘周期。
3. [持续注意](natlife/attention_stream.py)把没有答全的概念问题和其他关注点一起评分。后台选中后按 1 至 4 轮逐步增加计算量。只有来源充分且路径稳定时才传递短时凭据。凭据含概念地址、查询类型、轮次、日期、计算强度和来源编号。最终答案要在使用时从图上重新读取。新输入打断旧任务，日期、记忆版本、会话和操作代次都要匹配。
4. [发言决策](natlife/growth_session.py)使用已训练的 `n1_focus_dialogue` 发言层。允许主动发言时，模型可再检查、发言或放弃。关闭发言仍可准备下一次相关回答。关闭持续思考则清除临时准备。该机制没有权限把模型自己的回忆当作新的外部观察。
5. [逐次权重](N1_INCREMENTAL.md)仍只接收来自用户的独立观察。实验中同一天重复 7 次、回看 32 次都没有晋升。第 1、3、6 天的三次独立确认才形成 512 参数的概念行。去掉事件和趋势后仍能解码，停用该行便不能恢复。新更正会撤掉旧结论，重新积累。

## 可复现的检验

以下命令依赖本地检查点。仓库不包含私人对话、访问密钥或权重。

```powershell
python -B -m natlife.reactivation_train
python -B -m natlife.reactivation_audit
python -B -m natlife.reactivation_audit --seed 403136 --n 208 --noise 1000
python -B -m pytest -q tests/test_reactivation.py tests/test_attention_stream.py
python -B -u -m natlife.dialogue_web --port 18165 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_v3 --resumption n1_resumption --quantities n1_quantity_rehearse --motives n1_role_goal_general --motive-policy n1_role_goal_policy --reinstatement n1_reinstate
```

服务启动后，另开终端运行。

```powershell
python -B -m natlife.reactivation_browser --port 18165
python -B -m natlife.attention_browser --port 18165
python -B -m natlife.binding_browser --port 18165
python -B -m natlife.activity_browser --port 18165
python -B -m natlife.open_dialogue_audit --port 18165 --seed 769442 --tag revival
```

[第一组](natlife/results/reactivation_n1_reinstate_762831.json)共有 2,067 条记录，1,664 条额外干扰。第 7 天要求结果和有序主路径来源都正确。140 道有答案的问题中，普通读取正确 52 道，单轮激活 99 道，低强度最多四轮 108 道，高强度最多四轮 131 道，切断跨对象连接后 60 道。20 道缺少关键边的题均未给出确定答案。第 24 天这批低显著事件都未能恢复。[第二组](natlife/results/reactivation_n1_reinstate_403136.json)共 1,520 条记录，第 7 天由 62/182 提升到 175/182。两组都只给类型和符号地址，测的是检索能力。每个目标至多连接三个被选事件，大量互相连通的稠密图还需另测。

浏览器验证覆盖主动补答、关闭主动发言再追问、暂停检索、途中更正及 24 天后无法确认。后台检索可以在保留输入框草稿的情况下补发，并正确复述来源。开放式 [38 轮对话](natlife/results/open_dialogue_revival.json) 仍有明显失败。例如能在换房间后找到车票，却未能理解带长引文的依据追问。角色扮演能在被拒绝后尝试另一条路。假设生日、传话人视角和话题恢复需要继续训练。另一个 Galaxy API 上的 `dialogue_chain` 固定 57 轮检查通过，两个服务分开评价。

[DirectML 结果](natlife/results/gpu_reactivation3.json) 使用 Radeon RX 5500 XT 和项目的 Torch 2.4.1 环境。设置 `$env:PYTHONPATH=(Resolve-Path .tools/torch241).Path` 后运行 `python -B -m natlife.reactivation_gpu --tag reactivation3`。检查六个模块前向计算、决策和权重前后散列，遇到 CPU 回退警告即报错。显式把参与乘法的掩码转为浮点，并把 DirectML 缺少的 GLU 展开为两半的逐元素计算。测试通过仅表明这些模块在给定输入上数值一致。网页仍使用 CPU 推理，尚未验证整机 GPU 训练或整段对话吞吐。
