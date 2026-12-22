# N1 从反复体验中学会选办法

本机[体验页](http://127.0.0.1:18179/)提供一个可以反复干预的实验。假如去同一地点，骑车比较快但累，坐公交慢但不耗体力，能否记住两者的区别？当人说「我今天很累」时，这段历史能不能改变实际建议？停止给它聊天记录，光保留个人参数，还能不能起作用？

## 读一条经历

[语言模型](natlife/outcome_language.py)读当前一句话，预测是否属于本人尝试、比较、开放建议、对刚才建议的实际反馈、询问依据或其他话题。它还预测要比较的方面、主观结果正负及三个可变长的文字区间。使用 N1 原有的字符向量。训练的任务名和做法词表只用于构造语料。推断用模型选出的区间，没有按任务名查建议。当前只区分效果、用时、体力消耗、心情四方面。

[体验模型](natlife/outcome_memory.py)按活动、办法、评价方面区分个人权重。活动和办法的地址是规范化文字的短摘要，存在同义改写无法命中的问题。每个地址有两组可变参数。第一组学习做法名称的概念方向，第二组在同一方向上编码带正负的效果估计。再次询问时由两组投影读出结果，并使用共享 N1 向量还原选中的办法。去掉向量时，地址和来源编号不能给出建议。档案里的矩阵可恢复做法名称，应当作个人数据保护。

[更新器](natlife/outcome_update.py)用上次权重、反馈可靠程度、这次反馈与过去结果的分歧来学更新速度。时间与中间的其他轮次降低旧判断的影响。同一天重复讲同一件事只计一次。当天反馈相反时保留矛盾来源，暂停沿用原建议。至少三天的独立记录才有资格参与个人推荐。这是试验选定的下限，不能解释成人类记忆的期限。每个地址最多列出最近 12 个独立日期，档案最多 80 个地址。长时间中断后再次写入会重新积累。

[发言和反馈](natlife/outcome_runtime.py)只在有效的对话轮次提交。建议之后两轮以内可以用「照你的建议试了」反馈。追问和后台核验不增加体验次数。网页重新连接会载入矩阵、日期和来源编号，不会恢复待接话的指代。对话页的跨日按钮用于模拟时间。点击删除档案与删除日志的效果不同。

[持续回顾](natlife/attention_stream.py)可挑选刚读到的选择做只读核验。在相同条件下临时将效果方向置零，重新运行排序，显示两次结果是否不同。原档案不受影响。页面显示的是可验证的观察摘要。[表达头](natlife/outcome_voice.py)只能在 54 种受监督表达中实现槽位组合。界面没有把这个能力算成开放语言推理或主观体验的证据。

## 哪部分确实学到了

[模拟预测](natlife/results/train_n1_outcome_update_trace.json)用 819.2 万次状态转移训练更新器。另用 8,192 段序列做 131,072 次未来反馈预测。预测时没有读入下一条反馈。二元 Brier 分数越低越好。

|漂移环境|保留历史权重|仅上一次|不衰减|累积平均|恒定中性|
|---|---:|---:|---:|---:|---:|
|留出随机种子|0.2213|0.2288|0.2437|0.2443|0.2500|
|换漂移函数与间隔范围|0.2292|0.2330|0.2579|0.2521|0.2500|

[新任务与不同表达](natlife/outcome_audit.py)包含 16 项活动，每项四个考虑方面，分别交换两个做法的正负反馈。在同一批配对里每次重新建立历史，在数值序列化后查询。比较问题给出两个选项，开放问题不给任何选项。严格命中要求答对且找全六个来源。这个试验跳过网页发言竞争。

|读取模型|普通表达读对反馈 / 768|比较严格 / 128|开放严格 / 128|开放两边都对 / 64|改用间接表达后读对 / 768|
|---|---:|---:|---:|---:|---:|
|[第一版](natlife/results/outcome_history_n1_outcome.json)|490|18|22|10|15|
|[扩大短语](natlife/results/outcome_history_n1_outcome_scope.json)|292|3|5|1|70|
|[替换任务与做法](natlife/results/outcome_history_n1_outcome_spans.json)|696|53|54|24|180|

第三版在普通表达下，开放回答给了 65 次建议，方向全部正确，但只有 54 次来源齐全。间接表达下三版都没有给出有效建议，结合反馈读取率可见错误在多轮中累积。不能把答得少当成正确率高。这批问题后续只用于回归。

直接给出正确字段，比较和开放分别为 128/128。只交换矩阵、不交换地址与日期，两种提问的 64 对答案都随之翻转。置零、将反馈集中在一天、相隔 200 天、隔开 12,000 轮等条件下均没有推荐。后两项改变模拟时钟与轮数，没有实际跑过 12,000 轮自由交谈。

[最初](natlife/results/outcome_dev_n1_outcome.json)、[短语](natlife/results/outcome_dev_n1_outcome_scope.json)、[边界](natlife/results/outcome_dev_n1_outcome_spans.json)的同一批 1,000 句开发检查分别严格正确 519、648、851 句。第三版的 400 条本人反馈里仍有 7 条被接收却解析错误。网页写入门槛更高，也可能漏记。误写和漏记需要一起跟踪。

## 实际界面

[全浏览器试验](natlife/outcome_browser.py)使用新建的临时浏览器，禁用对话日志，结束时删除刚创建的档案。前三个模拟日中，12 次反馈产生 1,280 个选择参数。刷新后第 16 轮问赶时间，按第 1、2、7、8、12、13 轮选骑车。第 18 轮问已经很累，按第 3、4、9、10、14、15 轮选公交。收到不合预期的新反馈，刷新后仍能列出矛盾来源并暂停推荐。

[独立的 38 轮自由问答](natlife/results/open_dialogue_weight79.json)能沿着布包的位置更新找到圆规，区分自己与别人先后表达的情绪，也能保留假设的性质。反派遇到拒绝时跑题，把转述人的口吻请求理解成安慰，听到演出前找不到乐谱误以为已好转，还会在问租房墙面方案时做自我介绍。因此此版本只供实验。它支持在有限主题下从反馈改变选择，没有证明全面语义理解。

[DirectML 实测](natlife/results/gpu_outcome.json)在 Radeon RX 5500 XT 对照 20 个模块的前向计算。离散结果与 CPU 一致，最大绝对误差约 0.0000763。输入准备、个人权重存取和文字解码在主机，未测整段 GPU 生成速度。

## 复查

需要原有 N1 权重和词表。下列训练命令供干净的实验输出目录使用。已有本机权重时可以从评估开始。第一版训练脚本的原始指纹见提交 `f03223a`，后续复用同一训练循环，从不同父权重与语料继续。仓库不分发模型、本机档案和原始对话日志。

```powershell
python -B -m natlife.outcome_train
python -B -m natlife.outcome_refine
python -B -m natlife.outcome_spans
python -B -m natlife.outcome_sim
python -B -m natlife.outcome_voice
python -B -m natlife.outcome_dev --name n1_outcome_spans
python -B -m natlife.outcome_audit n1_outcome n1_outcome_scope n1_outcome_spans
python -B -m pytest -q tests/test_outcome.py tests/test_profile_store.py tests/test_attention_stream.py
```

在有本地模型的环境启动网页。另开一个终端执行浏览器检查。不同组件组合有不同的档案签名。

```powershell
python -B -u -m natlife.dialogue_web --port 18179 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_v3 --resumption n1_resumption --quantities n1_quantity_context --motives n1_role_goal_general --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --outcomes n1_outcome_spans
```

```powershell
python -B -m natlife.outcome_browser --port 18179
python -B -m natlife.open_dialogue_audit --port 18179 --tag independent --seed 634810
python -B -m natlife.reactivation_gpu --quantity n1_quantity_context --tempo n1_tempo --reverie n1_reverie_trace --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation n1_citation_quoted --outcomes n1_outcome_spans --tag outcome_review
```
