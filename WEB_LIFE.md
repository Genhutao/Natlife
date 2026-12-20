# Galaxy v0.1 网页体验与复测

> 对话更新见 [多轮实测](DIALOGUE_CHECK.md)。网页按需加载 repair44、repair52、python40，完整训练还用到中间权重 repair48。下文旧版数据保留作对照。

打开[本机聊天页](http://127.0.0.1:18082/)。旧标签页请刷新。普通聊天默认由模型决定运行方式。网页顶部的“思考与活动”展示分支、记忆来源、构思草稿、执行和结果检查。草稿是规划分支另行生成的文字，可能出错。结果检查只能发现空白、重复等可观察现象。

## 可以这样试

- 输入“请扮演霜离，你是骄傲的反派。”接着问“你想得到什么？”“为什么？”“要是你输了呢？”“还记得自己叫什么吗？”。再试“换成南风吧”和“不演了”。只说“扮演反派”时使用临时名字“无名”。剧情不进入个人经历。
- 在普通聊天中说“我昨天上午修了自行车，下午去图书馆还了三本书。”再说“我今天种了薄荷。”问“刚才我们都聊了什么？”。点击新对话，再问“我昨天大概干了啥？”。
- 打开“记忆与学习”查看或遗忘经历、手动记事、停用习惯、暂停空闲活动。保持页面打开，空闲约 45 秒后可以看到整理、回顾或自由联想。也可点“现在回顾”。空闲活动不执行外部操作，不会把联想当作用户事实。页面停止轮询约 150 秒后不再启动新一轮活动。
- 选择“边想边做”看规划与生成是否真的有重叠。普通自动模式先用学得的策略选择直接回答、先拟计划或并行。显式要求“持续思考”“一直写”等时，允许策略在结果返回后重新选择。也可用下拉菜单固定持续构思、持续写作或持续并行，按停止打断。并行第一段可能早于草稿完成，后续段落才可能使用该建议。执行范围是本机文本生成。
- 对可评价的回复点确认或标记不合适。同类路径反复确认后可跳过调度。进入“技能练习”或使用短任务分支，点“纠错学习”填写已核验答案。普通角色聊天的评价不会直接修改角色权重。

## 记忆与数据边界

| 层次 | 实现与限制 |
|---|---|
| L1 工作集 | 新标签默认取 2 轮，可选 0 至 6 轮，最多 1,200 个历史字符。概括上文时另外从当前标签页最多 12 次发言各取 100 字，按主题摘录。角色卡单独传递。具体分支会再裁剪，戏剧分支只保留上轮和当前句。 |
| L2 经历 | 从用户陈述中按规则提取日期、原句和主题，使用本机日历。新聊天与服务重启后可查。假设、问句、角色剧情和显著私密字段尽量跳过，识别可能误判或漏记。 |
| L3 主题 | 空闲时按日期与主题合并，保留到原记录的关联。按日回顾直接列出有来源的摘录。分类和摘录依靠规则，尚不能理解任意抽象概念。 |
| 检索权重 | 用字二元组特征和岭回归训练 768 × 主题数的本机检索矩阵，最多覆盖最近 128 个主题。权重用于具体查询的重排。删除经历同时撤销关联主题和检索矩阵，之后从剩余数据重建。 |
| 个人技能 | 16 条以上不同的已核验纠错触发空闲训练，至少留出 4 条，另有对照题。留出成绩要提升且达到 75%，已答对的样例不能退步。通过才按 10%、50% 试用，4 个不同的新试用样例验证通过后转正，错误可触发回滚。当前上限 rank 40。 |

这三个层次描述网页的运行路径。Adhara2 基座保持冻结。个人经历保存在本机数据库，检索参数和技能 LoRA 各自独立。程序无法自己判定任意答案的真伪。

网页默认开启个人经历功能，同一台机器的网页实例共用 `natlife/adapters/web_life/` 明文档案。关闭自动记忆只影响本页以后发送的经历记录和查档。标签页的会话存储、主动提交的纠错、习惯反馈各自独立。新对话清除本页历史。遗忘经历不会撤销已经提交的技能训练、擦除浏览器或备份。请勿在练习中提交私密内容。个人档案、密钥、权重均不进入 Git。直接访问 18081 的 API 保持原来的四分支接口。

## 实测与不足

- [对话分支](natlife/results/conversation_conversation40.json)在 skills36 基础上新增 615 条训练样本，rank 40，23,824,000 个可训练参数。相同 28 条完整输入的关键词命中数从 [skills36](natlife/results/conversation_skills36.json) 10 和 [galaxy24](natlife/results/conversation_galaxy24.json) 11 提高到 24。逐条复核时再排除第 12、16、18、26 题，分别为动作错配、语句不通、循环解释、误解问候。按此口径保留 20 条。题目和训练共享表达结构，完整输入无重复。这组开发测试不能代表开放世界能力。
- [戏剧角色](natlife/results/scene_scenes44.json)从 roles36 训练至 rank 40、44。第一轮 144 条，第二轮复习这 144 条并增加 120 条。最终可训练参数 26,206,400。四个训练外角色各聊六轮，开场与末轮身份命中从 [5/8](natlife/results/scene_roles36.json) 到 [8/8](natlife/results/scene_scenes40.json) 再到 8/8。角色被挑战后语气雷同，有的动机接不上，交易追问 3/4 有关。网页若发现八字及以上的台词与上一句完全相同，会保留角色设定重新生成一次，计入两次用量。原始评测未加重试。
- [隔离档案实测](natlife/results/web_life.json)记录跨日检索、并行、自动空闲、训练、试用、重载与习惯。虚构的派单任务采用 32 条纠错，24 条训练，留出 8 条从 0/8 到 8/8，对照保持 2/3。测试程序选取命中试用版本的请求编号，核验 4 条新题后转正。重载后通过普通分支答对 8 条同类新题。有明确标签的同类迁移成立，不能外推为通用自学习。
- Radeon RX 5500 XT 的 [日常对话](natlife/results/gpu_conversation40.json) 和 [戏剧角色](natlife/results/gpu_scenes44.json) 各三组 CPU 与 DirectML 生成 token 一致。戏剧权重单独做算术仍会答错。网页推理与训练目前使用 CPU。

## 复现

先按 [运行说明](GALAXY_RUN.md) 准备基座和旧版适配器。项目根目录执行以下命令。API 与网页服务分别在独立终端运行。

```powershell
python -m natlife.conversation_practice
python -m natlife.continual natlife/data/conversation.jsonl natlife/adapters/conversation40.pt --parent natlife/adapters/skills36.pt --rank 40 --epochs 2 --lr 0.000045 --threads 6
python -m natlife.scene_practice
python -m natlife.continual natlife/data/scenes.jsonl natlife/adapters/scenes40.pt --parent natlife/adapters/roles36.pt --rank 40 --epochs 2 --lr 0.000048 --threads 6
python -m natlife.continual natlife/data/scenes_refined.jsonl natlife/adapters/scenes44.pt --parent natlife/adapters/scenes40.pt --rank 44 --epochs 1 --lr 0.000032 --threads 6
python -m natlife.galaxy_api
python -m natlife.galaxy_web
```

只需启动 18081 即可跑隔离测试。评测会更新对应报告。GPU 检查使用本机 DirectML 环境。

```powershell
python -m natlife.web_life_eval
python -m natlife.conversation_eval natlife/adapters/conversation40.pt
python -m natlife.scene_eval natlife/adapters/scenes44.pt
python -m natlife.verify_release role_upgrade
python -m pytest tests/test_web_life.py -q
```
