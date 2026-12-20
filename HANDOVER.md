# Galaxy v0.1 交接记录

> 2026-12-21 · [主动对话与模拟设备](N1_INITIATIVE.md) · [本机主动聊天](http://127.0.0.1:18099/)。单次输入可产生多条主动发言，也可静默。原版与主动版分别记录分数。

> 2026-12-21 · [N1 线索串联](N1_CUE_JOIN.md) · [情绪、当事人和角色](N1_AFFECT.md) · [本机试聊](http://127.0.0.1:18093/)。日历按线索关联同日事件，支持补充同伴或地点、情绪与回忆并行写入、来源跳转。固定检查 49/49，独立改写和多轮意图仍有漏判。

> [N1 连续对话、角色、情绪与会话纠错](N1_CONVERSATION.md) · [本机实验页](http://127.0.0.1:18087/) · 除固定反馈链外，记录了改写迁移、来源、消融和真实浏览器复测。软件中的自我状态不能证明主观意识。

> [N1 日期记忆与线索回忆](N1_TIME_MEMORY.md) · [本机 N1 实验页](http://127.0.0.1:18085/) · 含模拟 32 日流、来源核对和 DirectML 复测。实验页与 18082 聊天页分开。

> [N1 基模训练、计划与复现](N1_BASE_TRAINING.md) · [高难代码判题](CODE_JUDGE.md) · N1 实验权重和网页 Galaxy 仍分别验证。

> [认知运行架构评估与实测](COGNITIVE_RUNTIME.md) · 空闲回顾支持记录回查，偏好按对象和时间更新。

> [情感追问与角色连续性实测](RELATION_CHECK.md) · 网页增加 companion52、beat44、reaction48 三个按需加载的适配器。旧版验证数字保留作对照。

> 对话更新见 [多轮实测](DIALOGUE_CHECK.md)。网页按需加载 repair44、repair52、python40，完整训练还用到中间权重 repair48。下文旧版数据保留作对照。

> [新版网页说明与复测](WEB_LIFE.md) · [打开本机聊天](http://127.0.0.1:18082/)。网页已接入分层记忆、空闲整理、个人技能、习惯、并行生成、日常对话和戏剧角色。109 项测试通过，四分支 API 的 24 项发布检查仍通过。下文保留各阶段的对照记录。

本机 18081 运行原 API，18082 运行新网页。首次部署还要准备 conversation40 和 scenes44，训练命令见上方说明。个人数据在被 Git 忽略的 natlife/adapters/web_life 下。不要将隔离验收得到的派单权重复制到个人档案。仍需改善开放问答、长剧情、指代和对人物动机的跟踪。

> 更新后的[自定义角色](PERSONA_ACCEPTANCE.md)使用第四个适配器 roles36。[网页入口](http://127.0.0.1:18082/)支持角色延续、切换及退出。完整回归见 [role_upgrade](natlife/results/release_role_upgrade.json)。100 项测试和 24 项本地检查通过。此前三分支数据保留作对照。

2026-12-20 ｜ 工作区 `I:\AI-new-Fram` · [GitHub main](https://github.com/Genhutao/Natlife) · [训练与复现](GALAXY_RUN.md) · [结果与限制](GALAXY_VALIDATION.md)

## 当前研究目标尚在进行

多轮交付按 [AGENTS.md](AGENTS.md) 逐段实测。当前 9 组 32 轮，116 项测试。先核对 [最新测试和反例](DIALOGUE_CHECK.md)，不能沿用旧的通过状态宣称全部目标实现。高难独立编程两组共 0/20，仍未达到 90% 目标。继续保留未见题、程序执行反例、训练数据隔离和对话复核。自我状态、情绪回路、长时线索归类和具身多专家协同仍是研究目标。

## 当前可运行版本

```powershell
Set-Location -LiteralPath 'I:\AI-new-Fram'
python -m natlife.verify_release role_upgrade
python -m natlife.galaxy_runtime
```

默认组合为 galaxy24、social_balanced、skills36 和 roles36。项目名与模型默认身份仍为 Galaxy v0.1，文件名中的数字表示秩。旧 v0.1、v0.2 和 roleplay 仅作为对照。早期 19 份中间权重已归档到本机 `natlife/adapters/archive_20261220`，原始 02:50 交接记录备份在 `.tools/HANDOVER_0250.md`。当前组合的各代父权重和用于复核的实验副本需保留。原始基座、适配器、个人反馈与密钥不进 Git。

从现有自研 Adhara2 0.3B 冻结权重重训，未找到更大可直接加载的自研基座。本轮数据含 40 个项目、改写、多轮、角色、情绪、常识、计算、澄清、诚实与冲突核验。混合集 657 行，各阶段完整输入去重后 1,587 条。主能力分支覆盖 220 个模块，可训练参数从 v0.2 的 9.53M 增至 21.44M。

## 验收与使用边界

- 100 项测试通过，含冻结权重。24 个本机发布检查全过。当前证据见 [发布组合](natlife/results/release_final36.json)、[上下文](CONTEXT_ACCEPTANCE.md)、[人格](PERSONA_ACCEPTANCE.md)。
- 片状记忆在星桥 24 轮、云桥 48 轮均全召回。脚本预先写入结构化事实。普通聊天用 `/remember 名称 内容` 写入，同名替换。当前会话关闭后不会持久保留这些项目。
- 人格 25/25，情境 8/8，真实模型常规题 25/26，迁移 29/32，新题 16/20。独立成对题经人工复核为 4/10 对。优先继续研究方向颠倒、给定信息利用、简单算术和核验质量。保留失败样例，避免把原题放进训练。R1 大规模预训练和通用可靠性、R3 真实设备专家分页与能耗尚未达成。
- `/task` 自主选择连续思考、执行、并行或结束，`/stop` 中止。默认执行限本地生成。空闲时回顾任务并产生联想，`/ideas` 查看。记录见 [异步测试](natlife/results/async_galaxy24.json)。
- 短任务或 `/practice` 后用 `/fix` 和 `/ok` 核验。空闲训练在个人目录独立进行，设有留出、通用对照和试用回滚。已验证模拟规则的同类迁移，[秩 36 升至 40](natlife/results/experience_skills36.json)，重载后新作品派单从 0/8 至 8/8。无证据表明未获反馈时能自动辨别任意错误。一个档案目录只允许一个写进程。
- 默认推理和训练用 CPU。RX 5500 XT 的 DirectML 原生三分支数值对照，以及 Vulkan 外部 4B 教师的两套上下文和人格对照均已运行。不要把外部教师成绩算入 Galaxy。

## 工程注意事项

Adhara2 子模块与 `external/adhara2_hf_artifacts/hf_soul_full` 本地基座需分别准备。多轮编码末尾只去掉 EOS，不重复添加 AI_ID。计算 loss 时移位一位并遮蔽 prompt。旧低秩合并要考虑极窄层的 SVD 实际秩。升级系统提示需同步重测各基线。数据和模型的文件散列由验证器校对。训练和 GPU 验证请按 [手册](GALAXY_RUN.md) 指定的依赖环境执行。
