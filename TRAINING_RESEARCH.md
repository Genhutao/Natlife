# 持续内化训练的论文对照与本项目改法

本记录把论文中的方法限制在 Adhara2/LoRA 与现有 N1 经验权重能够验证的范围。论文结论不等于当前模型成绩。

## 已查到的直接依据

1. Ibrahim 等，*Simple and Scalable Strategies to Continually Pre-train Large Language Models*，arXiv:2403.08763。405M 规模实验支持把**学习率重新升温、重新衰减与旧数据回放**一起使用，以减少分布迁移后的旧能力损失。
2. Abbes 等，*Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models*，arXiv:2508.01908。Llama 尺度的持续预训练中，回放和梯度对齐减少遗忘；meta-experience replay 试图用很小的额外计算获得梯度对齐收益。
3. Behrouz、Hashemi、Mirrokni，*Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*，arXiv:2606.03979。其 Sleep 原型包含三件不同的事：用扩展容量的参数承接短期记忆（Knowledge Seeding）、在参数中回放巩固、以及让模型生成训练课程（Dreaming）。这些步骤不能统称为“自我意识训练”。
4. Lee 等，*Language Models Need Sleep / Do Language Models Need Sleep?*，arXiv:2605.26099。把会话上下文在离线睡眠阶段经多轮循环写入 SSM fast weights，醒来时清空 KV cache。它直接针对长程推理和上下文压缩。
5. Wang 等，*Orthogonal Subspace Learning for Language Model Continual Learning*（O-LoRA），arXiv:2310.14152；Liang、Li，*InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning*，arXiv:2404.00228。二者都试图让新任务的低秩更新少干扰旧任务，但约束形式和适用模型不同。
6. ReCoLoRA，arXiv:2607.07719，把递归低秩合并与谱分解结合。它提醒本项目：扩大秩以后，低秩子空间本身也应参与评估，不能只看总参数量。

## 本项目已经具备的部分

- Adhara2 基座冻结，LoRA 的 `A/B` 是实际可训练参数；从父 LoRA 扩秩时，新 `B` 以零初始化，旧 delta 在初始化瞬间保持。
- `studio400code` 是真实离线权重更新：25 道代码训练题重复 81 次，共 2,025 个代码步，与 5,854 步广域回放合计 7,879 步。训练完成前不把步数当成能力。
- 代码任务由固定公开数据源及私有共识样本产生，执行测试接受的标准解才可进入训练。恢复文件保存优化器、参数、随机数和逐步摘要。
- N1 会话另有可核验的分层状态：临时矩阵、跨不同日期重复才进入慢绑定，跨层忘记会删除情节、习惯和偏好。这些是独立的小型数值权重，不等同于 0.3B 基座权重。
- 个人纠正分支 `Experience` 只在核验标签上训练候选 LoRA，并有留出、对照、试用和回滚。当前 N1 聊天页主要恢复的是数值档案，不能把它的参数量描述成整模 LoRA 在线学习。

## 本轮新增的独立训练入口

[sleep_course.py](natlife/sleep_course.py) 把公开代码混合课程改成可复现的清醒/睡眠周期：先连续学习一组新代码批次，再用按比例分配的旧语言、经验及回忆批次巩固。每个原批次只出现一次，总步数不变。

[sleep_public_fit.py](natlife/sleep_public_fit.py) 是只改变清醒／睡眠顺序的对照入口，不修改或重启正在运行的 `studio400code`。

[consolidated_code_fit.py](natlife/consolidated_code_fit.py) 再加入两项论文机制：

- 固定的 7,900 步预算内先线性学习率再升温，再按余弦日程重新衰减。三个参数组保留各自的基础学习率。
- 每 100 步应用高效 MER 的 Reptile 插值 `anchor + ε(current − anchor)`，默认 `ε=0.1`，随后把锚点更新为插值后的参数。论文在更长训练中采用 `k=500`，这里缩放到与现有 100 步耐久断点一致；这是有依据的尺度改编，不能直接引用论文数值作为本项目超参数证明。
- 锚点只保存在内存，不重复写进权重。断点必须与元更新边界对齐，恢复时从插值后的当前参数建立下一周期锚点，避免断点造成不完整窗口。
- 课程、训练入口、元参数、学习率参数都进入恢复规格。修改来源后恢复会失败，不会悄悄拼接两条训练历史。

[paper_fit.py](natlife/paper_fit.py) 把同样的学习率再升温／再衰减和 Reptile 插值用于**经过明确核验的个人纠正**。个人样本量远小于公开代码课程，默认每 8 个批次插值一次，仍取 `ε=0.1`，同样属于缩小尺度后的改编。候选训练被前台打断时直接丢弃未完成适配器；完成后仍必须经过原来的留出集、对照、10% 试探、失败回滚，没有取消现有安全门控。`Experience` 已改为调用这个入口；当前运行中的 N1 网页仍以数值档案恢复为主，这条个人纠正分支不能冒充整模在线学习已经生效。

这些入口尚未用完整 Adhara2 训练完成验收。它们只采用了分阶段回放、再升温／再衰减与 Reptile 高效梯度对齐，没有采用论文中的 RL 生成课程、奖励反馈或向上蒸馏。只有当同父权重、同秩、同步数的配对对照通过冻结能力与挑战门控，才能说某项目确实带来提升。

## 已实现但未运行验收，或尚未采用入基座的部分

- **学习率日程与 MER**：独立入口和纯函数测试已经存在，但当前 `studio400code` 仍运行固定学习率与原有混排。它正被包含在来源散列里，不能热改。完整实跑、恢复演练和配对评测属于下一轮。
- **正交或谱保护**：当前 `grow_from` 在初始化时保持父 delta，但优化阶段没有新／旧子空间正交约束。可先做小秩冻结对照，再决定是否把 O-LoRA/InfLoRA 式保护引入 400 秩分支。
- **Dreaming**：自发生成错题需要可执行判别器和反事实对照，否则会把幻觉写回权重。现阶段只允许固定测试或教师已验收样本进入代码训练，不把自由生成脚本计作有效经验。
- **长上下文 fast weights**：本项目已有日级和跨日绑定，但不是 arXiv:2605.26099 的 SSM 离线递归写权重。继续基于现有 Adhara2 只积累可验证部分，不为了追论文名词重写基座。

## 训练过程只读监测

新增 `joint_status.py`，以 mmap 只读恢复文件，按训练类型报告步数、全期与最近 50 步损失、四段损失窗口、梯度和中位数，不加载或修改参数。命令为：

```powershell
python -B -m natlife.joint_status --state natlife/adapters/studio400code.resume.pt --out natlife/results/train_status_studio400code_3200.json
```

3200 步断点的公开诊断见 [train_status_studio400code_3200.json](natlife/results/train_status_studio400code_3200.json)。代码损失四段窗口从 1.19467、0.46921、0.14907 降到 0.06190，最近 50 步为 0.04177，提示 25 道训练题已高度拟合；它不能证明留出代码独立完成。语言损失仍为 2.37–2.40 左右、最近 50 步 2.45293；权重读写从 1.12518 的全期均值降到最近 0.85431，链接从 1.56391 到最近 1.54832。训练损失只用于决定是否值得继续，不替代留出、泛化、旧能力或高难题门控。

## 下一轮门控

先等 `studio400code` 完整退出，再评测 `code4` 留出、HumanEval/MBPP 公开开发集、封存高难题、旧语言/概念记忆/情绪与角色回放。只有通过父模型改进门控的候选才进入下一轮。随后按以下顺序做受控消融，不预先假定新方法有效：

1. 同父 `studio304`、秩 400、7,879 步的均匀混排基线是正在运行的 `studio400code`。
2. `sleep_public_fit` 先检验仅改变清醒／睡眠顺序的影响。
3. `consolidated_code_fit` 再检验学习率再升温／再衰减与周期性 Reptile 的组合影响，并保存 `mer.distance`、逐步学习率、损失与最终 Adhara 适配器。
4. 对完成的候选重新核对检查点来源、断点前后锚点边界与冻结基座。只有挑战通过同时不回退旧能力、召回、删除和跨日护栏，才允许替换选定模型。若召回下降、旧能力回归或难度识别退化，就拒绝该分支，不能仅凭训练集损失选择。
