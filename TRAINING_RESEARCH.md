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

## 已有代码之外新增的部分

[sleep_course.py](natlife/sleep_course.py) 把公开代码混合课程改成可复现的清醒/睡眠周期：先连续学习一组新代码批次，再用按比例分配的旧语言、经验及回忆批次巩固。每个原批次只出现一次，总步数不变。

[sleep_public_fit.py](natlife/sleep_public_fit.py) 是下一轮公开代码课程的独立入口，不修改或重启正在运行的 `studio400code`。它的来源摘要包含新课程与入口文件，可在恢复时发现来源被改动。

这项实现只采用“分阶段回放”的思想，尚未采用论文中的 RL 生成课程、奖励反馈或向上蒸馏。它是否优于均匀混排，必须与同父权重、同秩、同步数的混合课程做门控比较，不能预先宣称有效。

## 尚未采用到训练循环的部分

- **学习率重新升温与衰减**：当前 `joint_fit.py` 对三个参数组使用固定学习率。它正被包含在运行中实验的来源散列里，不能热改。下一轮应增加显式 clip 日程，并对两个日程做配对消融。
- **梯度对齐 / MER**：需要为训练批次与回放批次计算成对一阶梯度或临时快照更新。直接堆两份梯度会显著改变内存与更新尺度，当前机器仍在训练，不应当作首轮无验证改动。
- **正交或谱保护**：当前 `grow_from` 保持父 delta 初始化，但优化阶段没有新/旧子空间正交约束。可先做小秩冻结对照，再决定是否把 O-LoRA/InfLoRA 式保护引入 400 秩分支。
- **Dreaming**：自发生成错题需要可执行判别器和反事实对照，否则会把幻觉写回权重。现阶段只允许固定测试或教师已验收样本进入代码训练，不把自由生成脚本计作有效经验。
- **长上下文 fast weights**：本项目已有日级和跨日绑定，但不是 arXiv:2605.26099 的 SSM 离线递归写权重。继续基于现有 Adhara2 只积累可验证部分，不为了追论文名词重写基座。

## 下一轮门控

先等 `studio400code` 完整退出，再评测 `code4` 留出、HumanEval/MBPP 公开开发集、封存高难题、旧语言/概念记忆/情绪与角色回放。只有通过父模型改进门控的候选才进入下一轮。随后在同一父权重和秩下比较均匀混排与清醒/睡眠课程；若召回下降、旧能力回归或难度识别退化，就拒绝该分支，不能仅凭训练集损失选择。
