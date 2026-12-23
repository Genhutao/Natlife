# 秩 192 的原生写入实验

[训练记录](natlife/results/train_studio192.json)和[课程账本](natlife/results/ledger_studio192.json)对应同一份本地模型。保留秩 176 的初始增量，扩展到 220 个模块和 114,355,200 个可训练参数。3,997 步中 1,392 步从两次相同问题、不同经历的对比直接学习写入，1,015 步显式学习文本，1,590 步回放旧课程。写入损失在全部 1,392 个成对步骤中均有写分支梯度。末 100 对中两边首个不同词元分差均正确的有 32 对，前 100 对为 0 对。该部分为训练指标。

旧导出检查将记忆层的 LoRA 因子和因插入模块而改变的冻结层名称都算入了差异。现在显式验证实际可训练集合，恢复原名称后对全部基座和在线记忆与载入值各做一次摘要比较。首次导出失败后，从第 3,875 步的本地恢复点重跑了尾段。迁移时要求仅逆转审计改动即可精确重建旧源码，其他配置和文件摘要均须相同。恢复点只包含训练因子、优化器、随机数状态和指标，没有来自此前进程的在线记忆。验证范围是恢复后的载入和导出之间。471 个基座张量中含 100 个在线状态张量，440 个 LoRA 因子单独训练。单测包含主动篡改状态的反例。

## 分开比较历史输入

[同题双经历](natlife/results/native_studio192_624932_36_x1.json)共 72 对合成情境。144 次真实写入的矩阵都发生变化。成对指标要求两种历史输出都精确正确。

| 提问条件 | 无写入 | 仅原生记忆 | 仅记忆成对 | 提供原文 | 原文成对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 熟悉表达 | 2/72 | 9/72 | 0/36 | 72/72 | 36/36 |
| 新词与新表达 | 0/72 | 0/72 | 0/36 | 49/72 | 20/36 |

[长上下文](natlife/results/long_probe_studio192_52329.json)原文直接输入 76/288，超长 87 题也保留在分母内。[筛选后](natlife/results/selected_probe_studio192_event_salience_52329_carry.json)有来源答对 227/288，[筛选与改写](natlife/results/selected_probe_studio192_event_salience_v2_573217_carry_reword.json)有来源答对 169/300。相同测试下秩 176 分别为 252 和 176。能从一段筛选后重新输入的文本作答，与只靠参数恢复细节是两种不同证据。

[阅读回放](natlife/results/reading_replay_studio192_studio160.json)命中 804/1,219。[条件变化回放](natlife/results/choice_replay_studio192_studio176.json)命中 912/1,060，完整通过 96/143 组。两个留出与课程账本均未发现重复开头、完整输入或场景，最后一句重合分别达 189 与 530 条。[反事实改动](natlife/results/twin_studio192_369147.json)整组通过 0/80。

人工阅读[自由对话](natlife/results/free_studio176_studio192.json)全部 38 轮。两跳找车票先答容器，更新后答对琴房。语义错误包括在扮演反派时自称守门人、否定用户已纠正的情绪、把 9 加 12 算成 24。现用网页保留原服务。上述评测由自研学生完成，不能据此宣称长期学习或独立编程达标。

依赖本机私有课程、原始基座、父适配器和本地 Python 环境。用 `python -m natlife.native_train` 进行训练，`python -m natlife.native_ledger` 重建训练记录，`python -m natlife.native_probe --name studio192` 运行原生写入对照。训练和探针均拒绝覆盖成品。用 `python -m pytest tests/test_native_isolation.py tests/test_native_encounter.py tests/test_native_projection.py` 检查冻结范围和投影接口。
