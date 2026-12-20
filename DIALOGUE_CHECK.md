# Galaxy 多轮对话复测

本机启动 18081 后运行 `python -m natlife.dialogue_chain`。程序在临时档案运行真实网页后端，按默认两轮历史、温度 0 回放。前两组分别给一个错误的初始判断，以后每轮都用实际模型回复。各组重置对话，模拟新对话保留同一隔离档案。不读取用户聊天。

旧页面的[基线回放](natlife/results/chain_baseline.json)在 8 组 29 轮中有 15 轮命中原自动检查，只有角色组整组通过。新检查收紧了反义和错误措辞条件，增加希望独处的对照组。见[逐轮结果](natlife/results/chain_current.json)。自动检查只看必要概念、冲突和复读，需要再逐句核对。用例用于迭代，不能代表独立盲测。

新增分支根据语句和对话状态选择权重。repair44 处理否认、指代与接续，repair52 处理意图对比和部分有依据的解释。显式切换主题时隔离旧上下文。明确更正紧邻的同日喜好会替换旧的对应记忆，普通新增喜好并存。移动物品时从同一段用户陈述寻找明确的先行词。两者依赖中文规则，可能误判。记忆提取和模型生成分别测试。旧的错误回答不会作为个人经历。

在准备好 conversation40 后从项目根目录执行以下命令。按需加载两个分支会增加内存用量，模型权重保留在本地。

```powershell
python -m natlife.repair_practice
python -m natlife.repair_contrast
python -m natlife.continual natlife/data/repair.jsonl natlife/adapters/repair44.pt --parent natlife/adapters/conversation40.pt --rank 44 --epochs 2 --lr 0.000036 --threads 6
python -m natlife.continual natlife/data/repair_contrast.jsonl natlife/adapters/repair48.pt --parent natlife/adapters/repair44.pt --rank 48 --epochs 1 --lr 0.000025 --threads 6
python -m natlife.continual natlife/data/repair_contrast.jsonl natlife/adapters/repair52.pt --parent natlife/adapters/repair48.pt --rank 52 --epochs 2 --lr 0.000024 --threads 6
python -m natlife.dialogue_chain
python -m pytest tests/test_dialogue_chain.py -q
```


## 2026-12-20 验收记录

- 旧对话的“你冲动做事”是截图中的模型原句。第一组的用户开场是重建的，未使用浏览器里的完整个人聊天。第三次迭代后，9 组 32 轮通过回归信号，116 项测试通过。真实网页另外测试了邮票位置、爵士乐改相声、同一个情境下的陪伴与独处。摄影入门的换一种说法仍过度接近原句。自动回归不能代替开放对话的独立评分。
- 位置更新是网页对用户原句的提取和指代解析。含糊或同时出现多个物品时可能无法解析。更正喜好依赖明确标记和相邻的用户陈述，无法自动纠正所有错误。
- 增补训练把秩从 40 增至 44、48、52。repair52 可训练参数 30,971,200。复用了旧课目，训练行数不能视为等量的独立语义。网页按场景择一加载。三个新增上线分支 [repair44](natlife/results/gpu_repair44.json)、[repair52](natlife/results/gpu_repair52.json)、[python40](natlife/results/gpu_python40.json) 各 3 组原生 DirectML 和 CPU token 一致。网页常规推理仍为 CPU。
- [干扰实测](natlife/results/cue_memory.json)通过 1,215 条模拟经历验证。先以日期、餐次或强印象筛选，再结合词组稀有度和会随时间及同类记录衰减的相似度。91 个编号地点、12 个近似中文地点和一个不存在的地点符合预期。大量记录直接通过 PatchStore 构造，只有后续样例经过自然语句提取。强印象与常规日常的半衰期分别采用 75 天与 6 天的实验值，未以真实人类数据校准。仅检索激活值衰减，原库保留记录。短时索引是由文本特征构成的内存矩阵，与离线岭回归检索头和语言模型参数分开。这个实验不证明人脑式遗忘。
- 示例可先说“24天前中午我在杏花楼吃了砂锅。”新开对话问“24天前中午吃的啥？”，再补充“我记得是在杏花楼。”。回查来源的末八位编号可以和面板对照。网页只列出最近四十条经历。
- 网页新接入共享情绪核心，通过人工构造的五组评价向量训练，中文线索来自规则。余留情绪参与含糊接续和空闲回顾，网页面板显示模型估计、当前活动与运行目标。它不具备可证实的主观感受或人类自我意识。在隔离网页点五次“现在回顾”，有近期可用话题时前四次选回顾，一次自由联想。若模型草稿无法关联线索，则按来源生成待核对事项。这个比例是调度策略，不能解释成模型自己决定的频率。
- [代码实测](natlife/results/code_python40.json)是自拟十道高难算法题的开发诊断。冻结的 Adhara2 配合 [skills36](natlife/results/code_skills36.json) 时没有可解析的 solve 函数。新增 Python 数据包括 30 个不同函数的四种提问，按 120 行训练三个 epoch。python40 有 5/10 可解析，5 份均由[独立反例](natlife/results/code_counterexamples.json)证伪，实际独立完成率 **0/10**，未达 90% 目标。执行器仅复查逐条核对过且内容哈希匹配的五个短函数，无法作为任意代码的运行器。网站将这个分支标记为 Python 草稿，不自动执行。
- 尚未完成长程泛化、开放语言理解、高难编程目标和具身交互。现有角色、情感、记忆和执行分支属于可观测软件能力。选择适配器和异步生成不等同于完整端到端 MoE/MoA 训练。

## 新增代码分支与复测

```powershell
python -m natlife.python_practice
python -m natlife.continual natlife/data/python_practice.jsonl natlife/adapters/python40.pt --parent natlife/adapters/skills36.pt --rank 40 --epochs 3 --lr 0.00008 --threads 6
python -m natlife.code_challenge natlife/adapters/skills36.pt
python -m natlife.code_challenge natlife/adapters/python40.pt
python -m natlife.code_counterexamples
python -m natlife.cue_eval
python -m pytest tests/test_situated.py -q
```
