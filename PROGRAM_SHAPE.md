# 从题面预测参数用途，再生成程序

在 B 版程序生成器上新增 473,019 个参数。训练时从抽象语法树提取形参使用、变量依赖、控制流与结果之间的关系。有训练侧类型证据时加入输入输出类型监督，未知标签不计入损失。推理时只读题面。每个参数分别占一个可寻址位置，生成器既可以读取整体信息，也可以关注某个参数的用途。

[训练记录](natlife/results/program_shape_a_training.json)覆盖 2,853 个不同程序，单轮 476,317 个生成动作。有效梯度参数 1,748,927，总参数 2,107,291。该分支是独立的程序生成研究原型，未进入默认聊天服务。

## 题面改写与跨类表现

[同一权重启用和关闭分支](natlife/results/program_shape_a.json)共测试 414 条题面。相同题面和答案只执行一次，合计 467 次隔离判定。复核时逐项重新生成，核对判定摘要及训练重合。原文和改写共享测试向量。

| 两种表述都通过 | 启用 | 关闭 |
| --- | ---: | ---: |
| 历史开发题 | 12/16 | 6/16 |
| 已学操作的顺序组合 | 170/179 | 163/179 |

上述历史题中，启用时有 11 对、关闭时有 5 对同时满足新程序候选筛查。另有 24 条整类排除的开发题，两种设置均为 0/24。分支有助于读懂已学操作的改写，对新算法的迁移仍未获验证。

## 固定高难题

[封存后的单次作答](natlife/results/program_shape_a_challenge.json)保留原有 20 题和 1,373 个测试样例。先封存题面摘要、模型摘要和唯一输出，然后才构造测试向量。程序在浏览器中的 Pyodide 0.27.7 隔离执行，复核时重新生成并核对封存记录。已多次使用这套题，结果属于固定回归。有限样例不能证明复杂度或算法原创性。

| 指标 | 结果 |
| --- | ---: |
| 独立完成 | 0 / 20 |
| 全部样例通过，含结构重合 | 1 / 20 |
| 通过的样例数 | 85 / 1,373 |
| 运行出错 | 12 |
| 答案错误 | 6 |
| 超时 | 1 |

唯一通过全部样例的程序与已有训练程序的规范化结构重合。11 个运行错误为 TypeError，另一个为 AttributeError。距 18 道独立完成的目标仍很远。

[事后诊断](natlife/results/program_shape_a_diagnostic.json)在作答和评分后才检查测试样例的类型。读取层判对 20 题的参数个数，最终有 18 个函数签名正确。在数字、文本和序列三个粗类别上，32 个参数位置判对 20 个，只有 10 题的全部输入粗类别正确。这 10 题中仍有 5 题运行出错。静态检查在 3 个出错程序里发现了把数值传给容器操作等问题，可能包括不会执行的分支。要同时检查嵌套元素类型、变量绑定与解码中间状态。

## 随生成过程更新变量记忆

[第二轮训练](natlife/results/program_contract_a_training.json)冻结 2,107,291 个父模型参数，只训练新增的 475,346 个参数。每个可见变量都可保留近期定义和使用状态。形参的粗类别和用途从题面预测，逐步训练使用程序前缀、静态类型和局部扰动。推理时只看题面与已经选出的动作。类型标签有缺失，不能作为可靠的静态类型系统。

在 [开发集](natlife/results/program_contract_a_development.json) 和 [固定高难题](natlife/results/program_contract_a_challenge.json) 上分别封存完整模型、关掉变量记忆、关掉整个新分支的唯一程序，不在分支之间择优。重新生成和判定记录复核通过。

| 模型 | 历史题两种表述都通过 | 顺序组合两种表述都通过 | 未见家族 | 高难题通过的样例 | 高难题独立完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整分支 | 10/16 | 171/179 | 0/24 | 105/1,373 | 0/20 |
| 关闭变量记忆 | 10/16 | 158/179 | 0/24 | 103/1,373 | 0/20 |
| 关闭整个新分支 | 12/16 | 170/179 | 0/24 | 85/1,373 | 0/20 |

完整分支对比父模型改变 15 个高难题程序。类型错误从 11 降到 6，仍有 2 个索引错误、1 个键错误、9 个错误答案、1 个超时。通过所有样例的唯一程序仍与训练结构重合。变量记忆缓解了部分错误，在新算法上没有新增独立通过项，历史改写任务还有退步。

```powershell
python -B -m natlife.program_contract_fit a --warmup 3 --epochs 16 --batch 24 --threads 2
foreach ($suite in @("development", "challenge")) {
    foreach ($stage in @("seal", "judge", "audit")) {
        python -B -m natlife.program_contract_run $stage a --suite $suite
    }
}
```

## 本机复核

需要历史训练材料、父模型与本地隔离评测环境。权重、题目逐条作答和测试向量留在本机。新训练和封存必须使用未占用的运行名。

```powershell
python -B -m natlife.program_shape_fit a --warmup 6 --epochs 12 --threads 2 --batch 40
python -B -m natlife.program_shape_challenge seal a
python -B -m natlife.program_shape_challenge judge a
python -B -m natlife.program_shape_challenge audit a
python -B -m natlife.program_shape_diagnose a
```

另有独立的开发集对照实验。同一组权重分别启用和禁用新分支，不合并候选。依次执行 `python -B -m natlife.program_shape_run seal a`、`python -B -m natlife.program_shape_run judge a` 和 `python -B -m natlife.program_shape_run audit a`。开发集得分与固定高难题独立完成率分开统计。
