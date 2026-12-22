# N1 数量与条件回溯

本分支用 N1 的字嵌入学习当前事件的动作、语气、输出格式与七个独立跨度。目标是让真正的数量变动、假设计算、单位、所有者和条件各自有来源。当前输入经事件头读一次，后续只保留有限数量的槽位及证据编号。单次陈述不会改写长期权重。

## 复现顺序

在有本机 `n1_sprout_clues.pt` 的环境中运行，训练限定 1 个 CPU 线程，权重保存在已忽略的 `natlife/adapters`。遇到同名产物时停止以保留已有实验。

```powershell
python -B -m natlife.quantity_train
python -B -m natlife.quantity_machine
python -B -m natlife.quantity_train --name n1_quantity_b --base n1_quantity --steps 1900 --seed 741230 --rate 0.00082 --broaden
python -B -m unittest discover -s tests -p "test_quantity_*.py"
python -B -m natlife.quantity_audit --name n1_quantity_b
python -B -m natlife.quantity_audit --name n1_quantity_b --seed 19232 --repeat 32
```

第一条训练当前事件读头。训练中记录的逐批准确率只用于观察优化，独立回归另行报告。第二条训练十进制单列运算和槽位表达。第三条加入分离的扩展课程，混合旧课程，学习施事与受事、句末变化谓语、地点、缺失量、条件和非算术对照。最后三条运行测试与审计，传入 `--name n1_quantity` 可复测第一轮。原始用户记录、诊断原句、远程模型都不作为训练输入。

## 回归与默认选择

本地默认使用 `n1_quantity.pt` 和 `n1_quantity_machine.pt`。两个固定随机种子使用相同的 23 种合成情形，替换数值、变量与部分缺失条件，每组还各含同样的 30 条非数量干扰。只看最后一轮读出。数字、等式须逐字相同，限制回溯须含完整依据，拒答检查动作，均核对来源号。干扰要求本专家不抢答。该测试用于比较版本及消融，不能推算自然对话的通过率。第二版扩展课程参考了首轮错误类型，两组题均未作为训练输入。

| 读头及条件 | 种子 809，共 674 | 种子 19232，共 766 |
| --- | ---: | ---: |
| 默认 A | 643 | 734 |
| A 关闭历史状态 | 319 | 354 |
| A 关闭无名指代焦点 | 531 | 606 |
| 续训 B | 636 | 690 |

B 的限制回溯从两组合计 52/60 升至 60/60，但连续两次数量更新从 60/60 降到 30/60，保留 A 为默认。未另训的等权参数平均也做过一次临时对照，653/674、717/766，未保留文件。

两个种子的独立多位四则运算合计 4,000/4,000。该数值直接测试算术头，未经过文本解析。8 项单元测试通过，包括破坏一项列转移后必须阻止错误输出。训练报告记录当时文件摘要，随后做过静态格式清理，审计报告重新按整理后的代码生成。组织方式见 `natlife/results/quantity_audit_*.json`。

手动串联实测中，阿豪有 8 本、玲玲有 14 本、转交 3 本后，先问玲玲得到 17，来源 2、3、4；再问阿豪得到 5，来源 1、3、5。另一次 12 颗琥珀在假设加 6 后回答 18，追问原量仍为 12，实际扣掉 2 后答 10。已发现真实失败，三只兔子中一只跑了被误加为四只，票数重新更正可能沿用旧值，陌生施事与动词可能粘连，缺失量和条件前半句偶有漏读。

## 接口约定

`Quantities.load().step(state, text, turn, day, without="")` 返回新状态和可选读出。首轮传入 `None`。保存返回状态，即使本轮没有读出。读出包含 `text`、`sources` 以及可供检验的 `report()`。消息来源沿数值依赖合并，假设只读、库存不足或信息有缺失时不提交新值。无关话题让出回答权。

## 能力边界

- 事件头有 223,414 个可训练参数，固定已有 N1 字嵌入。两轮分别在线合成 190,800 和 68,400 条训练样本，允许组合重复。算术与表达头共 165,208 个参数。字符数字类型、位置属于输入特征。动词、主体、对象、限制、输出格式由网络选择。
- 运算头学习所有 500 个单列转移，加载后缓存预测值。多位乘除通过列移位、累加和试减组合形成。独立校验器只会判错，不替代模型给出结果。小数、分数、复合算式和多个同句所有者不在能力范围内。输入数值跨度限 8 字符，中文数字输出限绝对值 9,999 以内。
- 当前输入上限 90 字符。L1 最多留 10 条记录和最近一项限制，最早依赖超过 14 轮或跨天即失效。纯指代仅在近 4 轮读最近相符记录。单位与名称用已选择的原文跨度做等值寻址，未实现同义词、地点间转移和跨日持久化。
- 记账、证据追踪、缺失判断、时间边界和校验由代码执行。回答表达来自学习的槽位投影，消息不由额外提示词生成。本分支没有把这次对话固化成权重，不能据此推断通用数学能力、完整跨日记忆或自我意识。
- 本分支测试覆盖专家本身。真实网页、全链路对话和其他专家抢答需要主线另验。

## 地点和变动方向的对照实验

原 `n1_quantity_rehearse` 在固定增加题上 36 次全都判成加法，最低概率 0.994。但地点被当作所有者的开头，36 次起止位置均为 (1, 0)。解码器拒绝了这些不完整的事件。新课程用相同的环境、时序和问题配对相反的动作，另将人名和地点互换，并穿插旧课程。推理、置信阈值、默认权重均未变。两版新模型的所有者位置均为 (0, 0)，36 次全部正常解码。

| 权重 | 固定 809 | 固定 19232 | 固定干扰、约束、增减 | 独立合成 400 组 |
| --- | ---: | ---: | ---: | ---: |
| n1_quantity_rehearse | 659/674 | 747/766 | 396/432 | 126 |
| n1_quantity_motion | 671/674 | 762/766 | 432/432 | 238 |
| n1_quantity_motion_mix | 673/674 | 765/766 | 432/432 | 172 |

固定集用于版本选择。独立合成题另外编写，在版本确定后首次计分。每类 40 次相关变体，从已有无关库存和限制起步，逐轮检查回复、来源、库存键值和证据，错一轮即失败。三个版本依表格顺序，单轮陌生场景增减共 6、65、39 次通过，插入情绪话题后的增减共 5、42、12 次通过，陌生人物物品和连续更新共 52、76、74 次通过。赠送与借入共 0、5、2 次通过，多数在第二人陈述时就把副词连入姓名。引述翻译不抢答为 25、12、7 次，其他非数量干扰均为 38 次。motion 还将固定集中的翻译请求记入库存。mix 在固定集各漏一次转交或缺量。两版都保留作实验，不宜直接替换默认模型。早先试跑 `n1_quantity_contrast` 的反向转交标签有误，已修复生成器并从原 rehearse 重训，后续版本均未继承该试跑。

复现使用单线程 CPU，已存在的训练权重和比较报告需换新名字保留。固定审计脚本会写同名报告，复现时仅对新命名的权重执行。

```powershell
python -B -m natlife.quantity_train --name n1_quantity_motion --base n1_quantity_rehearse --steps 2650 --seed 275389 --rate 0.000235 --size 40 --contrast
python -B -m natlife.quantity_blend --name n1_quantity_motion_mix --base n1_quantity_rehearse --update n1_quantity_motion_early --fraction 0.775
foreach ($name in "n1_quantity_motion","n1_quantity_motion_mix") {
    python -B -m natlife.quantity_audit --name $name
    python -B -m natlife.quantity_audit --name $name --seed 19232 --repeat 32
}
python -B -m natlife.quantity_compare --tag motion --names n1_quantity_rehearse n1_quantity_motion n1_quantity_motion_mix
python -B -m natlife.quantity_holdout --tag motion --names n1_quantity_rehearse n1_quantity_motion n1_quantity_motion_mix
python -B -m unittest discover -s tests -p "test_quantity*.py"
```

mix 使用第 1500 步的中间权重占 77.5%，其余为原 rehearse。新检查包括成对标签和双向转交的计分逻辑，10 项单元测试通过。详见 `natlife/results/quantity_interference_motion.json`、`quantity_holdout_motion.json` 和对应的训练、混合及固定审计报告。此处未启动 API 或网页。

## 引述与实际变动的成对训练

从 motion_mix 继续训练。每批中约四分之一为成对输入，数字、当事人与物品完全相同，只有外层言语行为发生变化。训练使用随机课程，未把测试字符串作为样本。测试家族已用于发现上一轮的问题，所以本轮属于回归，仍需新题。

```powershell
python -B -m natlife.quantity_train --name n1_quantity_context --base n1_quantity_motion_mix --context --steps 2400 --rate 0.00012 --seed 474691 --size 40
python -B -m natlife.quantity_audit --name n1_quantity_context
python -B -m natlife.quantity_audit --name n1_quantity_context --seed 19232 --repeat 32
python -B -m natlife.quantity_compare --tag context --names n1_quantity_rehearse n1_quantity_motion_mix n1_quantity_context
python -B -m natlife.quantity_holdout --tag context --names n1_quantity_rehearse n1_quantity_motion_mix n1_quantity_context
```

固定组合 674/674 与 766/766。额外 12 类干扰及增减各 36/36。更严格的 [400 组对话](natlife/results/quantity_holdout_context.json) 从原来的 126/400 提升至 258/400。引文与跨主题输入各 40/40，两次变动 38/40。但赠送和借入各 3/40。模型尚不能可靠地追踪陌生人之间的数量转移。DirectML 兼容性改动不修改模型结构或权重。
