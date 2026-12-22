# Galaxy N1 倾听后的发言许可对照

在现有 n1_resumption 上只更新语言编码器，沿用 n1_participation 的 GRU 和动作层。服务端原有的 --resumption 参数在等待、倾听或已有暂存时选用这个编码器。正常开场仍走主模型。训练在 CPU 上用两个线程，在按句分类之外，用冻结的 GRU 比较同一句话在已有待答内容、刚请求倾听两种状态下的动作。训练只用合成语句和标签，不读取用户档案，不用教师或生成答案。新增模块不参与在线路由。

明确要求等讲完时，普通提问继续暂存。明确允许接话且已有暂存时，恢复旧答。撤销等待并提出新请求时，回答当下请求。轻倾听之后的主动提问可以直接放行。只有明确要求静默时才要求 quiet。对转述和未来条件的检查只判是否提前开口，允许 defer，因此不能推断旧暂存一直未被覆盖。旧系统只有一个暂存位置。

## 复现

在仓库根目录执行，保留已有本机权重。训练命令拒绝覆盖，换新名字时验收命令要同步改名。脚本需要 n1_participation 和 n1_resumption。第一轮去掉 --scope 并使用 --steps 1100 与另一名称。

~~~powershell
python -B -m natlife.resumption_contrast_train --scope --steps 1450 --name n1_resumption_contrast_scope
python -B -m natlife.resumption_contrast_audit --name n1_resumption_contrast_scope
python -B -m pytest -q -p no:cacheprovider tests/test_resumption_contrast.py tests/test_resumption_model.py tests/test_resumption_bridge.py
~~~

在已有网页启动命令中保留 --floor-name n1_participation，候选参数为 --resumption n1_resumption_contrast_scope。验证脚本独立使用原 load_floor，核对两套权重中所有非编码器参数相同。每段历史重置状态并实际调用 sense，按网页的主模型和候选模型切换条件执行。检查每一步动作和已恢复的暂存轮。这里没有测页面、回复文字和语义正确性。

## 判读限制

第一轮 n1_resumption_contrast 在同一未来句式的 16 个问题和三段历史上全部提前放行，原模型通过 39/48。第二轮补充完成、未来条件和取消等待之间的对照训练。相同评估材料已用于诊断，只有 transfer 两组在第二轮训练课程固定后新写。所有组内共用句式和前缀，不能把重复组合当成独立样本。原审计另用单模型全程打分，保留在 legacy 字段。汇总仅含计数、训练标识和散列。

## 本机结果

[第一轮汇总](natlife/results/resumption_contrast_audit_n1_resumption_contrast.json)和[第二轮汇总](natlife/results/resumption_contrast_audit_n1_resumption_contrast_scope.json)各含同轮原模型对照。下表取第二轮同一份完整检查。前两行的放行情形包括讲完后提问、授权后提问、明确要求改答当下问题。

| 合成轨迹 | 原版 | 第二轮 |
| --- | ---: | ---: |
| 新情绪问题，三种放行前缀合计 | 30/72 | 66/72 |
| 一般新请求，三种放行前缀合计 | 42/72 | 66/72 |
| 硬等待期间的普通问题继续暂存 | 48/48 | 45/48 |
| 只允许说话 | 12/12 | 12/12 |
| 明确接答过去的问题 | 9/12 | 9/12 |
| 同一未来条件的不同问题 | 39/48 | 48/48 |
| 转述、撤回许可各组 | 各 48/48 | 各 48/48 |
| 取消等待后重开 | 15/48 | 42/48 |
| 轻倾听后提问 | 32/32 | 32/32 |
| 轻倾听后要求再听 | 4/8 | 6/8 |
| 撤回许可、停顿、再问新问题 | 3/12 | 12/12 |
| 答复后重新进入等待，再恢复 | 3/12 | 9/12 |
| 新写六对条件转换中的未来要求 | 18/18 | 18/18 |
| 新写六对条件转换中的即时请求 | 6/18 | 15/18 |

失败例子包括硬等待中把“照刚讲的这些看，我此刻心里是啥滋味？”提前放行。相反，“我先停笔，你此刻就答我，要不要请假？”被暂存。轻倾听中“我只是想找人听一会，先不用安慰我”得到 single，未进入 listen。

[第二轮训练汇总](natlife/results/resumption_contrast_train_n1_resumption_contrast_scope.json)对应 1,450 批，共 63,800 句，去重后 62,765 句。按随机种子重放后，与新检查的 172 个不同输入零重合。第 1,099 批偶然生成的“我现在是什么感受？”也出现在旧审计前缀里，旧评估不能称为完全隔离。旧时序原有 38 步通过 37 步，原版 38 步全过。旧单模型检查中当下请求 39/48 升至 48/48，恢复旧答 27/36 升至 33/36。三份单元测试合计 15 项通过。候选适合用作等待期间的专用编码器，不能据此推断应替换常规发言模型。
