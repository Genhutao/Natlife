# 说话、倾听和安静的联合训练

[本机隔离实验](http://127.0.0.1:18291/?transient)使用原试聊配置，将 `--floor-name` 改为 `n1_voice_coupled`，保留 `--turn-link n1_turn_link_final`。旧默认值不变。此页关闭个人档案和日志。

[训练](natlife/results/train_n1_voice_coupled.json)在 N1 原有语句编码器中共用隐藏状态，预测话轮类型和对主动邀请信号的修正。后者从零初始化，旧权重沿用原路径。状态转移和暂缓回答时的恢复模型没有重训。训练 1,606,842 个参数，29,590 对表达，包含直接与委婉请求、引用、双重否定、让对方开口与请对方倾听。额外从 wide83 训练侧抽样 21,520 次，保持不同话题的旧信号。排除新对照的 72 个规范化文本。只能确认这次适配的排除情况。

对比[旧版](natlife/results/voice_scope_base86c.json)和[候选](natlife/results/voice_scope_new86c.json)，同一历史下分别测试请求安静与应该允许回应的另一句。前者继续走 16 步空闲状态再恢复。整对成功从 23/36 到 25/36。旧 38 次决定保持全对，含共用前缀的 532 条恢复路径维持 385 条正确。旧安静辨认从 52/128 到 119/128，旧短语从 80/112 降到 73/112，名字引入从 441/512 降到 415/512。不能当成整体提升。开发中看过失败样本，不是独立盲测。

隔离网页实测 9 组 36 轮。难过后要求安静、扮猫后请勿出声、说了口味后暂停发言，后台分别收到 12、12、7 次活动记录，均未主动发消息。要求打破沉默时，第二版仍叫对方静一静，联合版会主动表示愿意接着说。暂停后能找回千层酥及原来源，询问之前心情却没有想起难过。说想听它的声音有时仍无答复，要求别再说自己也会被当作不许发言。保持更新的记录只能证明调度活动。

[显卡对照](natlife/results/voice_gpu_dml86c.json)在 RX 5500 XT 上比较前向输出，184 个话轮类别、800 个状态动作、184 个邀请类别的首选均相同，最大数值误差小于 0.000009。只核对数值。

```powershell
python -B -m natlife.voice_scope_fit
python -B -m natlife.voice_scope_eval --name n1_participation --tag base86c
python -B -m natlife.voice_scope_eval --name n1_voice_coupled --tag new86c
python -B -m natlife.voice_scope_eval --name n1_voice_coupled --tag dml86c --gpu
```

训练依赖本地父权重和冻结的合成语料。最后一条需 DirectML。报告和权重均拒绝覆盖。
