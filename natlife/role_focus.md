# N1 角色、道具和分享回查

本地候选权重为 `natlife/adapters/n1_role_focus_l.pt`，文件长 9,764,283 字节，SHA-256 为 `55255548621e8b0f2c91135b560760412fd295941a1697c3b9af5bb86ec708a3`。启动选项为 `--role-description n1_role_focus_l`。权重目录受仓库忽略规则管理。只复制源码时需要另行准备本地权重。

## 运行与证据

- 入口 `role_focus.py` 从本地检查点一次加载全部五级读头。继承原有 `RoleDescription`，其人设、命名、退出和发声权重保持冻结。角色判断只读角色地址上的字向量，场景里的物品或地点不参与角色类型打分。
- `role_focus_frame.py` 定位动作和受事，判别角色是动作发出方、受动方还是仅在物品附近。只有已采纳且已发出的角色回复才能建场景。写入可分享物品还需动作方向、食物分类和原有 `Portion` 概念回读一致。物品没有现实主人，不能作为已经递交或收到的证据。
- `role_focus_amount.py` 读出份量和原文边界。改口重算原先的提议，保留物品来源。原语音的默认量词仅在边界匹配时才替换。
- `role_focus_scene.py` 区分身份、道具、先前请求、受益人、拒绝者、份量与收货核对。角色回查沿用原角色网络的 `who` 发声器。分享与回查沿用已训练的分享状态转移及发声器。拒绝不要求把道具先认成食物。查询本身不写入新份量。不同用户的状态分别保存在所在对话的 `scene_focus`。当角色或其首次来源改变、跨日、被纠错、距场景开始满九轮或满 210 秒，旧证据不可读。
- 真实控制器先通过 `propose_scene(c, text, day, variant, now)` 取候选，发出后再调用 `seed_sharing(c, text, day, out, now, prior)`。这两步分开，候选阶段不发布新事实。完整入口、网页联调及对话链由主集成记录说明。

## 复现

在项目根目录运行。训练、检查点、结果均采用独立名称，保存时禁止覆盖已有文件。以下按训练依赖排序，供具备原始基础权重 `n1_role_description_g` 的干净副本使用。每轮只优化当轮新增参数。已装有最终检查点时可直接跳到验证。

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -m natlife.role_focus_fit --seed 52633 --batch 36 --steps 2350 --save n1_role_focus_c
python -B -m natlife.role_focus_frame_fit --seed 524069 --batch 56 --steps 2100 --save n1_role_focus_frame4
python -B -m natlife.role_focus_amount_fit --seed 251492 --batch 48 --steps 1250 --save n1_role_focus_h
python -B -m natlife.role_focus_scene_fit --seed 90221 --batch 44 --steps 2600 --save n1_role_focus_k
python -B -m natlife.role_focus_scope_fit --seed 717812 --batch 44 --steps 1750 --save n1_role_focus_l
```

隔离回放使用项目本地的 `n1_sprout`、`n1_referent_share`、`n1_word_sharing_commit` 与 `n1_word_sharing_context`。测试还可按原模块要求加载剧场权重。缺少可选权重时部分 pytest 项会跳过。五级重放审计还需各级检查点与对应训练报告。

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_role_focus.py tests/test_role_focus_scene.py tests/test_role_focus_reference.py tests/test_role_description.py
python -B -m natlife.role_focus_visit n1_role_focus_l
python -B -m natlife.role_focus_audit n1_role_focus_l
```

若需另存审计，可加 `--save --suffix rerun1` 并每次使用未占用的后缀。可对照 [最终审计](results/audit_n1_role_focus_l_reviewed.json)。保存前会按种子重放每一级实际接受的样本，核验各级去重数、检查点摘要和父权重摘要，分别列出规范化字符串交集。该步骤只能检查这些生成器的原句重合，无法证明所有近义叙述都独立。

## 结果和边界

本机 49 个 pytest 项通过，未跳过。隔离回放使用真实读头、状态转移、概念记忆和发声器，首轮“已被控制器采纳”的信号由隔离对象提供。它不覆盖网页、完整调度或真实档案。多个版本根据开发结果迭代，因此这些数字用于回归检查。

| 评测 | 结果 |
| --- | --- |
| 角色与受事互换、改写、边界、连续回合 | 8/8 对、10/10、22/22、10/10 |
| 原角色回归和保护项、原有加迁移多轮绑定 | 64/64、16/16、31/31、16/16 |
| 另组角色迁移 | 44/48 对，受事识别 75/96，控制 17/20 |
| 身份及物品问句、人物与份量对比、控制 | 22/22、16/16、21/21 |
| 四组故事、另三组网页问题的隔离重放 | 16/16、7/7 个跟进回合 |
| 后加的语境读头单测 | 原始 21/25，剔除早期训练自然碰撞后 18/22 |
| 省略请求 | 单读头 40/40，连同旧模块严格按原标签为 35/40，另组综合 15/18 |

五级重放的去重样本数依次为 84,057、116,721、52,417、112,684、73,886。59 条场景检查及七组故事的原句均没有碰撞。新加的 25 条语境检查中，“你怀里是什么？”与“你想吃啥呢？”曾由 K 的生成器自然产生，“不演啦”曾由 C 的生成器产生。三条保留在回归结果中，单独列作 `regression_only`。显式留出的测试在对应训练前统一规范化排除。

在严格按原标签计错的五个省略请求中，两句拒绝和一句角色回查得到了相应答复，旧标签只允许空操作。另两句仍有实质问题。“我给你掰一块下来吧。”会被反问是哪一份，“我是说，给我一块橡皮。”会被反问是哪样吃的。另有复杂定语会错绑角色和道具。单独的“布丁”食物分类分数约 0.285，仍不足以发起正向分享。明确拒绝可回查，退出角色后仅靠该模块无法追溯物品。部分受益人回查只生成“我们刚聊到她”一类弱表述，不能据此认定已有自然流畅的完整对话。
