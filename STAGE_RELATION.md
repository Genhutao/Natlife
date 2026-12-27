# 角色场景中的转述与替人请求

2026-12-27。此实验针对一个明确弯路：把“转述者”当成“想吃的人”，以及把“我替她要”当成她本人想吃。它仍然只在短时的剧情场景内生效，没有把演绎动作写成现实交付。

## 已有问题

`n1_stage_view_b` 对“她说他想吃”读出了 `peer_desire/wish`，但把参数 `P` 指向了开头说话的“她”，而不是“说”后面的“他”。同时，`n1_role_focus_l` 把“锅贴”判为道具，食物分数只有 0.0023，剧情食物入口因此关闭。角色焦点必须先把食物属性识别出来，场景读头才有机会运行。

## 训练与评估

- `n1_role_focus_m` 从 `n1_role_focus_l` 续训，只更新场景谓语、方向、食物和请求头；增加日常食物名称，使用未改动的原课程与测试排除项。固定场景评估的 15/16 与父模型一致，请求 40/40、否定 22/22、角色颈部 64/64 与父模型一致。新增“锅贴”食物分数 0.9412。未见食物仍有误判，这只是扩大覆盖，不代表无限开放概念理解。
- `n1_stage_view_reader_d` 使用已有 `stage_view_link` 课程继续训练，使跟在意念动词后的人成为参数；`d` 的交叉代词正确但置信度偏低。
- `n1_stage_view_g` 从 `d` 继续，加入 50% 旧课程回放和 50% 带具体食物宾语的转述/替人课程。固定独立场景评测为 **14/14**，与 `b` 持平，并修正“她说他想吃”指向“他”、“他说她想吃”指向“她”。
- `stage_view` 的时刻状态现在可以同时保存多个剧情事实：`reported` 记录被转述想吃的人，`addressed` 记录你替谁开口。追问“谁想吃”取转述者所说的主体，追问“谁替她要的”取请求的受益人。
- `n1_food_span_a` 是新增的小型食物跨度读头，输入“她说他想吃锅贴”时抽出 `锅贴`。它的合成验证为 240/240；未参与训练的食物集为 184/200，说明部分字符能迁移，不能当作开放世界食物理解。没有道具的“请扮演一只小猫”现在也建立空白短时场景；后续食物句会补上该场景的食物，并同时保存转述意愿与替人请求。
- 网页服务需要显式配置 `--role-description n1_role_focus_m --stage-view n1_stage_view_g --food-span n1_food_span_a --referent-share n1_referent_share`。未配置时，旧入口不会被自动替换。

本机实测：

```text
用户：我扮演一只守着锅贴的小猫。
用户：她说他想吃锅贴，但我只是替她要一口。
回复：听你这么说，他也馋锅贴了。好，一口锅贴给她留着。
用户：到底是谁想吃？
回复：刚刚你说，想吃锅贴的是他。
用户：是谁替她要的？
回复：是你开口的，你说给她留点锅贴。
用户：不演了，现在你是谁？
回复：收工啦。我是N1，刚才扮的是小猫。
```

同输入下的否定测试“他说他不想吃”得到 `decline`，追问“谁不想吃”回到“他”。带引号、假设的句子不写入剧情事实。

## 边界

- 当前复合句支持两个短句的转述意愿和带份量的替人请求，并支持逗号、分号、句号以及“但/不过/可是”连接词切分。没有学习任意多层的转述链。
- “她说他想吃锅贴，但我是替他要的”缺少份量时仍不能稳定补全双事实；“她本人想吃吗？”在多主体同时存在时仍可能只返回最近确认的主体。这些是下一步，不能据此声称已具备通用自然语言理解。
- 场景事实只存在短时作用域内，退出角色不再能作为现实道具使用。没有在现实世界中实际递出物品。

复现命令需要本机权重与父检查点：

```text
python -B -m natlife.role_focus_food_fit food1 --save n1_role_focus_m --steps 1400 --batch 56 --seed 812071 --rate .0011
python -B -m natlife.stage_view_refit d --parent b --course link --steps 2200 --batch 64 --seed 415701 --rate .00112
python -B -m natlife.stage_view_refit g --parent d --course linkfoodx --steps 2200 --batch 64 --seed 415704 --rate .00065
python -B -m natlife.stage_view_bundle g --steps 1250
python -B -m natlife.stage_food_span_fit a --steps 1700 --batch 64 --seed 56901
python -B -u -m natlife.stage_view_eval
python -B -m pytest -q tests/test_stage_view_links.py
```

评测输出：`natlife/results/stage_view_eval_n1_stage_view_g.json`、`natlife/results/train_n1_role_focus_m.json`、`natlife/results/train_n1_stage_view_reader_g.json`。
