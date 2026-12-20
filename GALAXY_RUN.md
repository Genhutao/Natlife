# Galaxy v0.1 本地运行与复现

> [情感追问与角色连续性实测](RELATION_CHECK.md) · 网页增加 companion52、beat44、reaction48 三个按需加载的适配器。旧版验证数字保留作对照。

> 对话更新见 [多轮实测](DIALOGUE_CHECK.md)。网页按需加载 repair44、repair52、python40，完整训练还用到中间权重 repair48。下文旧版数据保留作对照。

> [新版网页说明与复测](WEB_LIFE.md) · [打开本机聊天](http://127.0.0.1:18082/)。网页已接入分层记忆、空闲整理、个人技能、习惯、并行生成、日常对话和戏剧角色。109 项测试通过，四分支 API 的 24 项发布检查仍通过。下文保留各阶段的对照记录。

本轮沿用 Adhara2 0.3B 聊天基座，实测 342.4M 参数。基座冻结。默认名字仍为 Galaxy v0.1。文件名中的数字表示 LoRA 秩。上下文、情感、自定义角色和短任务由同一基座上的不同适配器处理。路由器按用户输入和记忆包切换，只选择权重，不拼接答案。

## 训练

在仓库根目录运行。需要 Python 3.12、PyTorch、external/Adhara2 子模块与 external/adhara2_hf_artifacts/hf_soul_full 本地权重。已提交教师输出，不需联网或密钥。离线重新生成及训练命令如下。

```powershell
python -m natlife.curriculum
python -m natlife.social_practice
python -m natlife.skills_practice
python -m natlife.refinement
python -m natlife.reasoning_practice
python -m natlife.role_practice
python -m natlife.role_refine
python -m natlife.continual natlife/data/galaxy_mix.jsonl natlife/adapters/galaxy24.pt --epochs 2 --rank 24 --lr 0.000075 --threads 6
python -m natlife.continual natlife/data/skills.jsonl natlife/adapters/skills24.pt --epochs 2 --rank 24 --lr 0.00008 --threads 4
python -m natlife.continual natlife/data/skills_practice.jsonl natlife/adapters/skills28.pt --parent natlife/adapters/skills24.pt --rank 28 --epochs 1 --threads 3 --lr 0.00004
python -m natlife.continual natlife/data/skills_refine.jsonl natlife/adapters/skills32.pt --parent natlife/adapters/skills28.pt --rank 32 --epochs 1 --threads 4 --lr 0.000035
python -m natlife.continual natlife/data/reasoning.jsonl natlife/adapters/skills36.pt --parent natlife/adapters/skills32.pt --epochs 1 --rank 36 --lr 0.000035 --threads 6
python -m natlife.continual natlife/data/social_practice.jsonl natlife/adapters/social24.pt --rank 24 --epochs 3 --threads 4 --lr 0.00009
python -m natlife.continual natlife/data/social_refine.jsonl natlife/adapters/social28.pt --parent natlife/adapters/social24.pt --rank 28 --epochs 1 --threads 4 --lr 0.000035
python -m natlife.continual natlife/data/social_balance.jsonl natlife/adapters/social_balanced.pt --parent natlife/adapters/social28.pt --rank 28 --epochs 1 --threads 6 --lr 0.000022
python -m natlife.continual natlife/data/role_names.jsonl natlife/adapters/roles32.pt --parent natlife/adapters/social_balanced.pt --rank 32 --epochs 2 --threads 6 --lr 0.000055
python -m natlife.continual natlife/data/role_refine.jsonl natlife/adapters/roles36.pt --parent natlife/adapters/roles32.pt --rank 36 --epochs 1 --threads 6 --lr 0.00003
python -m natlife.galaxy_runtime
```

初始混合训练 657 条，其中 40 个项目各 8 条，221 条能力和 116 条社交、情绪、角色样本。保留早期 DeepSeek 输出，新增 60 条本机 GPU 教师输出，经筛选与校订并补充可验证目标。独立训练的能力分支逐轮使用 221、321、176、442 条，人格分支逐轮使用 178、94、71 条。本次具名角色扩展之前合计 2,160 行，按完整输入消息去重得 1,587 条，其中 434 条含至少两轮用户输入，末轮问句去重得 1,377 条。旧 v0.2 的数据含回归原题，本轮从基座重新训练，排除 25 和 26 探针原文及星桥、云桥。新增 32 道任务、8 道情境对话也检查原文隔离。迭代中查看过这些题的成绩，应理解为开发评测。

每个分支挂载 220 个线性层。24、28、32、36 秩分别有 14,294,400、16,676,800、19,059,200、21,441,600 个可训练参数。最后一批实际有梯度的参数分别为 12,819,840、14,956,480、17,093,120、19,229,760。记忆写入涉及的 K/V 在单个短块内没有后续读取可回传。扩秩保留旧低秩乘积，新列在开始时贡献为零。只计算移位后的答案损失。推理时将增量折进内存副本，按需载入，多副本会增加内存占用。适配器、用户记录和实验私有版本保存在被 Git 忽略的 natlife/adapters 中。

## 自定义角色

具名角色在原社交分支上增训 392 行和 240 行，第二阶段含 72 行复习。完整结果见 [角色实测](PERSONA_ACCEPTANCE.md)。在网页输入“可以扮演花音嘛”，再补充“她是一个安静的女孩，喜欢唱歌。”。角色标记旁的 × 用于退出，也可以输入“换成小夏吧”或“停止扮演”。切换会清除旧角色设定。

角色名和简短设定通过每个标签页单独保存的记录传回，不占用历史轮数。选择仅当前消息时这份记录依然存在，点击新对话即可清除。具名角色生成最多使用上一轮问答和当前消息。直接调用 API 的客户端应在 messages 中保留最初的角色指令。网页可以自动按日期记录个人经历。[概念上下文边界](CONTEXT_ACCEPTANCE.md) 说明了测试与网页的区别。

## 用浏览器聊天

先运行 `python -m natlife.galaxy_api`。等权重加载完成，在另一个终端运行 `python -m natlife.galaxy_web`。打开 [Galaxy 聊天页](http://127.0.0.1:18082/)，不用向浏览器提供密钥。已启动时直接打开即可。

新标签页默认携带最近 2 轮完整问答，历史最多 1,200 个字符。点击输入框下的设置可以只发当前消息或选择最近 1、2、4、6 轮。默认温度为 0，回复上限为 128 个 token。回复下显示模型实际接收和生成的 token 数。对话分支使用简短系统提示。查询上文时可以另带最多 12 条用户发言片段。中断的回复不进入下一次上下文。聊天内容保存在当前标签页的 sessionStorage，点击“新对话”清空当前对话，保留本机经历、习惯和个人技能。

`galaxy_web` 只绑定本机 18082，使用 FastAPI、HTTPX、Uvicorn 连接 18081 的本地接口。页面不加载远程资源。网页服务还会载入独立规划、日常对话及按需使用的戏剧角色权重。首次运行请先按[网页说明](WEB_LIFE.md)准备文件。

## 本机聊天接口

已有四份默认适配器时，可在仓库根目录用 `python -m natlife.galaxy_api` 启动 OpenAI 兼容的文本聊天服务。需要 FastAPI、Pydantic 2 和 Uvicorn。服务在启动时加载全部分支，按请求逐条生成。仅监听本机。首次启动生成随机密钥，保存在 Git 忽略的 `natlife/adapters/local_api.key`，重启沿用。

| 客户端设置 | 值 |
|---|---|
| 类型 | OpenAI Chat Completions |
| Base URL | `http://127.0.0.1:18081/v1` |
| Model | `galaxy-v0.1` |
| API Key | 本机密钥文件里的完整一行 |

支持 `GET /v1/models` 和 `POST /v1/chat/completions`，通过 Bearer 密钥鉴权。支持普通与流式文本回复。客户端应把多轮历史放入每次请求的 messages。接口不保存聊天记录，不触发个人训练。命令行的任务调度和反馈指令请在命令行入口使用。

## 使用

直接聊天可保留最近对话。用 `/remember 项目名 事实文本` 录入片状记忆，同名再次录入替换旧来源。聊天记忆只在当前会话有效。上下文验收使用脚本提供的结构化事实，不能证明自由对话能自动提取任意事实。

`/task 任务描述` 交给调度器。Adhara 隐状态和词嵌入上的小型分类头从示例拟合，选择思考、执行、并行或停止。分类头会结合完成状态和工作器返回的观察重新决策。两个模型副本独立产生建议与本地草稿，任一路先完成即可再次调度。默认不向外部系统执行操作。连续模式可以一直运行，输入 `/stop` 中止，已开始的短生成会先收尾。`/ideas` 查看空闲联想，默认等待 60 秒，最多保留 16 条。任务后交替回顾最近任务和随机联想。它们不会作为事实或训练标签写回。联想和情感是可观察的生成行为，无法据此推断主观体验。

`/practice 问题` 在个人练习分支执行，随后用 `/fix 正确答案` 或 `/ok` 提供核验。每个目录限一个进程写入。积累 16 个不同错误后，空闲期自动抽留四分之一做验证，候选秩每轮加 4，默认最多 40。留出准确率至少 75%、严格改善、之前通过项不退步且至少一条对照原先答对，才进入 10% 灰度。确认正确后扩大到 50%，4 条不同新反馈通过后转正。失败回滚。无反馈时不会凭自己的想象学习。普通聊天中路由到短任务的回答也接受反馈，使用同一份个人权重。未核验的聊天、情绪和项目资料不会自动进入训练。训练样本和反馈以本机明文保存，使用 `--profile` 隔离不同技能。

[派单实验](natlife/results/experience_skills36.json) 从 skills36 出发，扩至秩 40，32 条真实错误由模拟工作室的确定规则校正，24 条训练、8 条留出，4 条灰度后重载，在另外 8 个新作品名上从 0/8 到 8/8。三条通用对照仍通过两条，算术题更新前后都答错。实验只证明同一任务内对新实体迁移，尚无跨领域持续提升证据。

## 验证

[验收说明](GALAXY_VALIDATION.md) 列出门槛与错题。完整复核还需要原 v0.1 的本地对照权重。结果文件记录本机路径与散列，换目录、重训或跨机器时应重新跑各套评测。每次经验实验会在隔离的 lab 目录中训练新候选，验证器还会检查该候选及其训练数据。先保存想要保留的同名评测记录。

```powershell
$env:FUSION_TEST_FROZEN='1'
python -m pytest tests -q
python -m natlife.context_matrix galaxy24 --adapter natlife/adapters/galaxy24.pt --threads 3
python -m natlife.transfer_eval galaxy24 --adapter natlife/adapters/galaxy24.pt
python -m natlife.autonomy_eval natlife/adapters/galaxy24.pt
python -m natlife.experience_eval natlife/adapters/skills36.pt --threads 2
python -m natlife.field_eval skills36 natlife/adapters/skills36.pt
python -m natlife.field_eval skills36 natlife/adapters/skills36.pt --paired
python -m natlife.field_eval v0.1 natlife/adapters/adhara_galaxy_v0.1_lora.pt --paired
python -m natlife.role_eval natlife/adapters/social_balanced.pt --baseline
python -m natlife.role_eval natlife/adapters/roles36.pt
python -m natlife.profile_eval natlife/adapters/roles32.pt
python -m natlife.profile_eval natlife/adapters/roles36.pt
python -m natlife.release_eval role_upgrade --threads 4
```

RX 5500 XT 的 DirectML 验证使用独立依赖目录，避免替换系统 PyTorch。原生 flip 在非连续五维张量上崩溃，GPU 验证使用等价有符号置换矩阵。对照 CPU 首步 logits 和整段贪心 token。这里测数值一致性，回答正确性另看能力题。

```powershell
python -m pip install --target .tools/torch241 --no-deps torch==2.4.1 torchvision==0.19.1 torch-directml==0.2.5.dev240914
$previous = $env:PYTHONPATH
$env:PYTHONPATH = "$PWD/.tools/torch241"
foreach ($v in "galaxy24","social_balanced","skills36","roles36") {
  python -m natlife.gpu_check "natlife/adapters/$v.pt" --limit 24
}
$env:PYTHONPATH = $previous
python -m natlife.verify_release role_upgrade
```

GPU 对照教师通过 llama.cpp Vulkan 在回环地址运行。三个对照结果是 [星桥](natlife/results/context_eval_vulkan.json)、[云桥](natlife/results/context_eval_v2_vulkan.json) 和 [人格](natlife/results/persona_eval_vulkan.json)。LoRA 训练、批量任务评测与默认聊天使用 CPU。
