# N1 中文阅读和多跳回忆

## 读者能答出什么

读入时把每轮写成位置向量、可复制的短片段、显著度和轮号。旧消息只保留较重要的起点。问题经过同一个编码器，关系注意力和近期权重用于定位回答。两段消息可产生相同文字，评测同时核对原始轮号。当前复制头每段最多 12 个模型符号，最多两段。会话目前保留 128 条记录、最近 6 条的全部候选起点，更早的每条 8 个起点，32 天过期。这里有可解码的局部文字，不能据此声称纯概念就已替代原文。

| 测试 | [原版 n1_cues](natlife/results/reading_n1_cues.json) | [n1_reading](natlife/results/reading_n1_reading.json) |
|---|---:|---:|
| 中文阅读，答案逐字匹配任一标注 | 47/2,367 | 401/2,367 |
| 同时命中首个可用标注所在片段 | 39/2,367 | 383/2,367 |
| 符合在线置信阈值的回答中逐字正确 | 32/555 | 285/771 |
| 先后次序，未见人名、物品和问法 | 0/640 | 378/640 |
| 原有合成事实任务 | [1,709/2,350](natlife/results/eval_n1_cues.json) | [1,763/2,350](natlife/results/eval_n1_reading.json) |
| 社交事实任务 | 1,571/2,048 | 1,558/2,048 |
| 独立对话，短答案与出处都正确 | [7/45](natlife/results/grounding_n1_cues.json) | [8/45](natlife/results/grounding_n1_reading.json) |
| 独立对话，缺失证据时无答案 | 5/9 | 5/9 |

实际网页仍须测输入分流、情绪、发言和修订。读头独测不等于完整聊天能力。[手写测试](natlife/grounding_probes.py)共 54 组，训练路径不读取它们。多跳题要求跨事件，部分需要三个来源。现有中间线索头最多指出一个候选轮次，无法完整解释三来源题。移除证据有时会错答，应结合缺失题和置信分数判断。

先后次序题从同一个人几次不同时点的选择中找最初或最后一次。停用概念条件、逐字联系、行间关联、短效专注、动态专家配比分别得 38、97、376、164、423 分，分母均为 640。动态配比在这批题上还不及平均。连续插入 80 轮干扰后，40 道更正任务仅剩 3 道正确，33 道可答的关联任务全部失败。不能据此推断已解决长时回忆。

[DirectML 对照](natlife/results/gpu_n1_reading.json)使用 Radeon RX 5500 XT。批大小为 1、4、8、16、32，共 61 组，在相同输入下比较类型、位置和长度。模型训练在 CPU 完成。

## 数据出处和处理

使用 Cui 等人的 [CMRC 2018 官方仓库](https://github.com/ymcui/cmrc2018) 和 [论文](https://aclanthology.org/D19-1600/)，数据许可见 [CC BY-SA 4.0 原文](https://github.com/ymcui/cmrc2018/blob/master/LICENCE)。下载原文件保留许可，代码仓库不发布原始数据、处理后的语料或训练权重。此数据的许可独立于本仓库的代码许可。

按标点和长度切段，切分位置不看答案。训练集 10,142 题中 5,131 题满足位置、问长和复制跨度约束。训练随机选取含证据的局部窗口，部分样本去掉证据练习澄清。开发集 3,219 题中有 2,367 题可用。排除与训练重叠的文章和题号后，推理读完整篇，不知道答案所在段落。题面和答案保持原文，不做简繁转换或标点归一化。这是受限子集上的诊断，不能和官方榜单直接比较。

## 复现

在项目根目录运行。需有 N1 先前训练的 n1_cues 权重及其训练记录。文件 SHA-256 在 [reading_data.py](natlife/reading_data.py) 中核对。

```powershell
$dest = 'natlife/adapters/corpora/cmrc2018'
New-Item -ItemType Directory -Force -Path $dest
$origin = 'https://raw.githubusercontent.com/ymcui/cmrc2018/master'
Invoke-WebRequest "$origin/LICENCE" -OutFile "$dest/LICENCE"
foreach ($split in 'train','dev') {
    $name = "cmrc2018_$split.json"
    Invoke-WebRequest "$origin/squad-style-data/$name" -OutFile "$dest/$name"
}
python -m natlife.fact_train --name n1_reading --steps 42000 --batch-size 20 --threads 3
python -m natlife.fact_audit --name n1_reading
python -m natlife.reading_audit n1_reading
python -m natlife.reading_audit n1_reading --blind
$env:PYTHONPATH="$PWD/.tools/torch241"
python -m natlife.fact_audit --name n1_reading --gpu
```

[训练记录](natlife/results/train_n1_reading.json)保存父权重哈希和进度。另设同数据的两组训练，均从 n1_cues 开始。n1_paths 只增加线索任务，n1_trails 还学习用一条记录中的中间词检索其他记录。可用 `python -m natlife.fact_train --name n1_trails --steps 56000 --batch-size 18 --threads 2` 训练，替换名称即可训练对照。训练与评测请分开用 CPU 环境和上面的 DirectML 环境。
