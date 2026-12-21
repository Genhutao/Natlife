# Galaxy N1 倾听后的发言权

## 目的与边界

原模型会在“等我发完再回”后暂存一个回答。用户如果只允许恢复发言，应接着答暂存的问题。如果用户已经提出新的具体请求，应该先回答新请求。这个实验只更新原有发言权模型的感知编码器，复用原有 GRU 和对话状态。它没有修改个人概念权重，没有新增在线关键词路由，也没有给生成模型填充参考答案。

新课程让相同的请求分别出现在当前要求、未来条件、转述、撤回和改变主意中，混入日常对话和旧课程。监督标签是发言信号。GRU 根据先前的等待与暂存状态区分直接放行、恢复和继续等待。模型权重保留在本机。

## 复测

在本机已有 `n1_participation` 和所需对话权重时执行以下命令。训练脚本拒绝覆盖已有权重。

```powershell
python -B -m natlife.resumption_train
python -B -m natlife.resumption_audit --name n1_participation
python -B -m natlife.resumption_audit --name n1_resumption
python -B -m pytest -q tests/test_resumption_model.py
```

网页使用 [N1 跨日实验](N1_RETENTION.md) 所列配置，发言权选项为 `--floor-name n1_resumption`。在指定端口运行 `python -B -m natlife.resumption_browser --port 18157` 可核对网页显示和 WebSocket 事件。每组使用独立页面并禁用日志和个人记忆。

## 如何读结果

[原版测试](natlife/results/resumption_audit_n1_participation.json) 把 58 条话语各接在 3 段已进入等待的历史之后。174 次判断共用话语与语境，不能当作独立样本。前缀也必须遵守等待。原版在 48 次新请求中有 6 次释放了发言权，33 次继续沉默，9 次恢复了旧答案。只放行时 24/36 正确，转述 27/30，未来要求和撤回各 30/30。

[新模型测试](natlife/results/resumption_audit_n1_resumption.json)中，48 次新请求有 39 次正确放行，9 次继续等待，0 次重播旧答。只放行时 27/36，转述和未来条件均为 27/30，撤回 30/30。角色测试里，送礼陈述曾被识别为限制发言，导致下一轮没有待取消的计划。此版作为候选保存。

单独记录了 8 组完整模型对话和 2 组已知问题。允许当前回答不代表最后的措辞、情绪归属或建议内容正确。暂存的旧回答只有一个位置，这套实验无法证明多任务排序和开放语义已经解决。
