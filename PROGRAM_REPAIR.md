# 从草稿错误学习程序修订

## 当前结论

高难题独立完成率 **0/20**，目标至少 18/20。只有一道题通过全部测试，但与教学结构重合，不能记入独立成绩。[高难报告](natlife/results/program_reason_fix1_challenge.json)记录了执行结果。通过的 89/1,373 个输入也不能折算为解题率。

[组合迁移](natlife/results/program_reason_fix1_composition.json)中，新表述通过数从草稿的 33/200 提升至 39/200。这种受控组合的进步没有转化为独立解高难题的能力。程序只在隔离的 Pyodide 中验证，有限向量不能证明算法复杂度。

## 训练与复测

将教学材料按程序关系分为三折，分别训练未见本折答案的写手，生成草稿。修订模型读取题意、草稿和已生成的程序前缀。错误位置、变量用途与类型是训练监督，不提供给解题模型。保留原有判定及重合筛查，测试执行结果不反馈给写手重试。

以下命令需要本地父模型、已授权训练材料、Chromium 和离线 Pyodide。示例为本次运行的标签，复现时请对训练和修订分别使用新的标签，按脚本参数指定草稿来源。原始草稿和可执行产物不上传。

~~~powershell
python -B -m natlife.program_shadow inner1
python -B -m natlife.program_shadow inner1 --replay
python -B -m natlife.program_repair_fit fix1
python -B -m natlife.program_repair_run fix1
python -B -m pytest -q -p no:cacheprovider tests/test_program_shadow.py tests/test_program_repair.py tests/test_program_usage_signatures.py
~~~

下一步优先在独立开发材料上检查变量作用域、状态转移和缺失的算法操作，再按原判定封存、执行和审计。保留未通过的实验记录，不把高难测试题当成课程。
