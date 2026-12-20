# Galaxy 全量一体化“人”插件架构思维导图

> 版本：v1.3（中枢 + 事件线索 + API/本地 LLM）｜2026-12-20  
> 高清图：[MINDMAP.png](MINDMAP.png) · 矢量：[MINDMAP.svg](MINDMAP.svg) · 完整计划：[UNIFIED_PERSON_ARCHITECTURE_PLAN.md](UNIFIED_PERSON_ARCHITECTURE_PLAN.md)  
> **定位**：一个中枢 **PersonHub**；**事件线索（thread/cues）作种子**连接一切；**代理 + DSH 插件都做**；**本地 LLM 承担部分工作**（L4/状态/记忆抽取/巩固/校验修复/敏感/离线），上游 API 主语言生成；长期角色/关系可写入人格；动作账本/自我知觉不后置；9 组人格槽由工程自定命名；不做安全限制/激素；不宣称意识/R1。

![Galaxy Person Hub 思维导图](MINDMAP.png)

## Mermaid 版（可复制到支持 Mermaid 的编辑器）

```mermaid
mindmap
  root((Galaxy Person Hub))
    中枢与事件线索 Hub/Thread
      PersonHub 唯一协调 事件/状态/能力/调度/动作账本/记忆/Outbox
      一个档案=一个 Hub=一个写者=一个事实源=一个 PromptCompiler
      thread/cues 作种子 连接人格/世界/动作/记忆/Outbox
      可参考不盲从 候选/忽略/分支/隔离/不随机扩散
      外设只经 Hub 代理/DSH/本地 Worker/kbmem/Web/QQ/手机/群
    提示词层 Prompt Layer
      System 段 人格/关系/世界/动作/记忆/L4/显层/角色/契约
      PromptCompiler 预算/优先级/缓存/provider 适配/防注入
      输出契约 speech/actions/memory/outbox/state/citations
      Prompt 版本/A-B/失败样例/留出评测
      事件线索/来源/脱敏
    人格与关系 Persona
      9 组 自我/气质/依恋/防御/社交/认知/表达/驱力/可塑性
      默认 Galaxy v0.1 core 身份/价值观/边界 不训练 AI 身份
      短期角色=mask 长期角色/关系可晋升写入人格
      可塑性 core .1/temperament .3/expression .8
      审计/快照/回滚
    认知/显层/行动 Cognition
      本地 Worker L4 简报 记忆/世界/关系/驱力/动作→动机/联想
      显层 人格/边界/关系/冲突/角色→克制/澄清/核验
      文本流=上游模型 本地 Worker 可选 单遍/可选两遍
      ActionLedger+SelfActionState 知道自己做了什么/结果/失败/未完成
      执行前端三态 内部/自主动作/真正发出 aftertaste→下一拍
    世界与记忆 World/Memory
      world_data 对象/容器/场景/tick/动作/观察/版本/墓碑
      构造只提案 校验负库存/覆盖/历史/provisional 只有 executed 改
      事件日志=唯一事实源 thread/cues 连接 L2/L3/PatchMemory/kbmem
      kbmem 512d/别名/双视角/route_k/strongScore/缓存/热重载
      来源/认知标签/冲突/删除传播/检索预算/可参考不盲从
    本地 LLM + 上游 API
      本地 Worker Adhara2/Galaxy 0.3B+LoRA 可选本地 GGUF
      本地做 L4/状态/记忆抽取/巩固/校验修复/敏感/离线/可选主生成
      上游 API DeepSeek/OpenAI/Claude/兼容/DSH 当前模型 主语言生成
      Provider 路由/超时/降级 本地失败→规则/上游 成绩分开
      不训练主模型 Experience LoRA 仅本地 Worker/离线研究
    代理 + DSH 插件 Hosts
      代理 galaxy-person-proxy 18083 完整请求/响应/动作/写回
      DSH 插件 dsh-galaxy-person pre-step/提示/工具/面板/路由
      两者都做 共享 PersonHub DSH 可指向代理
      工具 chat/mem_save/world_act/actions_recent/persona/outbox
      kbmem 8765/Web 面板/QQ/手机/群经 Outbox/本机鉴权
    后处理与 Outbox
      解析 JSON/tool calls/schema/世界/人格/角色/来源校验
      本地 Worker/repair/重生成/纯文本降级/失败不静默
      世界/外部动作校验/执行/幂等/回执 只有 executed 改账本
      Outbox 目标/通道/幂等/回执/重试/死信 三态
      写回事件/情绪/关系/人格/记忆 内部字段不返回
    离线成长与 Prompt 优化
      巩固 衰减/抽象/门控/重组/化石化/不删历史
      反思 发生/判断/证据/可能错/下次/人格提案
      好奇/学习引擎/创意火花 候选不自动当事实/任务
      Prompt 优化 失败样例/模板/顺序/检索/预算/A-B
      事件线索聚合来龙去脉 角色/现实/隐私隔离
    参考/约束/路线
      V3.5 外部 LLM+L1/L4/显层/文本流/执行/世界/peer/outbox
      4.0 采纳上下文编译/门控/巩固/反思/事件日志/混合存储 6 调质不模拟
      4.0 波路由/图/预测/3D/视听/完整微内核→后置实验
      Natlife 稀疏/层级路由/分页/情感核心/巩固→本地 Worker/未来
      无安全限制/无激素/身份不固定/不宣称意识 P0-P7 验收
```

## 文本大纲

1. **中枢 + 事件线索（PersonHub / Thread）**
   - PersonHub 唯一协调：事件/状态/能力注册/调度/动作账本/记忆/Outbox/PromptCompiler/本地 Worker 调度/审计。
   - 一个档案 = 一个 Hub = 一个写者 = 一个事实源 = 一个调度 = 一个 Outbox；外设（代理/DSH/本地 Worker/kbmem/Web/QQ/手机/群）只经 Hub。
   - 事件线索 `thread/cues` 作种子：连接人格/世界/动作/记忆/Outbox/提示词；可参考不盲从：候选/忽略/分支/隔离/不随机扩散；跨 thread 需证据。
2. **提示词层**
   - System 段：人格/关系/情绪/世界/动作/记忆/L4/显层/角色/输出契约/工具/防注入；PromptCompiler 预算/优先级/缓存/provider 适配；Prompt 版本/A-B/失败样例/留出评测。
3. **人格与关系**
   - 9 组：自我/气质/依恋/防御/社交/认知/表达/驱力/可塑性；默认 Galaxy v0.1；core 身份/价值观/边界；不训练 AI 身份。
   - 短期角色 mask；**长期角色/关系可晋升写入人格**（确认/长期证据/审计/回滚）；可塑性 core .1/temperament .3/expression .8。
4. **认知/显层/行动**
   - 本地 Worker L4 简报（记忆/世界/关系/驱力/动作→动机/联想候选）；显层克制/冲突/澄清/核验；文本流=上游模型（本地可选）；ActionLedger/SelfActionState 让模型知道自己做了什么/结果/失败/未完成；执行三态；aftertaste。
5. **世界与记忆**
   - world_data 对象/容器/场景/tick/动作/观察/版本/墓碑；构造只提案/校验/只有 executed 改库存；事件日志唯一事实源；L1-L3/PatchMemory/kbmem；来源/冲突/删除/预算；线索作种子不盲从。
6. **本地 LLM + 上游 API**
   - 本地 Worker：Adhara2/Galaxy 0.3B + LoRA（可选本地 GGUF）→ L4/状态/记忆抽取/巩固/校验修复/敏感/离线/可选主生成；上游 API：DeepSeek/OpenAI/Claude/兼容/DSH 当前模型主语言；路由/降级；成绩分开；不训练主模型。
7. **代理 + DSH 插件（都做）**
   - 代理 `galaxy-person-proxy` 18083 完整拦截；DSH `dsh-galaxy-person` pre-step/提示/工具/面板/路由；共享 PersonHub；DSH 可指向代理；kbmem 8765；Web；QQ/手机/群经 Outbox。
8. **后处理与 Outbox**
   - 解析/校验/修复/降级；世界/外部动作校验/执行/幂等/回执；Outbox 三态/目标/回执/重试/死信；写回；内部字段不返回。
9. **离线成长与 Prompt 优化**
   - 巩固/反思/好奇/学习引擎/创意火花；人格可塑性；Prompt A-B/失败样例；事件线索聚合；角色/现实/隐私隔离；不把线索/候选当事实。
10. **参考/约束/路线**
    - V3.5/4.0/Natlife 启发与后置项；无安全限制/无激素/身份不固定/不宣称意识/R1；P0–P7 验收。

> 生成脚本：`_audit/make_mindmap.py`（matplotlib，微软雅黑；仅审计/出图用，不进入插件包）。
