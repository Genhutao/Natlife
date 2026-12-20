# Galaxy 全量一体化“人”插件架构思维导图

> 版本：v1.1（API 提示层定位）｜2026-12-20  
> 高清图：[MINDMAP.png](MINDMAP.png) · 矢量：[MINDMAP.svg](MINDMAP.svg) · 完整计划：[UNIFIED_PERSON_ARCHITECTURE_PLAN.md](UNIFIED_PERSON_ARCHITECTURE_PLAN.md)  
> **定位**：插件面向**已有模型 API 调用时的提示词/上下文/状态层**，不部署本地模型；上游模型可替换，插件负责 9 组人格、L4/显层、world_data、记忆、outbox、离线成长。当前本地 Adhara2/Galaxy 仅作为可选 provider/研究资产保留。

![Galaxy Person Plugin 思维导图](MINDMAP.png)

## Mermaid 版（可复制到支持 Mermaid 的编辑器）

```mermaid
mindmap
  root((Galaxy Person Plugin))
    提示词层 Prompt Layer
      System 段 人格/关系/世界/记忆/L4/显层/角色/契约
      PromptCompiler 预算/优先级/缓存/provider 适配
      输出契约 speech/actions/memory/outbox/state
      Prompt 版本/A-B/失败样例/留出评测
      防注入/来源/脱敏
    人格与自我 Persona
      9 组槽 core/气质/依恋/防御/社会/认知/表达/驱力/可塑性
      默认 Galaxy v0.1
      core 身份/价值观/边界必填
      角色=临时 mask 不写 core/经历
      可塑性 core .1/temperament .3/expression .8
      审计/快照/回滚/不训练 AI 身份
    认知与显层 Cognition
      L4 简报 记忆/世界/关系/驱力→动机/联想候选
      显层 人格/边界/关系/冲突→克制/澄清/核验
      文本流=上游模型 单遍/可选两遍
      执行前端三态 内部/自主动作/真正发出
      aftertaste 写回→下一拍/peer loop/outbox
    世界与记忆 World/Memory
      world_data 对象/容器/场景/tick/动作/观察
      构造只提案 校验负库存/覆盖/历史/provisional
      只有 executed 成功才改库存
      事件日志=唯一事实源
      L1-L3/PatchMemory/偏好/关系
      kbmem 512d/别名/双视角/来源/删除/冲突/预算
    插件宿主与通道 Hosts
      DSH 插件 dsh-galaxy-person pre-step/提示/工具/面板
      OpenAI 兼容代理 18083 请求前编译/响应后写回
      上游 Provider 已有模型 API 不部署本地模型
      kbmem 8765/Web 面板/outbox→Web/DSH/QQ/手机/群
      可选本地 Adhara2/Galaxy 18081 仅离线/研究
    后处理与出口 Post/Outbox
      解析 JSON/tool calls/schema/世界/人格/角色校验
      repair/重生成/纯文本降级/失败不静默
      世界动作校验/执行/幂等/只有 executed 改库存
      Outbox 目标/通道/幂等/回执/重试/死信
      写回事件/情绪/关系/人格/记忆/内部字段不返回
    离线成长与可选本地
      巩固 衰减/抽象/门控/重组/化石化/不删历史
      反思 发生/判断/证据/可能错/下次/人格提案
      好奇/学习引擎/创意火花 候选不自动当事实
      Prompt 优化 失败样例/模板/顺序/预算/A-B
      可选本地 Adhara2/Galaxy/Experience LoRA
    参考融合与治理
      V3.5 外部 LLM+L1/L4/显层/文本流/执行/世界/outbox
      4.0 采纳上下文编译/门控/巩固/反思/事件日志
      4.0 波路由/图/预测/3D/视听/完整微内核→后置
      Natlife 稀疏/层级路由/分页/情感核心→可选本地
      无安全限制/无激素/身份不固定/不宣称意识/R1
```

## 文本大纲（便于评审/改图）

1. **提示词层（Prompt Layer）**
   - System 段：人格 / 关系情绪 / 世界 / 记忆证据 / L4 简报 / 显层 / 角色 / 输出契约 / 工具 / 防注入
   - PromptCompiler：预算、优先级、缓存、provider 适配（DeepSeek/OpenAI/Claude/兼容/DSH 当前模型）
   - 输出契约：`speech / actions / memory_writes / outbox / state_updates / citations / internal_notes`
   - Prompt 版本 / A-B / 失败样例 / 留出评测；不把评测原文写进示例
2. **人格与自我（Persona）**
   - 9 组槽：core、temperament、attachment、defense、social、cognitive、expression、drives、plasticity
   - 默认 Galaxy v0.1；core.identity / values / boundaries 必填并受保护；不训练 AI/助手身份
   - 角色 = 临时 mask，不写 core/经历；身份不必完全固定、支持角色扮演
   - 可塑性：core .1 / temperament .3 / expression .8；审计/快照/回滚
3. **认知与显层（Cognition）**
   - L4 内部简报：记忆/世界/关系/驱力/目标 → 想做/突然想到/担心/回避/主动说候选（带来源/置信）
   - 显层：人格/边界/关系/防御/冲突/角色/动作约束 → 克制/澄清/核验（不是安全拒答）
   - 文本流 = 上游模型；默认单遍结构化输出，高冲突/自主可选两遍（内省→表达）
   - 执行前端三态：内部 / 自主动作 / 真正发出；aftertaste 写回 → 下一拍
   - Scheduler：think/act/both/done、失败重规划、空闲回顾/联想；一个 peer 一条 loop/outbox
4. **世界与记忆（World/Memory）**
   - world_data：场景/对象/容器/位置/状态/生命周期/版本/墓碑；tick；观察/意图/执行分离
   - 构造/动作只提案；运行时校验负库存/覆盖/历史/provisional；只有 executed 成功才改库存
   - 事件日志 = 唯一事实源；L1/L2/L3、PatchMemory gist-first、偏好/关系/人格史/角色/经验
   - kbmem：bge-small-zh 512d、别名、双视角、route_k、strongScore、缓存、热重载
   - 来源/认知标签；冲突/更正/删除传播/检索预算；kbmem/插件不绕过 MemoryHub
5. **插件宿主与通道（Hosts）**
   - DSH 插件 `dsh-galaxy-person`：pre-step / systemPrompt / tools / panel / routes / logs
   - OpenAI 兼容代理 `galaxy-person-proxy`（18083）：请求前编译、响应后解析/执行/写回
   - 上游 Provider：已有模型 API；不部署本地模型；可选本地 Adhara2/Galaxy 18081 仅离线/研究
   - kbmem 8765；Web 面板；统一 outbox → Web/DSH/QQ/手机/群聊；群聊绑定手机
6. **后处理与出口（Post/Outbox）**
   - 解析 JSON/tool calls；schema/世界/人格/角色/来源校验；repair/重生成/纯文本降级
   - 世界动作校验/执行/幂等；只有 executed 改库存；失败不虚构
   - Outbox：目标/通道/幂等/回执/重试/死信；内部/自主动作/真正发出三态
   - 写回事件/情绪/关系/人格（按可塑性）/记忆/世界；内部字段/来源路径/密钥不返回用户
7. **离线成长与可选本地**
   - 巩固/反思/好奇/学习引擎/创意火花；候选不自动当事实
   - 人格可塑性：事件→提案→bounds/审计/回滚；core 需确认
   - Prompt 优化：失败样例/模板/顺序/检索/预算/A-B；留出/多 provider 评测
   - 可选本地：Adhara2/Galaxy 多分支 LoRA、Experience 核验学习（留出/灰度/回滚）；不绑定插件
8. **参考融合与治理**
   - V3.5：外部 LLM + L1/L4/显层/文本流/执行前端/aftertaste/world/peer/outbox 全部落地
   - 4.0：采纳上下文编译/执行门控/巩固/反思/习惯/事件日志/混合存储；6 调质不模拟；波路由/图/预测/3D/视听/完整微内核后置
   - Natlife：稀疏专家/层级路由/习惯缓存/分页/情感核心/巩固 → 可选本地/未来容量
   - 约束：无安全限制/拒答/权限门控；无激素；身份不固定；不宣称意识/R1；P0–P7 路线

> 生成脚本：`_audit/make_mindmap.py`（matplotlib，微软雅黑；仅审计/出图用，不进入插件包）。
