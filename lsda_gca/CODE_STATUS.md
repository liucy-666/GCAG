# 2026-11-12 版本记录

本文记录组级门槛接入时的历史状态。当前入口、内容保护配置与验证方式见[当前实现](README.md)及[运行与复现](../docs/reproduction.md)。

日期：2026-11-12。方法版本：`llm-semantic-sam-v4-group75`。

已按用户要求接入固定的draft组级75%门槛。达到75%（含）的组保持；低于75%的组必须进入LLM修复计划。低分组内部不恢复旧内容保护。区域轨迹复用和最终择优继续保留。

## 唯一执行路径

`campaign.run_campaign`是方法装配入口，单场景及批量包装层共用。

全知识draft/轨迹/注意力 → VLM逐题评分 → draft组级75%判断 →
低分组的SAM与注意力反馈 → LLM选择条目和保留率 →
Embedding抽取缩短 → 低分组区域更新/其他区域父轨迹复用 →
VLM复评 → 固定规则择优。

所有组达到门槛时直接保留draft。存在低分组时，不再接受LLM自主skip。
无效计划最多请求3次，逐次记录；仍无效则明确报planning_failed。
SAM或压缩执行受阻与门槛跳过分别记录；任何低分组未获可执行动作覆盖时，不生成部分修复图。

## 组级门槛与内容保护

- 分母是该组必需题数，分子是通过数；依赖阻塞和uncertain均计为未通过。
- 跨组问题计入各参与组；高分参与组不会因关联动作被激活。
- 高分组不进入可编辑源候选，其区域继续复用父轨迹。
- 低分组可压缩自身、邻居、首条定义或属性，跨低分组动作激活源和目标。
- 身份锚点、核心事实、文化名称、数字、语法和已通过属性保护均保持删除。
- min_keep是LLM逐条选择的词数保留率。候选给出n_words/max_keep，不进行静默比例钳制。
- 最终选择规则保持：全部要求与结构通过优先，再比必需题均值，平局留draft。

## 本次验证

离线检查脚本：`../ccfa-workfiles/code-audit/verify_group75.py`。
记录：`../ccfa-workfiles/code-audit/group75-tests.log`，15项全部通过。

覆盖75%精确边界、全高分时不调用SAM/规划器/Embedding、混合组的候选和更新限制、
跨组关系不激活高分参与者、LLM skip重试及报错、低分组覆盖检查、SAM缺失阻塞、
部分压缩拒绝不生成、强制修复后仍可按平局退回draft，以及实际张量回放的缓存一致性。

外部SAM、LLM、Embedding、扩散生成在流程检查中使用明确标识的测试替身。
张量回放使用真实CPU Torch计算。这些检查验证工程契约，不作为生成质量证据。
本次没有调用在线模型、加载真实模型或运行GPU图片实验。先前版本的tests.log是历史记录，不代表本版本回归结果。

## 输出与部署

`group_gate.json`及`summary.group_gate`保留逐组passed/required/rate/decision。
`summary.execution`记录required_repair_groups、unfulfilled_groups、动作数及修复生成/采用情况。
outcome区分group_threshold_skip、execution_blocked、edit_batch_rejected、repair_adopted与repair_not_adopted。
规划失败保存planner.json及campaign的error.json；不把异常记成正常skip。

下一次运行使用完整新版代码、新进程和新输出目录；旧结果身份不能续跑混入新版。
历史图像和评分没有改写。

各组共享整图latent。缓存latent一致性不等于VAE解码后每个像素不变。
低分组内部已正确内容仍可能随修复变化；最终择优衡量完整题集。
