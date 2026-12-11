# LSDA-GCA

当前版本：`llm-semantic-sam-v4-group75`。唯一方法装配入口是`campaign.run_campaign`。
单场景 CLI 和批量驱动使用同一入口。运行方式见[运行与复现](../docs/reproduction.md)，论文方法见[项目首页](../README.md#method)。

## 执行链

全知识draft与轨迹 → VLM完整评价 → draft逐组75%门槛 →
低分组的SAM分割与区域注意力 → LLM选择条目/保留率 →
Embedding抽取压缩 → 分组区域轨迹修复 → VLM复评与最终择优。

**每个组的draft必需题通过率达到75%（含）就保持；低于75%必须修复。**
所有组均达标时直接保留draft。存在低分组时LLM不能skip，只决定压缩谁、哪条及保留率。
无效计划最多请求3次，记录每次校验；仍无效则报错。缺少SAM区域记执行受阻，不伪造区域。

高分组不提供可编辑源条目，也不会作为跨组问题的更新目标。启用内容保护时，条件不足的组会记录为执行受阻。可修复的低分组须由接受的动作覆盖。
默认 `participants+identity` 在规划阶段保护失败题的参与实体及身份条目。`none` 保留此前的候选范围。

## 实现归属

- `core.py`：逐题及逐组评分、固定75%门槛、提示词编译、动作提交、组激活。
- `llm_policy.py`及`prompts/semantic_planner.md`：视觉与注意力条件下的唯一规划路径。
- `compress.py`、`semantic.py`：真实预训练Embedding辅助的抽取式文本压缩，不是自由改写或低维向量替换prompt。
- `segmentation.py`、`masks.py`、`observations.py`：Grounding DINO提示SAM，复用持久化像素掩码；不用VLM bbox。
- `trajectory_backend.py`、`flux_backend.py`、`replay.py`：共享画布上的分组条件预测和区域写回，非活动区域复用父轨迹。
- `batch_runner.py`：贯通阈值、规划、压缩、区域执行及最终选择；`campaign.py`统一装配和错误记录。

## 保留率、区域与采用

候选给出n_words/max_keep；LLM选择`0 < min_keep <= max_keep`，确保至少删一词且结果非空。
旧的`gca.min_keep/max_keep/decision_mode`字段会报错，没有旧模式回退。
内容保护模式写入 `content_protection`，75% 门槛单独记录为 `group_gate`。

组级更新在共享latent上计算。高分组及其他非活动区域复用父轨迹的下一状态。
最终按全部要求与结构通过优先、再比必需题均值择优，平局留draft。
必须尝试修复不代表必须采用；缓存latent一致不等于所有解码像素不变。

## 运行与审计

参考根目录两个后端配置及`config.example.json`。75%是固定协议，没有平行旧路径或阈值开关。
`gca.use_attention=false`仍为同一规划路径的输入消融。`gca.protection`控制规划器内容保护：默认`participants+identity`（失败问题的参与者实体与身份/定义条目不可压缩），可设为`participants`/`identity`/`none`（`none`即此前无保护行为，用于“无身份保护”消融）。
评价器使用GENLSDA_VLM_URL/MODEL/KEY，规划器可独立配置。
Embedding、SAM和检测器默认本地加载，显式设置local_files_only=false才允许下载。

```text
python -m lsda_gca doctor --config config_sd3.json
python -m lsda_gca run <scene.json> --config <config.json> --out <fresh_run> --allow-generation --allow-api --capture-verified
```

使用新进程与新输出目录。group_gate.json记录draft逐组判断；planner.json记录规划及重试，
compression.json记录执行，decision.json记录区域决策，summary.execution区分门槛跳过、执行阻塞和修复结果。
当前验证见CODE_STATUS.md；详细执行契约见SPEC.md。
