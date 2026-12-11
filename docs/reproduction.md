# 运行与复现

## 论文设置

| 项目 | 论文口径 |
|:--|:--|
| 主表 | 537 个匹配场景，9 种方法 |
| 生成模型 | 预训练 SD3.5-Large，1024 × 1024，28 步，guidance 4.5，最大序列长度 512 |
| 随机种子 | 主实验与组件实验用 201。知识添加诊断用 1 |
| 组件实验 | 100 个匹配场景，从第 14 步分支 |
| 离线评价 | GLM-5.3-flash 与 DeepSeek-flash 逐场交叉评价，结合人工复核后对场景取平均 |

论文使用确定性策略筛选并删除同组邻居的完整条目，按题保护参与者，按条目数执行保留底线。当前仓库的 `lsda_gca` 入口执行 `llm-semantic-sam-v4-group75`，由 LLM 选择条目与词数保留率，再用预训练 Embedding 抽取部分原词。历史组件实验包中有独立的整条删除实现，所给材料尚缺少完整整条删除主流程与 537 场主表运行的版本绑定。以下生成命令用于运行当前实现。论文数字见[结果文档](results.md)，测试输入见[数据集说明](../benchmark/README.md)。

## 目录和依赖

| 位置 | 职责 |
|:--|:--|
| `lsda_gca/schema.py`、`core.py` | 校验结构化场景，编译全局和分组提示词，处理题目依赖与评分 |
| `campaign.py`、`batch_runner.py` | 装配运行策略，调度基线、生成、返修和结果落盘 |
| `review.py`、`observations.py`、`segmentation.py` | VLM 反馈、区域注意力统计、Grounding DINO 与 SAM 掩码 |
| `llm_policy.py`、`protection.py`、`semantic.py` | 当前入口的候选保护、LLM 动作校验与词级语义压缩 |
| `trajectory_backend.py`、`flux_backend.py`、`replay.py` | SD3.5 / FLUX 推理、轨迹缓存与按组写回 |
| `offline_eval/` | 独立读取图像清单和检查表，执行判题、评分、筛选与汇总 |
| `tools/`、`ext_baselines/` | 单批控制、历史清单运行与导出、辅助复评、外部基线 |
| `examples/`、`benchmark/` | 可运行的结构化示例，以及论文测试集的文本输入和评分清单 |

当前实现只使用预训练模型推理。工作树包含本地实验资料，迁移包以代码、文档、示例和测试集文本为主。

## 无 GPU 检查

从仓库根目录执行。场景校验和提示词编译仅使用 Python 标准库。

```bash
python -m lsda_gca validate examples/scenes/tabletop.json
python -m lsda_gca compose examples/scenes/tabletop.json
python -m offline_eval.independence
```

以下测试需要 Pillow、NumPy，以及用于读取推理诊断信息的 CPU PyTorch。模拟运行用测试替身完成生成和评审，适合验证输入、调度和落盘。

```bash
python -m pip install pillow numpy torch
python -m unittest discover -s offline_eval/tests -v

python tools/run_control.py --config lsda_gca/config.example.json \
  --scene-dir examples/scenes --out runs/prepare --prepare-only --skip-verify

python tools/run_main.py run --workspace . --config lsda_gca/config.example.json \
  --manifest examples/manifest.json --arms baseline,full,lsda_gca \
  --out runs/smoke --dry-run
python tools/run_main.py export --workspace . --manifest examples/manifest.json \
  --arms baseline,full,lsda_gca --out runs/smoke
```

## 当前实现的 GPU 推理

1. 建议使用 Linux、Python 3.10–3.12 和适配当前驱动的 CUDA PyTorch。安装 [运行依赖](../lsda_gca/requirements-runtime.txt)。该文件记录历史 GPU 环境使用的主要库版本。
2. 复制 `config_sd3.json` 到 `config_sd3.local.json`，或按同样方式复制 FLUX 配置。从仓库根运行时，模板中的 `models/` 路径指向仓库内模型目录，也可改成绝对路径。填写扩散模型、MiniLM、SAM、Grounding DINO 的本地位置。扩散模型目录需包含 Diffusers 的 `model_index.json`。
3. 在环境变量中配置 `GENLSDA_VLM_URL`（完整 Chat Completions URL）、`GENLSDA_VLM_MODEL`、`GENLSDA_VLM_KEY`。规划器可用 `GENLSDA_PLANNER_URL` 和 `GENLSDA_PLANNER_MODEL` 单独指定。凭据由运行环境提供。

```bash
python -m lsda_gca doctor --config config_sd3.local.json
python -m lsda_gca run examples/scenes/tabletop.json \
  --config config_sd3.local.json --arms lsda_gca --out runs/tabletop \
  --allow-generation --allow-api --capture-verified
```

`doctor` 盘点依赖、CUDA、模型文件和 VLM 配置。单场景命令从配置的 `seeds` 取一个整数种子，批量命令可用 `--seed` 覆盖。随机种子约束扩散的采样噪声。记录模型版本、GPU、CUDA/PyTorch 版本和 VLM 响应，才能追溯跨机器或跨服务的差异。

批量控制入口接受 `--scene-dir`（可重复）、`--gpu`、`--shard` 和 `--shards`。有冻结参考提示词时，通过 `--prompts` 提供含 `sid`、`full_prompt` 和 `base_prompt` 的 JSONL。新场景没有参考提示词时可显式使用 `--skip-verify`。历史 541 场景入口 `tools/run_main.py manifest` 另外需要内部 ID 映射和结构化场景目录。

以新输出目录启动不同配置或代码版本。在 `<out>/<scene>/lsda_gca/` 查看 `group_gate.json`、`planner.json`、压缩与区域决策文件及 `summary.json`。中断重试相关选项见 `tools/run_control.py --help`。模拟运行和真实 GPU 运行各用独立目录。

## 对生成图像独立评分

公开检查表直接用于现有 [offline_eval](../offline_eval/README.md)，`p_id` 必须与测试集记录一致。新评估先生成图像清单。从仓库根运行以下示例，替换 `images_manifest.jsonl` 为实际图像清单。

```bash
python -m offline_eval judge --manifest images_manifest.jsonl \
  --checklist benchmark/checklist.json --out runs/judge-mock --mock
```

真实评估使用 `--model`、`--endpoint` 和相应 API 凭据。论文主表还需要两路实际评价产物和人工复核记录。替身评估可验证数据链，论文主表结果按原文提供。

## 迁移到 GitHub

发布目录可作为新 Git 仓库的初始内容。`benchmark/` 包含 537 场文本测试集。历史 325 场提示词和 541 场内部映射、服务器调度脚本、参考照片、权重及运行产物继续由原工作区管理。外部基线需要相关依赖及输入图像，可通过 `python -m ext_baselines.run_all --help` 查看参数。

发布前确定代码许可证与测试集的数据许可。首页现象图和工作流图随发布包交付。
