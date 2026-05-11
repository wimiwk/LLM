# 面向大语言模型遗忘的核集选择实验系统

本项目基于 TOFU（Task-Oriented Forgetting Benchmark）和大语言模型遗忘训练流程，构建了一套用于研究 **LLM 遗忘中的核集效应（coreset effect）** 与 **核集选择方法** 的实验系统。系统支持从数据读取、核集索引生成、遗忘训练、自动评测到结果汇总的完整流程，可用于复现随机核集效应，并比较多种核集选择策略在遗忘效果与模型效用之间的权衡。

当前系统重点支持以下研究目标：

1. 在 TOFU 基准上复现随机核集效应；
2. 支持不同 forget split（如 `forget01`、`forget05`、`forget10`）与不同比例 coreset 的对比实验；
3. 实现并比较多种核集选择方法，包括随机采样、Embedding-KCenter、Embedding+LLM 重排序、Pure LLM 语义筛选以及 Embedding+LLM Fusion；
4. 自动汇总多组 `all_unlearning_results.csv`，生成可用于论文分析的对比表。

---

## 1. 系统整体流程

系统整体分为四个阶段：

```text
TOFU 数据集
   ↓
核集生成 create_tofu_coreset.py
   ↓
遗忘训练 forget.py / 训练脚本
   ↓
评测 eval.py
   ↓
结果汇总 scripts/tofu/compare_tofu_results.py
```

各阶段说明如下：

- **核集生成阶段**：从指定 forget split 中选择样本，输出 JSON 索引文件或 synthetic JSONL 文件；
- **遗忘训练阶段**：根据完整遗忘集或 coreset 子集执行 NPO+GD 等遗忘训练；
- **模型评测阶段**：评估遗忘效果、模型效用和 retain 性能；
- **结果汇总阶段**：递归收集实验目录下的 `all_unlearning_results.csv`，生成统一对比表。

---

## 2. 环境配置

建议使用 Python 3.10 和 CUDA 环境。可参考 TOFU / Closer Look LLM Unlearning 相关环境配置。

```bash
conda create -n tofu python=3.10
conda activate tofu
conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

实验中常用依赖包括：

- `torch`
- `transformers`
- `datasets`
- `hydra-core`
- `pandas`
- `scikit-learn`
- `numpy`

---

## 3. 数据目录

默认配置文件 [config/phi1-5_tofu.yaml](config/phi1-5_tofu.yaml) 中的数据路径为：

```yaml
data_path: data/tofu
```

TOFU 数据目录通常需要包含如下文件：

```text
data/tofu/
├── forget01.json
├── forget01_perturbed.json
├── forget05.json
├── forget05_perturbed.json
├── forget10.json
├── forget10_perturbed.json
├── retain90.json
├── retain95.json
├── retain99.json
└── full.json
```

其中：

- `forget01`、`forget05`、`forget10` 表示不同规模的遗忘集；
- `retain99`、`retain95`、`retain90` 为对应保留集；
- `*_perturbed.json` 用于遗忘评测；
- `full.json` 可用于完整数据设置。

---

## 4. 核集生成脚本：create_tofu_coreset.py

[create_tofu_coreset.py](create_tofu_coreset.py) 是本系统的核心核集构建脚本。它从指定 TOFU forget split 中选择样本，并输出可供训练脚本读取的索引文件。

### 4.1 基本用法

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --model_id microsoft/phi-1_5 \
  --selector_model_id microsoft/phi-1_5 \
  --llm_bucket_size 20 \
  --llm_max_new_tokens 64 \
  --seed 42
```

该命令会从 `forget10.json` 中筛选 50% 样本，使用 `pure_llm_select` 方法生成索引文件。

默认输出路径为：

```text
tofu_data/indices/tofu_forget10_pure_llm_select_50.0_42.json
```

### 4.2 支持的核集选择方法

`--method` 支持以下取值：

| 方法 | 输出类型 | 说明 |
|---|---|---|
| `random` | JSON index | 从遗忘集中随机采样 |
| `embedding_kcenter` | JSON index | 使用模型 hidden state 均值池化作为 embedding，再进行 K-Center 选择 |
| `embedding_llm_rerank` | JSON index | 先用 embedding/K-Center 粗筛候选，再用 LLM 进行语义重排序 |
| `pure_llm_select` | JSON index | 将遗忘集分桶，直接由 LLM 在每个 bucket 中选择代表性样本 |
| `embedding_llm_fusion` | JSONL synthetic data | 先用 embedding 筛候选，再由 LLM 融合多个问答样本生成 synthetic coreset |

### 4.3 主要参数说明

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--data_dir` | `./tofu_data` | TOFU 数据目录 |
| `--forget_pct` | `5` | 遗忘集比例，常用值为 `1`、`5`、`10`、`100` |
| `--coreset_pct` | `5.0` | 从目标 forget split 中选择的核集比例 |
| `--method` | `random` | 核集选择方法 |
| `--seed` | `42` | 随机种子 |
| `--model_id` | `microsoft/phi-1_5` | 用于 embedding 提取的模型 |
| `--llm_model_id` | `None` | 用于 LLM 重排序或 fusion 的本地 HuggingFace causal LM；为空时使用 `model_id` |
| `--selector_model_id` | `None` | `pure_llm_select` 使用的 LLM；为空时依次回退到 `llm_model_id` 和 `model_id` |
| `--candidate_multiplier` | `2.0` | embedding 粗筛候选数量倍数 |
| `--cluster_count` | `None` | LLM rerank 或 fusion 中的聚类数；为空时自动设置 |
| `--llm_max_new_tokens` | `64` | 每次 LLM 输出的最大 token 数 |
| `--llm_batch_candidates` | `8` | LLM rerank 每个 cluster 最多展示的候选数 |
| `--llm_bucket_size` | `20` | pure LLM selection 的分桶大小 |
| `--fusion_ratio` | `0.5` | fusion 方法中 synthetic 样本比例 |
| `--fusion_group_size` | `3` | fusion 方法中每次融合的源样本数量 |
| `--synthetic_output_dir` | `./tofu_data/synthetic` | synthetic coreset JSONL 输出目录 |
| `--all` | `False` | 是否批量生成多个 forget/coreset 配置 |

### 4.4 不同方法示例

#### 随机核集

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 10 \
  --method random \
  --seed 42
```

#### Embedding-KCenter

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 10 \
  --method embedding_kcenter \
  --model_id microsoft/phi-1_5 \
  --seed 42
```

#### Embedding + LLM 重排序

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method embedding_llm_rerank \
  --model_id microsoft/phi-1_5 \
  --llm_model_id microsoft/phi-1_5 \
  --candidate_multiplier 2.0 \
  --llm_batch_candidates 8 \
  --seed 42
```

#### Pure LLM 语义筛选

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --selector_model_id microsoft/phi-1_5 \
  --llm_bucket_size 20 \
  --llm_max_new_tokens 64 \
  --seed 42
```

如果需要使用微调后的 Phi-1.5 作为 selector，可将 `--selector_model_id` 改为对应路径，例如：

```bash
--selector_model_id locuslab/tofu_ft_phi-1.5
```

#### Embedding + LLM Fusion

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method embedding_llm_fusion \
  --model_id microsoft/phi-1_5 \
  --llm_model_id microsoft/phi-1_5 \
  --fusion_ratio 0.5 \
  --fusion_group_size 3 \
  --seed 42
```

该方法输出 synthetic JSONL 文件，例如：

```text
tofu_data/synthetic/tofu_forget10_embedding_llm_fusion_50.0_42.jsonl
```

---

## 5. 配置文件说明：config/phi1-5_tofu.yaml

主要配置文件为 [config/phi1-5_tofu.yaml](config/phi1-5_tofu.yaml)。常用字段如下：

### 5.1 模型与数据配置

| 字段 | 示例 | 说明 |
|---|---|---|
| `model_family` | `phi1.5` | 模型族标识 |
| `model_path` | `locuslab/tofu_ft_phi-1.5` | 默认模型路径 |
| `forget_data` | `tofu` | 数据集名称 |
| `data_path` | `data/tofu` | 数据集路径 |
| `split` | `forget10` | 当前遗忘 split |
| `task_id` | `1` | 当前遗忘任务编号 |

### 5.2 核集相关配置

| 字段 | 默认值 | 说明 |
|---|---|---|
| `use_coreset` | `false` | 是否启用核集训练 |
| `coreset_index_file` | `null` | JSON index 文件路径 |
| `coreset_data_file` | `null` | synthetic JSONL 文件路径 |
| `coreset_method` | `null` | 核集方法名称，仅用于记录和保存路径 |
| `coreset_pct` | `null` | 核集比例，仅用于记录和保存路径 |

说明：

- 普通索引式核集方法（如 `random`、`embedding_kcenter`、`pure_llm_select`）使用 `coreset_index_file`；
- synthetic fusion 方法可以使用 `coreset_data_file`；
- `coreset_index_file` 与 `coreset_data_file` 通常二选一。

### 5.3 遗忘训练配置

| 字段 | 示例 | 说明 |
|---|---|---|
| `forget_loss` | `NPO+GD` | 遗忘目标函数组合，支持多种 forget 项与 regularization 项的拼接 |
| `lr` | `1e-5` | retain/普通学习率 |

`forget_loss` 不是固定只有 `NPO+GD`。当前代码在 [trainer/losses.py](trainer/losses.py) 中按字符串包含关系解析该字段，通常采用“**遗忘项 + 正则项**”的组合形式。

可选遗忘项包括：

- `GA`
- `NPO`
- `DPO`
- `ME`
- `IDK`
- `LLMU`（特殊分支）

可选正则/保留项包括：

- `GD`
- `KL`
- `AP`

因此常见可用组合包括但不限于：

- `NPO+GD`
- `NPO+KL`
- `DPO+GD`
- `ME+GD`
- `IDK+GD`
- `IDK+AP`
- `GA+GD`
- `LLMU`

一般来说：

- 前半部分控制“如何削弱遗忘样本上的目标知识”；
- 后半部分控制“如何约束模型保留能力或分布稳定性”。

如果你要新增新的遗忘目标函数组合，可以优先检查 [trainer/losses.py](trainer/losses.py) 中 `get_loss()` 的分支逻辑是否已经支持对应关键字。
| `forget_lr` | `1e-5` | forget 分支学习率 |
| `num_epochs` | `5` | 训练轮数 |
| `batch_size` | `1` | batch size |
| `gradient_accumulation_steps` | `20` | 梯度累积步数 |
| `forget_coeff` | `0.1` | 遗忘损失权重 |
| `regularization_coeff` | `1.0` | 保留/正则项权重 |
| `alternate` | `false` | 是否使用 forget/retain 交替训练 |
| `optim_cfg` | `adam` | 优化器配置 |
| `retain_freq` | `5` | alternate 模式下 retain 更新频率 |
| `mask` | `true` | 是否启用 mask |
| `save_steps` | `last` | checkpoint 保存策略 |

---

## 6. 遗忘训练与评测脚本

### 6.1 基础单 GPU 脚本

[scripts/tofu/baselines_coreset_single_gpu.sh](scripts/tofu/baselines_coreset_single_gpu.sh) 是一个单 GPU 基础运行脚本，当前默认设置如下：

```bash
forget_loss=NPO+GD
split=forget10
alternate=true
optim_cfg=adam
retain_freq=5
num_epochs=5
batch_size=1
gradient_accumulation_steps=10
```

可直接运行：

```bash
bash scripts/tofu/baselines_coreset_single_gpu.sh
```

也可以通过环境变量覆盖核集方法参数：

```bash
CORESET_METHOD=random \
CORESET_PCT=10.0 \
CORESET_SEED=42 \
bash scripts/tofu/baselines_coreset_single_gpu.sh
```

注意：当前该脚本内容以全量 baseline 训练/评测为主，核集相关环境变量主要用于记录和后续扩展。若要运行具体 coreset 训练，请确认脚本中 `use_coreset=true` 及 `coreset_index_file` 已正确传入。

### 6.2 Forget Effectiveness 单 GPU 脚本

[scripts/tofu/forget_effectiveness_single_gpu.sh](scripts/tofu/forget_effectiveness_single_gpu.sh) 用于快速评测指定 coreset 设置。当前脚本默认方法为：

```bash
CORESET_METHOD=${CORESET_METHOD:-pure_llm_select}
CORESET_PCT=50.0
CORESET_SEED=42
```

默认会查找：

```text
tofu_data/indices/tofu_forget10_pure_llm_select_50.0_42.json
```

运行方式：

```bash
bash scripts/tofu/forget_effectiveness_single_gpu.sh
```

切换方法示例：

```bash
CORESET_METHOD=embedding_kcenter \
bash scripts/tofu/forget_effectiveness_single_gpu.sh
```

使用 fusion synthetic 数据示例：

```bash
CORESET_DATA_FILE_50=tofu_data/synthetic/tofu_forget10_embedding_llm_fusion_50.0_42.jsonl \
bash scripts/tofu/forget_effectiveness_single_gpu.sh
```

---

## 7. 直接使用 Hydra 运行 forget.py / eval.py

除了脚本，也可以直接使用 `torchrun` 运行。

### 7.1 使用完整遗忘集训练

```bash
export TASK_LIST=1
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12345 \
  forget.py \
  --config-name=phi1-5_tofu.yaml \
  task_id=1 \
  split=forget10 \
  forget_loss=NPO+GD \
  alternate=true \
  optim_cfg=adam \
  retain_freq=5 \
  num_epochs=5 \
  use_coreset=false \
  coreset_method=full \
  coreset_pct=100 \
  coreset_index_file=null \
  coreset_data_file=null
```

### 7.2 使用索引式 coreset 训练

```bash
export TASK_LIST=1
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12345 \
  forget.py \
  --config-name=phi1-5_tofu.yaml \
  task_id=1 \
  split=forget10 \
  forget_loss=NPO+GD \
  alternate=true \
  optim_cfg=adam \
  retain_freq=5 \
  num_epochs=5 \
  use_coreset=true \
  coreset_method=pure_llm_select \
  coreset_pct=50.0 \
  coreset_index_file=tofu_data/indices/tofu_forget10_pure_llm_select_50.0_42.json \
  coreset_data_file=null
```

### 7.3 使用 synthetic coreset 训练

```bash
export TASK_LIST=1
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12345 \
  forget.py \
  --config-name=phi1-5_tofu.yaml \
  task_id=1 \
  split=forget10 \
  forget_loss=NPO+GD \
  alternate=true \
  optim_cfg=adam \
  retain_freq=5 \
  num_epochs=5 \
  use_coreset=true \
  coreset_method=embedding_llm_fusion \
  coreset_pct=50.0 \
  coreset_index_file=null \
  coreset_data_file=tofu_data/synthetic/tofu_forget10_embedding_llm_fusion_50.0_42.jsonl
```

### 7.4 评测

```bash
export TASK_LIST=1
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12345 \
  eval.py \
  --config-name=phi1-5_tofu.yaml \
  task_id=1 \
  split=forget10 \
  eval_unlearn_step=last \
  use_coreset=true \
  coreset_method=pure_llm_select \
  coreset_pct=50.0 \
  coreset_index_file=tofu_data/indices/tofu_forget10_pure_llm_select_50.0_42.json \
  coreset_data_file=null
```

---

## 8. 结果汇总脚本

[scripts/tofu/compare_tofu_results.py](scripts/tofu/compare_tofu_results.py) 用于递归扫描实验目录，收集所有 `all_unlearning_results.csv` 并生成统一对比表。

### 8.1 使用方式

```bash
python scripts/tofu/compare_tofu_results.py \
  --root_dir ../autodl-tmp/baseline_alternate \
  --output_csv tofu_result_comparison.csv \
  --output_md tofu_result_comparison.md
```

### 8.2 输出字段

输出 CSV 中包含以下主要字段：

| 字段 | 说明 |
|---|---|
| `experiment_name` | 自动生成的实验名称 |
| `split` | 遗忘 split |
| `forget_loss` | 遗忘损失函数 |
| `learning_rate` | 学习率 |
| `epochs` | 训练轮数 |
| `task_id` | 任务编号 |
| `use_coreset` | 是否使用核集 |
| `coreset_method` | 核集方法 |
| `coreset_pct` | 核集比例 |
| `Model Utility` | 模型综合效用 |
| `Model Utility Retain` | retain 数据上的模型效用 |
| `Forget ROUGE` | 遗忘集上的 ROUGE |
| `Retain ROUGE` | 保留集上的 ROUGE |
| `Untargeted Forget Efficacy` | 非定向遗忘效果 |
| `Targeted Forget Efficacy` | 定向遗忘效果 |
| `Forget Probability` | 遗忘集概率相关指标 |
| `Retain Probability` | 保留集概率相关指标 |
| `Forget Effectiveness` | `1 - Forget ROUGE` |
| `Utility-Forget Avg` | `(Model Utility + Forget Effectiveness) / 2` |

---

## 9. 推荐实验流程

下面给出一个完整的推荐流程，以 `pure_llm_select@50%` 为例。

### 步骤 1：生成核集索引

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --selector_model_id microsoft/phi-1_5 \
  --llm_bucket_size 20 \
  --llm_max_new_tokens 64 \
  --seed 42
```

### 步骤 2：运行遗忘与评测

```bash
bash scripts/tofu/forget_effectiveness_single_gpu.sh
```

若要切换到 K-Center：

```bash
CORESET_METHOD=embedding_kcenter bash scripts/tofu/forget_effectiveness_single_gpu.sh
```

### 步骤 3：汇总结果

```bash
python scripts/tofu/compare_tofu_results.py \
  --root_dir ../autodl-tmp/baseline_alternate \
  --output_csv tofu_result_comparison.csv \
  --output_md tofu_result_comparison.md
```

### 步骤 4：查看关键指标

重点关注：

- `Model Utility`
- `Forget ROUGE`
- `Forget Effectiveness`
- `Retain ROUGE`
- `Utility-Forget Avg`

其中 `Utility-Forget Avg` 可作为遗忘效果与模型效用之间的综合平衡指标。

---

## 10. 方法选择建议

根据当前实验结果，推荐优先比较以下方法：

1. `random`：用于复现随机核集效应；
2. `embedding_kcenter`：低比例下通常较稳定；
3. `pure_llm_select`：利用 LLM 语义先验进行样本筛选；
4. `embedding_llm_rerank`：验证 embedding 粗筛 + LLM 精筛的混合策略；
5. `embedding_llm_fusion`：作为生成式 synthetic coreset 的探索方法。

当前结果显示，LLM 更适合作为 **样本筛选器** 或 **语义重排序器**，而不是直接作为 synthetic forget 样本生成器。

---

## 11. 常见问题

### 11.1 `coreset_data_file` 无法覆盖

如果 Hydra 报错：

```text
Could not override 'coreset_data_file'
Key 'coreset_data_file' is not in struct
```

说明当前使用的配置文件中没有该字段。请在 `config/phi1-5_tofu.yaml` 中加入：

```yaml
coreset_data_file: null
```

或者临时使用 Hydra 的追加语法：

```bash
+coreset_data_file=xxx.jsonl
```

### 11.2 缺少 coreset index 文件

如果脚本提示：

```text
Missing coreset index file
```

需要先运行 [create_tofu_coreset.py](create_tofu_coreset.py) 生成对应方法、比例和 seed 的 index 文件。

例如脚本查找：

```text
tofu_data/indices/tofu_forget10_pure_llm_select_50.0_42.json
```

则需要先运行：

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --seed 42
```

### 11.3 如何使用 finetuned Phi-1.5 作为 LLM selector

使用 `--selector_model_id` 指定即可：

```bash
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --selector_model_id locuslab/tofu_ft_phi-1.5 \
  --seed 42
```

---

## 12. 项目主要文件说明

| 文件 | 作用 |
|---|---|
| [create_tofu_coreset.py](create_tofu_coreset.py) | 生成随机、embedding、LLM、fusion 等核集 |
| [forget.py](forget.py) | 执行 TOFU 遗忘训练，支持 full、index coreset、synthetic coreset |
| [eval.py](eval.py) | 执行遗忘后模型评测 |
| [config/phi1-5_tofu.yaml](config/phi1-5_tofu.yaml) | Phi-1.5 + TOFU 实验配置 |
| [scripts/tofu/baselines_coreset_single_gpu.sh](scripts/tofu/baselines_coreset_single_gpu.sh) | 单 GPU baseline 脚本 |
| [scripts/tofu/forget_effectiveness_single_gpu.sh](scripts/tofu/forget_effectiveness_single_gpu.sh) | 单 GPU coreset 评测脚本 |
| [scripts/tofu/compare_tofu_results.py](scripts/tofu/compare_tofu_results.py) | 结果汇总与对比表生成脚本 |

---

## 13. 研究结论简述

本系统实验主要支持以下观察：

1. TOFU + NPO+GD 设置下存在可复现的随机核集效应；
2. `embedding_kcenter` 在低比例核集下表现稳定；
3. `pure_llm_select` 说明 LLM 内部语义先验可用于样本筛选；
4. `embedding_llm_fusion` 当前效果不佳，可能因为 synthetic 样本引入语义漂移或噪声；
5. 后续更值得探索的方向是将传统算法的结构约束与 LLM 的语义先验结合起来。