# Drug Domain 匹配结果修正策略

## 任务背景

在之前的多级匹配天梯中，针对 Drug (药物) 域，我们在 Level 0.5 使用了基于 `external_drug_cn.json` 的匹配（Native Match）。
目前的 `alignment_results_no_translation.csv` 文件中，通过 ATC 编码（或直接名称匹配）在 `LEVEL_0.5_NATIVE` 步骤命中的药物，其 `matched_name_e` 字段直接写入了中文药物名（如“氯化钠”匹配到“氯化钠”），这不符合将其归一化为英文通用标准名（如 "sodium chloride"）的目标。

我们需要对 `alignment_results_no_translation.csv` 文件进行更新，将这些匹配到的中文名替换为 `external_drug_cn.json` 中对应的英文概念名 (`concept_name_en`)。

## 工作流程 (Workflow)

### 1. 数据源与目标

- **输入文件 1**: `alignment_results_no_translation.csv` (当前的对齐结果表)
- **输入文件 2**: `dictionaries/external_drug_cn.json` (包含中文药名及其英文标准名 `concept_name_en` 的字典)
- **目标文件**: 更新后的 `alignment_results_no_translation1.0.csv` (生成新文件)

### 2. 核心逻辑

1. **加载字典**：读取 `external_drug_cn.json`，构建一个以 `cn_drug_name`（或结合 `concept_id`）为键，`concept_name_en` 为值的映射表 (Hash Map)。
2. **遍历结果表**：逐行读取 `alignment_results_no_translation.csv`。
3. **条件过滤**：只处理满足以下条件的行：
   - `domain` == 'drug'
   - `match_method` == 'LEVEL\_0.5\_NATIVE' (或其实际匹配上的情况)
4. **数据替换**：
   - 利用 `source_cn` (原始中文药名) 在字典映射表中查找对应的 `concept_name_en`。
   - 如果找到，将该行的 `matched_name_e` 字段更新为查找到的英文名。
5. **保存输出**：将修改后的 DataFrame 写回 CSV 文件。

### 3. 代码实现规划

我们将编写一个 Python 脚本 `update_drug_names.py`：

- 使用 `pandas` 读取和写入 CSV。
- 使用 `json` 读取本地字典。
- 确保处理过程中处理可能的空值 (NaN) 和大小写/首尾空格问题。

## 预期效果

更新前：
`氯化钠, drug, "CUSTOM_A12CA...", 氯化钠, 1.0, ... LEVEL_0.5_NATIVE`

更新后：
`氯化钠, drug, "CUSTOM_A12CA...", sodium chloride, 1.0, ... LEVEL_0.5_NATIVE`
