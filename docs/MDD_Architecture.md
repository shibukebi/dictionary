# MDD 作为标准映射层与下游 Transformer 模型的融合说明

本文档旨在向工程师团队说明 MDD（医学数据标准化映射系统）的最终架构形式，重点阐述其作为标准映射层如何与下游 Transformer 临床预测模型融合，并详细补充底层的字典生成工程细节。

## 1. 架构融合与嵌入形式 (Integration with Clinical Transformer Models)

MDD 系统的最终产出是一份标准化的映射字典（Mapping Dictionary）。在实际的临床预测模型（基于 Transformer 架构，如临床事件序列预测、患者表型表征等）中，MDD 作为前置的“标准映射层（Standardization Layer）”

### 1.0
字典形式
concept_id
concept_name
concept_code
cn_name
code(eg: atc_code)
domain_id

### 1.1 离线预处理阶段 (Offline Pre-processing)
在将原始 EHR（电子病历）数据送入 Transformer 模型进行训练之前，MDD 发挥关键的“翻译”与“对齐”作用：
1. **数据标准化**：利用 MDD 的映射结果，将原始病历中异构的中文文本（如“糖尿病”、“2型糖尿病”）统一替换为其对应的国际标准概念 ID（如 OMOP Concept ID）。
2. **构建序列输入 (Sequential Input Construction)**：将患者的就诊记录转化为时间序列。原本包含各种非标文本的事件序列，经过 MDD 映射后，转变为标准 Concept ID 的时间序列集合（例如 `[Visit_1: ID_A, ID_B], [Visit_2: ID_C, ID_D]...`）。

### 1.2 模型嵌入层架构 (Embedding Layer Architecture)
在 Transformer 模型（如 **CEHR-BERT**）的输入端，标准化的数据将通过以下方式被模型吸收：
1. **概念嵌入 (Concept Embedding) 与 OOV 对齐**：
   - 将 MDD 映射出的每个标准 OMOP Concept ID 作为一个独立的 Token。
   - **对齐与 OOV (Out-of-Vocabulary) 处理需求**：CEHR-BERT 自身预训练了一套基于 OMOP Concept ID 的 Embedding 矩阵。然而，由于临床场景和数据的差异，MDD 映射出的某些 Concept ID 可能在 CEHR-BERT 的原始词表中不存在（即 OOV 问题）。如果随机初始化这些新词汇，会破坏原有的语义空间。
   - **对齐实现方案 (SapBERT 赋能)**：
     - 对于 CEHR-BERT 词表中**已存在**的 Concept ID，直接复用 CEHR-BERT 预训练好的 Embedding 权重。
     - 对于 CEHR-BERT 词表中**不存在 (OOV)** 的 Concept ID，我们利用 MDD 输出的标准英文名称（`matched_name_e`），将其输入到 `SapBERT` (或 `MedBERT`) 模型中，提取生成的静态向量。
     - 如果 SapBERT 输出的向量维度（如 768 或 1024）与 CEHR-BERT 的 Embedding 维度（如 288 或 768）不一致，通过一个简单的线性映射层（Linear Projection Layer）进行降维或升维对齐。
   - **工程优势**：这种“查表+动态生成”的双轨机制，完美解决了 CEHR-BERT 在新数据集上的 OOV 痛点。模型不仅继承了 CEHR-BERT 原有的时序共现知识，还利用 SapBERT 赋予了新概念极其精准的语义起点。
2. **多模态/多领域融合 (Multi-domain Integration)**：
   - MDD 已经将数据打上了明确的 `domain` 标签（Condition, Drug, Procedure, Measurement, OBS）。
   - 在 Transformer 的嵌入层，除了 Concept ID 本身的 Embedding，还可以引入 Domain Embedding（领域类型嵌入）和 Temporal Embedding（时间间隔嵌入），三者相加后作为最终输入，使模型能感知事件的类型和时间序列特征。
3. **层次化医学知识注入 (Hierarchical Knowledge Injection, 可选)**：
   - 既然 MDD 映射到了标准本体库（如 ICD-10, ATC），这些本体库天然具有树状层级结构。
   - 可以提取本体的层级信息（如 ICD-10 的章、类、亚目），利用 Graph Neural Networks (GNN) 或层级注意力机制，将医学知识图谱的结构信息作为先验知识注入到 Transformer 的 Embedding 中，进一步提升预测的鲁棒性。

### 1.3 CEHR-BERT OOV 嵌入构建工程管线 (OOV Embedding Construction Pipeline)
为了将 MDD 的输出与 CEHR-BERT 无缝对接，特别是解决 OOV 词汇的 Embedding 构建问题，需要执行以下工程步骤：
1. **词表求交与 OOV 识别 (Intersection & OOV Detection)**：
   - 读取 CEHR-BERT 预训练模型自带的 `vocab.txt` (包含所有已学习的 OMOP Concept ID)。
   - 读取 MDD 映射生成的最终字典中的所有 `matched_id`。
   - 对比两者，找出 MDD 映射出但 CEHR-BERT 词表中不存在的 Concept ID 集合（即 OOV 集合）。
2. **针对“新词”的 Embedding 初始化方案 (Domain-Specific OOV Initialization)**：
   对于那些无法映射到原模型词表中的本地特有代码（尤其是中医药物、国内特有手术编码），按类别采取不同的初始化策略，而不是一律使用 SapBERT 提取：
   - **A. 诊断（Diagnoses）与手术（Procedures）：利用层级结构 (Hierarchical Fallback)**
     - 利用 ICD 或 SNOMED 的父子关系进行回退。
     - *示例*：如果“腹腔镜下胆囊切除术”是新词，寻找其父节点“胆囊切除术”的 Embedding。如果父节点在原词表中，则用父节点向量加上一个小维度的噪声（Noise）作为新词的初始化。
     - *原理*：医疗行为具有高度的分类属性，相近的代码在语义空间中应该是邻近的。
   - **B. 药物（Medications）：成分对齐 (Ingredient Alignment)**
     - 针对中文特有的复方制剂，寻找其核心成分（Ingredient）。
     - *示例*：如果某个国产复方降压药不在词表中，但其包含“氨氯地平”，则可以借用“氨氯地平”的标准 Embedding 进行初始化。
     - *中医特有处理*：对于中药，如果无法对齐，建议按“功能分类”（如：清热解毒类、活血化瘀类）建立共享的初始向量，而不是随机初始化。
   - **C. 检查/化验（Labs）：属性对齐 (Attribute Alignment)**
     - 检查项的 Embedding 往往与它的“测定物质”和“样本类型”有关。
     - *示例*：即使是本地特有代码，只要它测的是“空腹血糖”，就应强制对齐到 LOINC 5902-2 的 Embedding。
   - **D. 兜底方案 (Fallback to SapBERT)**
     - 对于上述 A、B、C 策略仍然无法解决的 OOV 概念，利用 MDD 输出的标准英文名称 `matched_name_e`，将其输入到预训练语言模型（如 SapBERT）中提取特征。
3. **特征提取与维度对齐 (Feature Extraction & Alignment)**：
   - 加载医学预训练语言模型（推荐 `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` 或 `SapBERT-XLMR`）。
   - 将需要兜底构造的文本输入模型，提取 `[CLS]` token 的隐藏层状态或进行 Mean Pooling，获得该概念的稠密语义向量。
   - 如果生成的向量维度与 CEHR-BERT 不一致，使用线性映射层对齐。
4. **权重拼接与模型热更新 (Weight Concatenation & Hot-update)**：
   - 将原始 CEHR-BERT 的 Embedding 矩阵（形状：`[V_old, D]`）提取出来。
   - 将新生成的 OOV 向量矩阵（经过维度对齐后，形状：`[V_oov, D]`）拼接到原始矩阵末尾，形成新的 Embedding 矩阵（形状：`[V_old + V_oov, D]`）。
   - 更新 CEHR-BERT 的词表配置，将这些 OOV Concept ID 追加到词表中，完成模型权重的初始化。

### 1.4 整体数据流向图 (Data Flow)
```text
[原始中文 EHR 数据] (非标文本)
       │
       ▼
【 MDD 标准映射层 】 (Rules + SapBERT + LLM)  <-- 本文档第 2 节详述
       │
       ▼
[标准 Concept ID 序列] (附带 Domain/Time 标签)
       │
       ▼
【 Transformer Embedding 层 】 (Concept Emb + Domain Emb + Time Emb)
       │
       ▼
【 Transformer Encoder/Decoder 】 (捕捉临床时序依赖)
       │
       ▼
[下游预测任务] (如：疾病进展预测、用药推荐、死亡率预测)
```

---

## 2. 核心工程细节：标准映射字典是如何生成的？

为了支撑上述的融合，MDD 内部采用 **“领域分流 + 多级天梯匹配 (Cascade Matching)”** 的工程架构来生成最终的映射字典。

### 2.1 多级天梯匹配管线 (Cascade Pipeline)
整个映射流程按以下层级（Level）顺序执行。如果当前 Level 匹配置信度达标，则流程终止并输出结果；否则降级进入下一 Level。

#### Level 0: 规则与强制映射 (Rule-based & Exact Match)
*   **工程实现**: 直接字符串匹配或正则表达式提取。
*   **Drug (药物) 专项**: 加载预处理的 ATC 编码词典 (`external_drug_cn.json`)，通过 Pandas 进行 Merge，将中文药名直接硬映射至标准英文名（如“氯化钠” -> “Sodium Chloride”），时间复杂度 O(1)，准确率 100%。
*   **OBS (观察指标/病史) 专项**: 针对 `GENDER:男`, `SMOKING_HISTORY:是` 等数据，构建前缀停用词表清洗干扰项，随后进入规则字典强映射。

#### Level 1: 跨语言语义检索与精排 (Semantic Retrieval & Reranking)
*   **工程实现**: 依赖 `SentenceTransformers` + `FAISS` + `CrossEncoder`。
*   **执行步骤**:
    1.  **离线建库**: 使用跨语言医学预训练模型（如 `cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR`，输出 1024 维向量），将全量标准英文概念库编码，并构建 `FAISS IndexFlatIP` (或 SQ8 量化索引) 持久化到本地。
    2.  **在线召回 (Retrieval)**: 将输入的中文 Query 同样向量化，在 FAISS 索引中进行 Top-K (K=20) 的快速相似度召回。
    3.  **精排 (Reranking)**: 利用交叉编码器模型（如 `BAAI/bge-reranker-v2-m3`）将中文 Query 与召回的 20 个英文描述进行成对输入（Pair-wise），输出精确打分。
    4.  **启发式强化 (Heuristic Boost)**: 对特定的 ICD-10 映射，通过代码比对逻辑，对代码前缀一致的候选项在 Logits 层面给予加权分数（如 +0.3），最终通过 Sigmoid 函数转换为 0-1 的置信度。

#### Level 2.5: 本地大模型兜底裁决 (LLM Judge)
*   **工程实现**: `Ollama` 本地 API 服务。
*   **执行步骤**:
    *   当 Level 1 的最高置信度处于临界值（如 $0.4 < Confidence < 0.6$）时触发。
    *   通过 `requests` 库调用本地运行的 `qwen2.5-coder:7b` 模型 API (`http://localhost:11434/api/generate`)。
    *   注入特定 Prompt，要求 LLM 在给定的 Top-5 候选项中进行选择（A/B/C/D/E 或 None），并强制要求输出标准化 JSON 格式，提取 `choice` 字段完成最终定夺。

### 2.3 数据与工程依赖清单
*   **向量检索引擎**: `FAISS`。
*   **模型服务**:
    *   `transformers` / `SentenceTransformers` (运行 `SapBERT-XLMR` 及 `bge-reranker-v2-m3`)。
    *   `Ollama` (运行 `qwen2.5-coder`)。
*   **核心字典资产**:
    *   `external_icd10.json` (WHO 标准诊断库，约 1.2 万条)。
    *   `external_drug_cn.json` (ATC 药物编码库)。
*   **输入输出约定**:
    *   **Input**: 原始临床数据记录 (含 `source_cn`, `domain` 等)。
    *   **Output**: 最终的映射字典（CSV 或 数据库表），核心产出字段为 `matched_id` (用于 Transformer Embedding 的 Concept ID), `matched_name_e`, `final_score`, `match_method`。