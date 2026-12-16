# 讨论索引

本目录是跨会话的讨论记忆。新 agent 从此页找到相关记录，再阅读原文。记录按问题组织，状态随讨论更新。

## 当前状态

- 2026-12-15 [Qwen3 B14 paired CE to 1,024 steps](2026-12-15-Qwen3-B14-1024-paired-CE.md). Two seeds, 4,096 distinct train windows per fit and 256 test windows across 238 documents. Both validation NLL curves crossed. Test gated minus additive NLL +0.00333 with paired 95% interval [−0.00172, +0.00850]. Both improved on rule mean. Uniform mean retained lower KL and fewer severe errors. No architectural winner.
- 2026-12-15 [Qwen3 B14 rank-8 corpus pilot](2026-12-15-Qwen3-B14-rank8-corpus-pilot.md). Four local 32-update fits finished. Across 24 new windows, KL / NLL went from 0.17266 / 2.95525 for rule mean to 0.07188 / 2.86030 for additive CE + KL. Three windows dominated the improvement. Equal-budget uniform mean stayed ahead at 0.01665 / 2.82375. Gate missed its validation criterion. Mina continuation partially recovered, first ID worsened.
- 2026-12-15 [Qwen3 fusion and compensation screen](2026-12-15-Qwen3-fusion-and-compensation-screen.md). Frozen B14, 24 English windows, 384 targets. Equal-budget uniform / rule / positive signed mean KL 0.05654 / 0.16882 / 0.14523. All folded arms retained 9/11 qualified pairs with different errors. Equal-cost G8 name protection restored the second subword, placebo did not. One gated closure candidate proposed, no training.
- 2026-12-15 [Qwen3 English one-boundary smoke](2026-12-15-Qwen3-English-one-boundary.md). Verified Qwen3-0.6B-Base on 8060S, native parity exact, fold before layer 14. Upper KV fell 9.64%, all-layer KV 4.82%. Over 64 targets, equal-budget uniform mean gave KL 0.0135 and rule mean 0.0739. Rule mean preserved 5/6 teacher-qualified pairs, uniform mean 4/6. Small sample, no generation benchmark.
- 2026-12-15 [四合一解码时序与缓存归因](2026-12-15-四合一解码时序与缓存归因.md)。同四段冻结推理。单纯延迟可见读出 KL 0.00605，延后聚合读出但保留稠密 KV 为 0.00874，单独再合并 KV 升至 0.43776。实际早折叠为 0.40265。提示检查缓存合并和读取，不能将早折叠的全部代价归给平均。
- 2026-12-15 [内层四合一因果冒烟](2026-12-15-内层四合一因果冒烟.md)。已实测投影前压缩与真实两段 KV 读取。四段 649 行降至 166 行，计入常规外层状态后交界张量合计下降 51.1%。无补偿、B ×0.25、M1 均值门后续 KL 分别为 0.4026、0.3196、0.3734。写坏丢弃状态不影响重算，清空外层递推态会改变结果。未测增量生成加速。
- 2026-12-15 [B 独立门与有序摘要验证](2026-12-15-B独立门与有序摘要验证.md)。完成 Gutenberg、Wiki、混合数据与 1×/2×/4× 曲线。W4 均值门将冻结 B 的两域后续 KL 从 0.13085/0.13750 降至 0.10125/0.06462。有序门能响应固定交换，原文 64 题打乱摘要后 W4 决策无变化。71,850 组延长训练退步。实测细残差与 KV 旁路仍在，仅为 FFN 共享代理实验。
- 2026-12-15 [独立补偿门与块内顺序](2026-12-15-独立补偿门与块内顺序.md)。区分门前共享 u 与门后调节 B。固定上下文化输入交换中间两位置，英文 2,284 组中均值和原首尾差拼标准差均不变，有符号加权摘要全部改变。原均值目标也对交换不敏感，双门与角色翻转未测。
- 2026-12-15 [英文语料五种 FFN 补偿验证](2026-12-15-英文语料五种FFN补偿验证.md)。按作者隔离的 26 本书。17,731 对 726 个训练块，五项局部误差都下降，连续替换 26 层时五项全量补偿均落后于无补偿。验证选择 B 的 0.25 倍，在六本留出书中五本改善，平均 KL 0.1487→0.1308。同增益小数据 B 为 0.1592。保留细位置与 KV，未证明生成加速。
- 2026-12-15 [FFN 非线性补偿候选](2026-12-15-FFN非线性补偿候选.md)。64 维 SiLU 对照同宽线性，三篇文本的逐层平均误差均下降约一成。另验证复用原门控激活并合入 down。连续替换 26 层时各补偿方案的平均后续 KL 仍高于无补偿。后续考虑有序状态、门控协方差和学生多层蒸馏。
- 2026-12-15 [跨层 FFN 偏置与差分状态](2026-12-15-跨层FFN偏置与差分状态.md)。H-Net 的 26 个内层及外侧两个 FFN 均已测量。逐层偏置改善局部均值，连续替换 26 层时 6 个窗口中 5 个后续 KL 反而升高。64 维初始差分向量在讨论文本后半层可读，GRU 更新未胜过静态保留，跨文本不稳定。未验证学生闭环。
- 2026-12-15 [FFN 差分 PCA 与权重重组](2026-12-15-FFN差分PCA与权重重组.md)。补测校准量与融合后系数缺失。H-Net 单层 256 维投影的 5.90% 逐位置误差依赖真实差分系数。只从均值线性预测系数为 19.08%，置零 20.51%。直接校正块均值较易，但对位置错配不敏感。未测自由生成或墙钟加速。
- 2026-12-14 [递归折叠中的 FFN 与后续读取](2026-12-14-FFN折叠与后续读取.md)。接续候选一 v0.3。块尾局部误差有平凡零解。两位置算例把 FFN 调用数和更新如何分配给各位置分开，提出固定读取条件的 Dense／MoE 对照。仅核算标量例，未训练模型。
- 2026-11-12 [Cola2 本机生成与 latent 重建](2026-11-12-Cola2本机生成与latent重建.md)：官方 8.768B checkpoint、8 个 FP32 分片 35.072 GB 完整校验；8060S／原生 Windows ROCm BF16，官方预设 32 token 用时 7.54s，峰值 allocated 17.84 GB。短句 15 token→9×64 latent，预测时长且无原文 token 前缀的重建逐 token 成功。保留生成错误、运行范围及许可证边界；不改变 v1.2 训练路线。
- 2026-11-05 [三模型本地词组标注试跑](2026-11-05-三模型本地词组标注试跑.md)：Qwen3.6-35B-A3B、Qwen3.8-27B、GLM-4.7-Flash Q8_0 在8060S Vulkan各完成同一100条／总499次尝试；28条首轮重试后硬通过13／20／4，72模板变体42／42／0，非准确率。36份预定＋24份模板补充由Codex目测，8项测试和300记录审计通过；官方总量／激活量、GGUF形状计数与MTP范围已分开保存。暂选Qwen3.8继续试制；GLM不止丢分隔，还重排过否定词序。三者未生产合格，均未入训／租MI300，旧包与人工pending不变。
- 2026-11-04 用户明确395／128GB仅测试、正式生成租MI300，暂缓H-Net fused，转入v1.2样本准备；见[生成模型与MI300方案](2026-11-04-v1.2样本生成模型与MI300生产方案.md)。核查Qwen3.8三档及FP8、GLM4.7/5.3 Flash；暂拟单MI300X以27B BF16建立D1基线、GLM4.7 Flash对照，双卡再比较大MoE。仅保存官方候选元数据，未租机／下载新权重／benchmark，未宣称GLM更快。
- 2026-11-03 [H-Net 完整 ROCm 参考路径验收](2026-11-03-HNet完整ROCm参考路径验收.md)：8060S/gfx1151、独立 torch2.9.1/ROCm7.2.1 环境，874M 完整前向、328 张量全部梯度及一次 SGD 通过，49→21→8，峰值10.93GB；CPU logits最大差4.67e-5。BF16 dechunk变体也过全流程。已核对新版10.1矩阵与实际wheel，本机驱动较旧，未升级；原 fused、缓存与长训练未验证，不把旧CPU编码探针当GPU结果。
- 2026-11-03 完成[词边界夹具解释与流式增量 v0.2](2026-11-03-词边界夹具与流式增量.md)：4 条独立 MDN 中英候选、1072 cp，人工审核 pending，旧 split 不变；新增固定词典 FMM 与有界 6／32／64 缓冲，46 项测试通过。112 万 cp 压力例实测最大 64 cp／244 bytes、提交等待 63 步；保留“研究生｜命”质量反例。实际运行 H-Net 字节 tokenizer，Qwen 只读 GGUF 元数据；目标 tokenizer／3B 来源未确定，未训练。
- 2026-11-03 在数据分支完成[固定词边界数据管线第 0 步](2026-11-03-固定词边界数据管线第0步.md)：中英文固定规则、来源／词典锁、原文及字符／字节区间、分组去重与 split、独立观察／监督、延迟动作与 token 冲突；29 条输入保留 26 条，37 切片，30 项测试通过。两条真实摘录仅在 train；不冒充真实质量评估或中文流式政策。最新选择为先训 B，F／最终展开器从头训练，0.8B 是目标规模；未训练模型，未合回 main。
- 2026-11-03 按用户要求将远端 `research/v1.2-weight-space-2026-11-03`（`1ff300b`）合入 main，保留两边研究记录并统一文档入口；训练数据准备使用本地分支 `codex/training-data-v1.2`。见[主干合并与训练数据分支](2026-11-03-主干合并与训练数据分支.md)。
- 2026-11-03 合入[主方案 v1.2 原文](../path_control_pretraining_part1_v1.2.md)，保留 75,737 字节及原始 SHA-256；v1.1 保留。合入的[权重空间编程研究记录](2026-11-03-weight-space-programming-and-B-research.md)复核原实验包：有限规则解析器及随机编码对照均为 1000/1000，27B 低秩压缩未普遍优于随机投影；学生迁移、B⁻ 和原 Qwen F 接入仍待验证。优先状态观测与知识增量，效率暂不作硬门槛。
- 2026-11-03 研究分支报告仅重放归档数值函数并检查环境：保存原型方向与随机编码两组均 1000/1000；未重新加载 Qwen embedding 或重做大投影。8060S 的 Vulkan 设备枚举成功，NPU 状态 OK；这些检查不等于模型加速后端验证。本次合并未重跑实验。
- 2026-11-03 完成[句子粒度语言模型与 Meta 后续核查](2026-11-03-句子粒度语言模型与Meta后续.md)：区分 SONAR 表征、LCM/v-LCM 下一句向量、Spectrum 句输入／token 输出，以及 SONAR-LLM 的文字重编码反馈；确认 Mimir 1.6B／7B 公开权重元数据。整理带条件的成绩、失败证据及与 B⁺/B⁻、RETURN、耦合和遗忘的比较；H-Net 短跨度不能证明句子路线失败。本轮未下载新权重或运行模型。
- 2026-11-02 已下载并校验[H-Net 两级 L，完成层级节点率探针](2026-11-02-HNet权重下载与层级码率探针.md)：官方 FP32 权重 3.50GB、874M 参数；CPU 参考编码前向测得英文 306→95→38，等长冗余组 560 字节的二级节点为 75/105/120/77/10。结果不等于 bits/byte 或语义保真；已核对外围 SSM 状态、字节逐步推理及 B⁺/B⁻／耦合的公开结构对应。未跑完整生成、官方 GPU 内核或 ROCm。[实验与完整结果](../experiments/hnet/README.md)。
- 2026-11-02 完成并续写[H-Net 与 v1.2 比较及后续核查](2026-11-02-HNet与v1.2比较及后续.md)：多级压缩骨架高度重合；训练课程、参考监督与 RETURN 的差别仅相对已公开设计，不构成与 Cartesia 内部方案不同或新颖性的证据。已核查原论文防退化措施、官方文件树及仍开放的训练代码请求；有训练辅助函数和社区实现，不等于完整训练复现。新增 ATDC 压缩课程后续；保留新版 3.67B 报告与作者工作，并按 v1.2 修正“两端永久冻结”解读。
- 2026-11-02 核查并续写[BLT、H-Net 与 latent 语言建模](2026-11-02-BLT后续与latent预测.md)：区分计算接口、生成目标及反馈接口；2025 年原 H-Net 最大两级主实验约 1.6B，另有冻结 Llama 3.2 3B 的单级迁移，更新规模见上一条。F 继承不等于职责不变；Bolmo 类比仅限接口迁移与联合适配，未复现实验。
- 2026-11-02 已读取 Dot 的远端分支 `research/v1.2-weight-space-2026-11-03`（检查时 `1ff300b`），见[v1.2 与权重空间编程接续](2026-11-02-v1.2分支与权重空间编程接续.md)。参考规约升级为主要训练结构；有限解析器、表示迁移及真实 RETURN 闭环须分别验收。当时未合并；现已于 11 月 3 日合入 main，历史接续记录保留原检查范围。
- 2026-10-06 已按用户要求下载[合成数据生成模型](2026-10-06-合成数据生成环境选型.md)：Qwen3.6-35B-A3B Q8_0（36.9GB）以固定 revision 保存到 D 盘，文件大小与完整 SHA-256 校验通过，无需 Hugging Face 登录。[版本清单](../model-locks/qwen3.6-35b-a3b-q8_0.json)已保存，权重目录排除 Git。推理引擎建议 llama.cpp server，下一步核验 GPU 环境并搭建 Vulkan 基线；尚未部署引擎或实测。
- 2026-10-06 在 v1.1 handoff 之后形成[B⁻ 层次调用、Lookback 与训练监督协议 v0.1](../B_minus_lookback_supervision_protocol_v0.1.md)：提出父子 scope 的 call/return、输入及输出侧 Lookback、候选稳定 ABI，以及 Observation/Supervision Tape 的训练隔离。旧 B 冻结和四个原语的充分性仍待验证；下一步先形式化状态机与事件协议，再做两级组合性和防泄漏的最小实验。
- 2026-10-06 已归档[第一部分主方案 v1.1](../path_control_pretraining_part1_v1.1.md)及[当时交接稿](../HANDOFF.md)，现作为历史基线。局部可逆 A/D、因果 B⁺/B⁻、逐轮适配 F 的原则由 v1.2 继续细化；多层次 latent 树搜留待第二部分。局部缓存有界，F 已提交 KV 在规定会话内持续保留；确实缺失的细节允许补问。完整架构仍无训练验证。[旧交接稿](../HANDOFF-2026-10-02.md)仅供追溯。
- 10 月 3 日[可逆层讨论](2026-10-03-可逆层与语义瓶颈.md)暂缓的是底部编码器与顶部生成器整体严格互逆及其语义编辑收益主张；v1.1 采用局部连续状态的结构性正逆接口，不要求 B 有损汇合互逆。该接口的实际质量和成本收益仍待验收。
- 2026-10-04 已归档[本轮对话原文](../transcript-2026-10-04.md)，保留从 Git 接续到层深、可逆性、读写分工、预训练和渐进式部件替换的追问与修正。

- 已将 [MASA 设计](../masa.md) fork 到本项目，固定上游版本并保留原文，作为后续设计演进的基线；来源见[项目 README](../README.md#masa-设计基线)。
- 已导入一段 [Optimal mask 元学习方案分享对话](../share-transcript.md)，原始网页存于 [`share.html`](../share.html)。
- 较早的[预训练模型渐进式部件替换讨论](2026-10-03-预训练模型的渐进式部件替换.md)澄清增量不要求从一层开始或逐层增深，新部件必须在旧计算关闭后独立工作。其具体生成阶段切口仍是历史候选；当前第一部分设计以 v1.2 主方案为准，研究优先级见最新记录。
- 已归档 [World Labs 世界模型分享对话原文](../share-world-labs-transcript.md)，原始网页存于 [`share-world-labs.html`](../share-world-labs.html)；[讨论摘要](2026-09-29-world-labs-to-hierarchical-memory.md)梳理了从路线比较到动态层级计算图、选择性遗忘与主动上下文学习的转折。
- 已完成[层次化记忆 vision 的初步技术评估](2026-09-29-hierarchical-memory-feasibility-roadmap.md)；随后读取用户既有设计，修订了将文本记忆作为项目起点的建议。相关组件有可行性证据，完整架构的优势尚未证实。
- [inf_context_llm 与 MASA 评估](2026-09-29-inf-context-and-masa-review.md)区分语义载荷/索引基础设施与主动双流工作记忆，指出 mask 反馈、attention 蒸馏、KV 修订依赖及 Oracle 因果性等关键缺口，并给出接续实验。
- [MASA 的范围与动态计算](2026-09-29-masa-scope-and-dynamic-computation.md)进一步区分记忆组织与计算调度：MASA 有独立的局部目标，但现有 A→B→C 路线不会自动产生内部层回路或跳层。上限判断限定于现有执行方式，尚无通用能力上限的证明。
- [动态递归的训练脚手架](2026-09-29-recurrent-training-scaffolds.md)回应训练启动难题：MASA 的语义示范不能直接教授内部路由；受限循环有结构与优化脚手架，但联合自由调度尚无本项目验证。修订上一轮对最小原型可训练性的隐含乐观。
- [模块池、序列路由与多粒度输入处理](2026-09-30-module-pool-routing-and-multirate-reading.md)整理新设想并核查相关研究。用户进一步明确“语义串行”指 causal mask 的前缀信息约束；修订此前以 prefill 并行回应的偏差，加入已知后文能否修订早期状态这一独立设计维度。
- [层深、语义抽象与输出阶段](2026-10-02-层深语义与输出阶段.md)检验“中高层整合、末层输出适配”的直觉；末层未必是语义最佳读出层，但顶层注意范围也不必然回缩，已提出逐层因果干预的最小实验。
- [可逆层、语义状态与输出重建](2026-10-03-可逆层与语义瓶颈.md)已修订严格可逆方案的优先级：它可用于训练激活重建或特定概率模型，但对 CoT 后训练的冻结/低学习率接口与语义编辑没有已知独有收益；暂不作为优先原型。
- 已有有限规则编译、词向量和压缩诊断，以及 H-Net 参考编码探针；尚无本项目完整 v1.2 架构的实现或训练结果。已核查的外部发现限定于各自设置，具体架构与 roadmap 仍属待验证建议。

## 记录

- [2026-12-15 Qwen3 B14 paired CE to 1,024 steps](2026-12-15-Qwen3-B14-1024-paired-CE.md) — locked English split, checkpoint crossings, paired document resampling, tail losses, contrastive probes and state verification.
- [2026-12-15 Qwen3 B14 rank-8 corpus pilot](2026-12-15-Qwen3-B14-rank8-corpus-pilot.md) — matched additive and gated closure training, forward KL, validation curves, held-out omissions, contrastive pairs and physical cache checks.
- [2026-12-15 Qwen3 fusion and compensation screen](2026-12-15-Qwen3-fusion-and-compensation-screen.md) — same-budget Mina placebo, signed merge controls, leave-one-window-out metrics, stage-specific proposals and bounded protocol.
- [2026-12-15 Qwen3 English one-boundary smoke](2026-12-15-Qwen3-English-one-boundary.md) — native token closure, hidden versus late KV pooling, physical KV bytes, paired suffix scores and counterfactuals on the frozen Base checkpoint.
- [2026-12-15：四合一解码时序与缓存归因](2026-12-15-四合一解码时序与缓存归因.md) — 配对区分延迟、闭合读出聚合和接续缓存合并。
- [2026-12-15：内层四合一因果冒烟](2026-12-15-内层四合一因果冒烟.md) — 物理 KV 缩短、外层保留与严格重置、交界干预及冻结补偿迁移。
- [2026-12-15：B 独立门与有序摘要验证](2026-12-15-B独立门与有序摘要验证.md) — 语料规模和域对照、双门、原文成对顺序、旁路与代价。
- [2026-12-15：独立补偿门与块内顺序](2026-12-15-独立补偿门与块内顺序.md) — 门前与门后分支、交换盲点及位置相关监督。
- [2026-12-15：英文语料五种 FFN 补偿验证](2026-12-15-英文语料五种FFN补偿验证.md) — 大小数据、五候选训练、跨书连续回放、增益选择、B 的合并与常数对照。
- [2026-12-15：FFN 非线性补偿候选](2026-12-15-FFN非线性补偿候选.md) — 直接 MLP、可合并 down、乘性交互、门控统计、条件混合与连续运行的证据边界。
- [2026-12-15：跨层 FFN 偏置与差分状态](2026-12-15-跨层FFN偏置与差分状态.md) — 逐层曲线、连续替换、跨层状态的静态读取与递归更新。
- [2026-12-15：FFN 差分 PCA 与权重重组](2026-12-15-FFN差分PCA与权重重组.md) — 重排投影、校准样本量、差分系数缺失与错位、直接校正和前缀干预。
- [2026-12-14：FFN 折叠与后续读取](2026-12-14-FFN折叠与后续读取.md) — 块尾反例、共享和差分更新、查询干预、专家输入与生成验收。
- [2026-11-12：Cola2 本机生成与 latent 重建](2026-11-12-Cola2本机生成与latent重建.md) — 实际权重、去噪与反馈计数、无原文前缀重建、v1.2 比较边界及反事实后续。
- [2026-11-05：三模型本地词组标注试跑](2026-11-05-三模型本地词组标注试跑.md) — 下载锁与实际 Vulkan 推理、统一输入／预算、原始失败与 Codex 逐例判断；区分硬合法、词组质量与人类金标，保持 READ_FULL 和 D1 边界。
- [2026-11-04：v1.2样本生成模型与MI300生产方案](2026-11-04-v1.2样本生成模型与MI300生产方案.md) — 修正生产／测试硬件分工；官方型号、权重存储估计、D1 teacher候选与合格样本/卡时验收，未做云端实测。
- [2026-11-03：H-Net 完整 ROCm 参考路径验收](2026-11-03-HNet完整ROCm参考路径验收.md) — 真正 HIP 运算、874M 全参数前后向／一步更新、CPU及官方控制图对照、版本与失败证据，分开记录 fused／缓存缺口。
- [2026-11-03：词边界夹具与流式增量](2026-11-03-词边界夹具与流式增量.md) — 关键夹具逐步解释，独立审核候选、有界中文政策、真实 tokenizer 证据与质量反例；新版本保留旧交付。
- [2026-11-03：固定词边界数据管线第 0 步](2026-11-03-固定词边界数据管线第0步.md) — 可运行代码、小样例与 30 项实际测试；明确离线／流式、EOF、对齐、来源、划分和质量覆盖边界。
- [2026-11-03：主干合并与训练数据分支](2026-11-03-主干合并与训练数据分支.md) — 合入远端 v1.2 研究，保留原文与两侧讨论，训练数据准备从合并后基线开始。
- [2026-11-03：权重空间编程对 B 研究的启示与下一步](2026-11-03-weight-space-programming-and-B-research.md) — v1.2 原文保真归档；复核解析器、随机对照与 27B 压缩边界，提出状态干预、真实 RETURN、学生迁移及单级/多级公平比较。
- [2026-11-03：句子粒度语言模型与 Meta 后续](2026-11-03-句子粒度语言模型与Meta后续.md) — 一手论文与固定代码／资产核查；预测对象、句内生成、反馈、结果边界及 B 接口对照。
- [2026-11-02：H-Net 权重下载与层级码率探针](2026-11-02-HNet权重下载与层级码率探针.md) — 原权重 CPU 路由观测、等长冗余对照与公开记忆／模块接口核查；有完整数据和执行边界。
- [2026-11-02：H-Net 与 v1.2 比较及后续](2026-11-02-HNet与v1.2比较及后续.md) — 核对公开架构、训练退化与复现交付；不把相对公开描述的差别当成与 Cartesia 内部系统不同的证据，保留新效果与相关工作。
- [2026-11-02：BLT 后续与直接 latent 语言建模](2026-11-02-BLT后续与latent预测.md) — 核查原架构与后续；补齐 H-Net 的结构层级、参数及从零／迁移实验，按用户澄清修订 F 逐轮剥离与 Bolmo 的有限类比。
- [2026-11-02：v1.2 分支与权重空间编程接续](2026-11-02-v1.2分支与权重空间编程接续.md) — 固定分支与来源，接续参考规约训练、有限规则编译边界、批量前向反馈预算及状态干预优先级。
- [2026-10-06：合成数据生成环境选型](2026-10-06-合成数据生成环境选型.md) — 核查 Qwen 候选与 Windows/AMD 部署路径；用户已要求下载 35B MoE Q8，记录固定 revision、校验值及执行状态。未部署推理引擎、未实测。
- [2026-09-25：项目起点](2026-09-25-项目起点.md) — 项目方法与初始开放问题。
- [2026-09-25：从 optimal mask 到 latent 工作记忆](2026-09-25-optimal-mask-to-latent-memory.md) — 分享对话的脉络、最近问题和待验证分歧。
- [2026-09-29：从 World Labs 到层次化可写记忆](2026-09-29-world-labs-to-hierarchical-memory.md) — 新分享对话的主要转折、架构假设与失败条件。
- [2026-09-29：层次化记忆的可行性与 roadmap](2026-09-29-hierarchical-memory-feasibility-roadmap.md) — 技术证据、KV 与语义层级等概念修订、候选路线、分阶段验证和停止条件。
- [2026-09-29：inf_context_llm 与 MASA 设计评估](2026-09-29-inf-context-and-masa-review.md) — 修订研究起点，以双流直接读出和可变状态的一致性继续推进。
- [2026-09-29：fork MASA 设计基线](2026-09-29-masa-fork.md) — 导入上游原版设计，确定本项目的接续位置与版本来源。
- [2026-09-29：MASA 的范围与动态计算](2026-09-29-masa-scope-and-dynamic-computation.md) — 独立目标、执行边界与候选总体架构，修订下一步的优先级。
- [2026-09-29：动态递归的训练脚手架](2026-09-29-recurrent-training-scaffolds.md) — 区分语义示范与结构约束，分析算子和控制器的共同启动难题及可证伪的分阶段候选路线。
- [2026-09-30：模块池、序列路由与多粒度输入处理](2026-09-30-module-pool-routing-and-multirate-reading.md) — 将算子组合、输入粒度和专家扩容分开；找到 MoM 的直接先例并修订训练前提。
- [2026-10-02：层深、语义抽象与输出阶段](2026-10-02-层深语义与输出阶段.md) — 核查 decoder-only 模型的逐层证据，区分语义可读性、远距因果贡献和输出适配。
- [2026-10-03：可逆层、语义状态与输出重建](2026-10-03-可逆层与语义瓶颈.md) — 核查可逆先例与信息约束，并因缺乏独有收益，暂缓将底顶层互逆作为架构硬约束。
- [2026-10-03：分离读写路径与生成反馈](2026-10-03-分离读写路径与生成反馈.md) — 定义共享核心的 READ/WRITE 与生成写回候选；预训练起点经用户质疑后已修订，W 保留为条件性的后续实验。
- [2026-10-03：统一自回归预训练与读写分工](2026-10-03-统一自回归预训练与读写分工.md) — 给出全 token 因果分解与防泄漏例子；固定分组未解决语义层级或逐层生长，现保留为分析与对照。
- [2026-10-03：增量训练与层级结构的范围修订](2026-10-03-增量分层训练与层级生长.md) — 撤回把增量误解为一层起步、逐层增深的建议；保留相关研究的适用边界。
- [2026-10-03：预训练模型的渐进式部件替换](2026-10-03-预训练模型的渐进式部件替换.md) — 从有状态计算的消费者接口推演替换；生成路径利用已有中高层状态，要求旧计算关闭后连续生成与读写切换仍正常。

- [2026-10-06：B⁻ 层次调用、Lookback 与训练监督协议 v0.1](../B_minus_lookback_supervision_protocol_v0.1.md) — v1.1 之后的阶段性设计记录；提出 scope 调用、双侧 Lookback 与事件对齐监督，待验证稳定 ABI 和冻结旧 B。

## 续接方式

开始新话题时，先读与主题相关的记录；讨论后更新该记录或创建新记录，并在这里增加链接与一句摘要。修正旧观点时同步改动其状态描述。
