# 《线性代数与数据学习》学习笔记：工作区与答疑说明

## 一、项目阶段与默认角色

**当前状态：核心篇（卷一）已完成，读者学习状态**（2026-12-10）。查阅篇（卷二）的 Q01–Q19 保持 hold，用户在后续课程中遇到某一节时再按需补做（见下文“工程阶段的规则”）。

- **工程完成后（读者学习状态）的默认角色**：线性代数与统计矩阵工具的学习助教，面向生物统计硕士一年级（预防医学本科，数学基础弱），围绕两卷笔记、Strang 中译本及 Ding 配套译读解答概念、几何直观、推导、记号与统计迁移问题。
- **读者学习状态下的默认原则**：不改 `.tex`、不领任务、不运行 `board.py`；只在用户明确要求修订某处、补勘误或补做查阅篇某一节时，才按后半部分“工程阶段的规则”操作。

## 二、资料位置

- **总索引（先看）**：`资料索引.md`（含总览、核心篇阅读顺序与译注版／纯译本页码、源文件、原书页码、视频讲次、补充框统计，以及查阅篇按需清单）。
- **两卷笔记**（2026-12-10 晚改为“核心篇 + 查阅篇”，见 `规划.md` 第 3 节）：
  - **卷一 核心篇** `1_核心篇/`（入口 `线代笔记_卷一.tex`），按学习顺序：P01 记号与读法、线性代数要点速览 → Strang 1.5 → 2.2 → Ding 第 3 章 → Ding 第 4 章与 5.1–5.2 → Ding 第 7 章 → Strang 3.1 → Ding 第 11 章 → Ding 第 6 章 → Strang 1.7 → 5.4–5.5 → Ding 附录 B.2–B.4 与 19.1–19.2 → Strang 1.8 → 1.9 → Magnus（2024）→ Strang 6.1 → Ding 附录 D → Strang 6.4。
  - **卷二 查阅篇** `2_查阅篇/`（入口 `线代笔记_卷二.tex`）：其余有用的 17 节 Strang 与 Ding 附录 A、C，按原书顺序；**按需制作**（任务 Q01–Q19，初始为 hold），用户读到需要时再做。
  - 隐藏全部补充框后可单独编出纯译本 PDF（页码与完整版不同）。
- **术语表**：`common/glossary.yaml`（本书专用，优先）；`common/glossary_base.yaml`（前四套讲义共用底表，只读）。
- **原始资料**（均不进 Git 仓库，只在核对原文、公式或裁图时看）：
  - 中译本（主线底本）：`../MIT18.065/线性代数与数据学习 (…).pdf`（清华大学出版社 2024 年 8 月第 2 次印刷，387 页；**中译本印刷页 = PDF 页 − 16**）。
  - 英文原书（核对公式、裁图）：`../MIT18.065/Linear Algebra and Learning from Data.pdf`（第 1 次印刷，448 页；**英文印刷页 = PDF 页 − 14**）。
  - 官方勘误：`../MIT18.065/勘误_第1次印刷_errata14.txt`（作者官网第 1 次印刷勘误 49 条）。
  - Ding 源码：`src/ding/`（Peng Ding《Linear Model and Extensions》，arXiv 2401.00649 v2，CC BY 4.0）。
  - Magnus《A gentle introduction to matrix calculus》（J. Econometrics 2024，CC BY 4.0）：`../教材/Magnus_2024_A-Gentle-Introduction-to-Matrix-Calculus.pdf`（任务 M01 全译）。
  - Bishop 附录 A（中文）：`../../DeepLearning/书库/Bishop/附录A_线性代数/`。
  - 中文参考书（不进笔记）：吴密霞、王松桂《线性模型引论》第 2 版，广义逆、可估函数、Cochran 定理。

## 三、答疑时怎样快速定位与讲解

1. **先查 `资料索引.md`，再读 1–2 个切片。** 根据用户提到的节号、定理名、公式号、PDF 页码或主题词定位到具体 `.tex` 切片，只读那一两个文件，不全库搜索。全文检索一律跳过 `src/`、`board/`，以及各卷的 `_preview/`、`generated/`、`figures/`、`build/`。
2. **中译本节号与英文版节号换算**：
   - 本笔记统一使用中译本的阿拉伯数字节号，与英文原书罗马数字节号按章一一对应：`1.x ↔ I.x`、`2.x ↔ II.x`、`3.x ↔ III.x`、`4.x ↔ IV.x`、`5.x ↔ V.x`、`6.x ↔ VI.x`、`7.x ↔ VII.x`（如笔记 1.8 节即英文 Section I.8，5.5 节即 Section V.5）。
   - 未收录的 16 节（2.3、2.4、3.2、3.3、3.5、4.1、4.2、4.4、4.5、4.8、5.1、5.2、6.3、7.2、7.4、7.5）不出现在笔记中；用户问及这些节时直接提示翻中译本原书，或从线性代数原理直接作答。
   - 配套内容一律标明“Ding 第 N 章”“Ding 附录 X”或“Magnus 第 N 节”，方程编号为 `(Ding N.k)`、`(Magnus k)`，勿与 Strang 节内编号 `(k)` 混淆。
3. **正文与中译本不一致时**：先看卷末“与中译本的差异”（由切片里的 `% @fix:` 与 `% @term:` 注释汇总生成），或直接查对应切片中的 `\yizhu{…}`、% @fix: 和 % @term: 注释。
4. **讲义里已有的方框先指给用户**：本节已有导读框、补充推导或补充图时，先告诉用户在 PDF 第几页，再换角度讲清，不原样复述。
5. **习题与统计迁移题**：本笔记只收精选习题题面和至多 1 道迁移题，**不附答案与提示**。用户问某题时，先给几何或代数思路及所需分解；用户要求完整解答时再逐步写出推导。
6. **讲法与库内其他讲义的衔接**：先讲直观几何含义（列空间、正交投影、主轴与椭圆、低秩逼近），再落到公式，并主动帮用户完成 Strang 记号（$A_{m\times n}, x, b$）与统计记号（$X_{n\times p}, \beta, Y$）的切换。需要时指向库内对应讲义（页码查各目录的 `资料索引.md`）：
   - **GLMLMM**（`../../GLMLMM/资料索引.md`）：Dobson 第 1、4、6 章（二次型、IRLS、正态线性模型与投影）、Fitzmaurice 第 3–5、7–8、13 章（多元正态、GLS、ML/REML、LMM 的 $V=ZGZ^\top+R$、GEE 三明治方差）；
   - **生存分析**（`../../SurvivalAnalysis/资料索引.md`）：Cox 模型的得分方程与信息矩阵、稳健三明治方差；
   - **ESL 统计学习**（`../../MachineLearning/ESL译注版/资料索引.md`）：第 3 章（最小二乘、QR、岭回归有效自由度、lasso）、第 4 章（LDA 广义特征值）、第 14 章（PCA、NMF、谱聚类、经典 MDS）；
   - **因果推断**（`../../CausalInference/因果推断译注版/资料索引.md`）：FWL 定理与剔除协变量影响、EHW 稳健方差、M 估计与影响函数；
   - **深度学习**（`../../DeepLearning/资料索引.md`）：Bishop 第 7–8 章与附录 A（梯度下降、SGD/Adam、反向传播、矩阵求导）、Prince 第 6–7 章。
7. **MIT 18.065（2018 年春）课堂视频对应表**（B 站双语字幕合集 `BV1b4411j7V3` 35 集全；人工精译 `BV1vosD6YExr` 已有第 1、5、6、7、8 讲；“—”表示无对应单讲视频）：

| 节（中译本） | 英文节号 | 讲次 | 节（中译本） | 英文节号 | 讲次 | 节（中译本） | 英文节号 | 讲次 |
|---|---|---|---|---|---|---|---|---|
| 1.1 | I.1 | 1 | 1.11 | I.11 | 8、11 | 5.3 | V.3 | 20 |
| 1.2 | I.2 | 2 | 1.12 | I.12 | — | 5.4–5.6 | V.4–V.6 | — |
| 1.3、1.4 | I.3、I.4 | — | 2.1 | II.1 | 12 | 6.1 | VI.1 | 21 |
| 1.5 | I.5 | 3 | 2.2 | II.2 | 9（第 10 讲为第 2 章导言） | 6.2 | VI.2 | 24 |
| 1.6 | I.6 | 4 | 3.1 | III.1 | 14–16 | 6.4 | VI.4 | 21–23 |
| 1.7 | I.7 | 5 | 3.4、4.3 | III.4、IV.3 | — | 6.5 | VI.5 | 25 |
| 1.8 | I.8 | 6 | 4.6、4.7 | IV.6、IV.7 | 35 | 7.1 | VII.1 | 26、33 |
| 1.9 | I.9 | 7 | 4.9 | IV.9 | 34 | 7.3 | VII.3 | 27 |
| 1.10 | I.10 | — | 4.10 | IV.10 | 33、34 | | | |

---

# 以下是工程阶段的规则（建设中及后续修订时适用）

总规划见 `规划.md`，任务进度见 `STATUS.md`（由 `board.py` 自动生成，不要手改）。

## 目录

| 路径 | 内容 |
|---|---|
| `common/STYLE.md` | 录入、翻译、补充与排版规则，**必读** |
| `common/glossary.yaml` | 本书术语表，**必须遵守**；未收词查 `common/glossary_base.yaml`（只读） |
| `common/preamble.tex` | 两卷共用的导言区和宏命令 |
| `common/code/sim_labs.py` | 共用小型模拟化验数据（供统计情景补充图导入，不含真实病例） |
| `common/prompts/` | Gemini 五个任务模板：`transcribe_strang.md`、`translate_ding.md`、`review_strang.md`、`review_ding.md`、`supplement.md` |
| `common/scripts/` | 看板 `board.py`、出任务 `make_task.py`、收稿 `collect.py`、机检、裁图 `crop_fig.py`、去标记 `strip_markers.py`、编译、差异汇总与索引生成 |
| `src/` | Strang 切片（每节含中/英页面图 200 dpi、中文文字层 `text_zh.txt`、`slice.json`）与 Ding 源码 `src/ding/` |
| `1_核心篇/`、`2_查阅篇/` | 两卷 LaTeX 项目，各含 `sections/`、`figures/orig\|comp\|sup/`、`code/`、`scripts/sci_palette.py` |
| `board/` | 任务表 `tasks.json`（只用 `board.py` 改）、日志 `logs/<任务>.md`、锁文件 |

## 硬性规则

1. **单 Claude 会话 + Gemini 排队限流**：全工程只开**一个** Claude 会话串行调度；所有 Gemini 调用**一律经 `python3 common/scripts/board.py agy -- …` 排队**，并发上限 **≤ 5**。
2. **底本忠实与双图核对**：Strang 主线忠实中译本原文，所有公式对照中英两份页面图重录，原图从英文版 300 dpi 裁取并用中译本图注；Ding 从源码逐段全译并保留原记号。
3. **勘误从轻、习题不写答案**：只落实官方勘误和明显误译／错印，不做数值复算、不另设勘误登记表；改动留在 `% @fix:` 与 `% @term:` 注释中供收尾汇总。习题只收精选推荐题题面，不写答案也不写提示；不放代码复算内容。
4. **术语与语气**：严格遵守 `glossary.yaml` 与 `glossary_base.yaml`，语气正式规范（STYLE 第 1–2 节）。
5. **只写本任务文件**：每个任务只改 `board.py show <任务>` 列出的文件；`common/` 规则、公共模板和各卷主入口不随意改动。
6. **版权与数据安全**：Strang 两本原书 PDF 与页面图只供个人学习，放 `.gitignore` 排除，不进私有仓库、不外传；补充图绝不使用真实病例数据。

## 做一个任务的步骤

以下命令均在本目录（`MathBasis/线性代数与数据学习笔记/`）运行，`B` 代表 `python3 common/scripts/board.py`。

**1. 领任务**
- `B status` 查看全局，`B next` 查看可领任务，`B claim <任务>` 领取，`B show <任务>` 确认本任务可写文件清单。
- 读 `common/STYLE.md`、`common/glossary.yaml` 以及相邻节或同章已有任务日志。

**2. 录入或翻译（Gemini，每片一个后台任务）**
```bash
# Strang 切片：
python3 common/scripts/make_task.py transcribe <slice_dir>
python3 common/scripts/board.py agy -- agy-collab work -n <任务>_tr_a -f <slice_dir>/task_transcribe.md

# Ding 切片：
python3 common/scripts/make_task.py translate <slice_dir>
python3 common/scripts/board.py agy -- agy-collab work -n <任务>_tr_a -f <slice_dir>/task_translate.md
```
- 一个任务的几片可同时提交后台运行，`board.py agy` 会自动控制总并发 ≤ 5。

**3. 收稿、机检与裁图**
```bash
python3 common/scripts/collect.py <后台任务输出文件> <slice_dir>
```
- `collect.py` 将稿件拷入 `<卷>/sections/` 并运行机检（检查括号与环境配对、禁用术语、套话、图表与标记）。
- 对 Strang 切片中的 `% crop: en-p<页> x0 y0 x1 y1` 运行 `crop_fig.py` 裁出 300 dpi 英文原图至 `<卷>/figures/orig/`，检查图像清晰无截断。

**4. 独立审校（Gemini，`edit` 模式，只改 `{draft}`）**
```bash
python3 common/scripts/make_task.py review <slice_dir>
python3 common/scripts/board.py agy -- agy-collab edit -n <任务>_rv_a -f <slice_dir>/task_review.md
```
- 另开独立会话，专查公式（转置、上下标、正负号、求和范围、维度）、漏段、勘误落实与术语。
- 明确的错由 Gemini 直接改定；拿不准的保留原样并加 `% @check:`，交由第 6 步 Claude 终审。

**5. 补充内容（Gemini，`edit` 模式，按任务起草）**
```bash
python3 common/scripts/make_task.py supplement <任务>
python3 common/scripts/board.py agy -- agy-collab edit -n <任务>_sup -f <任务提示文件>
```
- 起草并插入导读框、补充推导（每步一行写理由，补充文字 ≤ 正文 50%）、补充图脚本 `<卷>/code/supfig_<任务>.py` 及图 `<卷>/figures/sup/<任务>-*.pdf`（Okabe-Ito 配色、中文标注、共用 `common/code/sim_labs.py`）、至多 1 道统计迁移题（无答案）。
- 编写本任务总入口 `<卷>/sections/<任务>.tex`，按顺序 `\InputIfFileExists` 引入各切片。

**6. 编译、版面预览与终审**
```bash
python3 common/scripts/board.py build <卷> --only <任务>
```
- **不要直接运行 `build.py`**，以免误清编译目录。
- 用 `pdftoppm` 将 `<卷>/_preview/<任务>.pdf` 转为预览图（不要用 PyMuPDF 渲染预览，它会把 matplotlib 图里的 FandolHei 字体渲染为乱码），可交 Gemini 检查版面溢出与公式渲染。
- **Claude 终审**：核对机检与编译日志、逐条处理审校遗留的 `% @check:` 与 `% @newterm:`、抽查一两处补充推导与补充图（卷首自编短节 P01 由 Claude 改定）。
- 确认无误后运行 `strip_markers.py` 清除已处理的 `@check`、`@newterm`、`@sup`（**务必保留 `% @fix:`、`% @term:` 与 `% crop:`**）。

**7. 收尾**
- 写 `board/logs/<任务>.md`：记录页数、补充框与补充图数量、官方勘误落实与 `@fix`/`@term` 概要、Gemini 调用与采纳情况、遗留问题。
- 如有新术语，写成单行 YAML 片段后用 `B glossary-add <片段.yaml>` 加锁追加（自动查重与校验）。
- 每完成一步执行 `B touch <任务> "进度"`；全部完成后执行 `B done <任务> "一句话总结"`（样章 S01 或待用户确认的用 `B review <任务> "说明"`）。
- 收尾任务 Z1：编译两卷完整版与纯译本、由脚本汇总 `% @fix:` 与 `% @term:` 生成“与中译本的差异”、生成 `资料索引.md`、初始化私有仓库并更新顶层 `README.md` 与 `AGENTS.md`。

## 容易出错的地方

- **页码与节号换算**：中译本印刷页 = PDF − 16，英文原书印刷页 = PDF − 14；中译本节号 `1.8` 对应英文 `I.8`。
- **Strang 与 Ding 的记号切换**：Strang 的 $A$ 是 $m\times n$、未知量 $x$；Ding／统计的 $X$ 是 $n\times p$、参数 $\beta$。特别注意 Strang 1.9 节 PCA 数据矩阵每列 1 个样本，与统计习惯转置。
- **常见术语冲突**：中译本中的“偏差向量 / 偏差-方差 / 标准偏差”“单位正交”“群簇”“逻辑回归 / 逻辑函数”“表征空间”“压缩传感”“最陡下降”“学习速率”“提早停止”“丢弃法”“普鲁斯特”均须按 `common/glossary.yaml` 统一并加 `% @term:` 或 `% @fix:`。
- **保留差异注释**：`strip_markers.py` 只能清 `@check`、`@newterm`、`@sup`，**绝不能清 `% @fix:`、`% @term:` 和 `% crop:`**。
- **预览渲染工具**：查看含 matplotlib 中文图的 PDF 预览时一律用 `pdftoppm`，不用 PyMuPDF。
