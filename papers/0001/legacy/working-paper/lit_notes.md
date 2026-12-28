# 文献笔记与引用建议（lit_notes.md）

> 对应论文：《终点覆盖不等于路径安全：财报周期、多频信息与五日风险区间共形预测》
> 生成日期：2026-12-18；配套文件：[paper/refs.bib](refs.bib)（36 条，已通过 BibTeX 编译测试）。

## 0. 状态与统计

- **核心条目**：36 条（28 篇 article、6 篇 inproceedings、1 部 book、1 份 techreport）。
- **命名规则**：第一作者姓氏（或机构）+ 年份 + 短标题，全小写；如 `romano2019conformal`、`gibbs2021adaptive`、`bostrom2020mondrian`。
- **主题覆盖**：共形预测与 CQR（5）、在线/非平稳与 Mondrian/分组共形（4）、分位数回归与区间/风险评价（4）、高频波动率/HAR/跳跃/隔夜（5）、财报与披露周期（4）、路径风险与首次穿越（3）、生存/竞争风险/依赖稳健推断（6）、预测比较/MCS/机器学习（3）、风险管理/波动率目标（1）、共形预测金融应用（1）。
- **编译验证**：在 `/tmp/bibtest` 用 `pdflatex` + `bibtex`（`plain` 样式）对 `refs.bib` 全量 `\nocite{*}` 测试通过：BibTeX 退出码 0、无 warning/error，`.bbl` 共 36 个 `\bibitem`，括号平衡、必填字段齐全、无重复 key。另在 `/tmp/bibtest3` 用与 `main.tex` 一致的 `ctexart` + `natbib` + `unsrtnat` + XeLaTeX 测试同样通过（36 个 `\bibitem`，BibTeX 退出码 0，无 warning/error）。
- **写作范围**：本文件仅含文献整理与引用建议，不含论文正文。

---

## 1. 按论文章节的引用建议

### 1.1 引言（问题提出：终点覆盖 ≠ 路径安全）

建议引用 8 条：

- `bakshi2010first`：点明“首次穿越/区间内风险（intra-horizon risk）”与终点风险不同，直接支撑“终点覆盖不等于路径安全”的命题。
- `broadie1997continuity`：说明离散监控与连续监控的首次穿越概率存在系统差异，为 5 分钟离散监控与连续/反射基准的对照提供依据。
- `geman1996pricing`：双边障碍（上下界同时存在）的定价与生存问题，对应本文同时设置上、下边界的路径安全区间。
- `bracher2021evaluating`：区间评分（interval score）是评价区间预测的标准工具；只报终点覆盖率无法揭示路径风险。
- `gibbs2021adaptive`：分布漂移下的自适应共形推断（ACI），说明固定校准窗在非平稳市场中可能失效。
- `bostrom2020mondrian`：Mondrian 分组共形回归，是本文 Event-Mondrian 校准的直接方法学来源。
- `savor2016earnings`：财报公告期存在显著的风险溢价/系统性风险，支持按财报周期状态（Quiet/Due/Post）分层校准。
- `griffin2003got`：10-K/10-Q 在 EDGAR 上的披露时点本身会引起市场反应，支持以 SEC 财报日历而非仅公告日定义事件窗口。

### 1.2 文献综述

**(a) 共形预测与 CQR（7 条）**：`vovk2005algorithmic`（共形预测与交换性基础，含 Mondrian 思想源头）、`lei2018distribution`（分割共形回归与有限样本边际覆盖）、`romano2019conformal`（CQR：将分位数回归与共形校准结合，本文 NormCQR 的母方法）、`chernozhukov2021distributional`（分布型共形：对整条分布/函数做共形，路径上确界校准的理论近亲）、`barber2023conformal`（交换性失效时的覆盖缺口刻画）、`gibbs2021adaptive`（ACI）、`zaffran2022adaptive`（时间序列的自适应共形预测与学习率分析）。

**(b) 分组/条件覆盖与金融应用（3 条）**：`barber2021limits`（分布无关的逐点条件覆盖不可能性，论证为何应做“事件状态级”而非逐点条件校准）、`bostrom2020mondrian`（Mondrian 共形回归）、`wisniewski2020application`（共形区间用于做市商外汇净头寸预测，金融场景先例）。

**(c) 高频波动率、HAR、跳跃与隔夜（5 条）**：`andersen2003modeling`（已实现波动率 RV）、`barndorff2004power`（双幂变差与跳跃识别）、`corsi2009simple`（HAR-RV 长记忆近似，本文 `har_tot_d/w/m` 的基础）、`lou2019tug`（隔夜与日内收益的定价差异，支持隔夜步与 `ov_vol` 特征）、`riskmetrics1996`（EWMA 方差与 VaR 基准，对应 B1_EWMA_t）。

**(d) 财报、披露周期与事件研究（4 条）**：`ball1968empirical`（盈余信息与盈余公告后漂移的起点）、`bernard1989post`（PEAD：延迟反应或风险溢价）、`savor2016earnings`（公告期风险溢价与系统性风险）、`griffin2003got`（10-K/10-Q EDGAR 披露的市场反应与披露时点）。

**(e) 路径风险、首次穿越与生存分析（6 条）**：`broadie1997continuity`（离散障碍连续性修正）、`geman1996pricing`（双边障碍）、`bakshi2010first`（首次穿越概率、跳跃与区间内风险）、`kaplan1958nonparametric`（KM 生存曲线）、`cox1972regression`（Cox 比例风险）、`fine1999proportional`（Fine–Gray 竞争风险子分布风险）。

### 1.3 数据与样本构建

建议引用 7 条：`griffin2003got` 与 `savor2016earnings`（以 10-K/10-Q 披露日与财报公告期定义事件日历与事件窗口）、`lou2019tug`（隔夜收益的拆分与经济含义，支撑 `ov_vol`/隔夜步）、`andersen2003modeling`、`barndorff2004power`、`corsi2009simple`（5 分钟收益构造 RV、跳跃比与 HAR 特征）、`riskmetrics1996`（EWMA 方差基准与风险度量口径）。

### 1.4 方法

**(a) 区间预测、CQR、ACI 与 Event-Mondrian（8 条）**：`koenker1978regression`（分位数回归/弹球损失）、`romano2019conformal`（CQR）、`lei2018distribution`（分割共形）、`gibbs2021adaptive`（ACI）、`bostrom2020mondrian`（Event-Mondrian 分组校准）、`barber2021limits`（为何只能做分组/近似条件覆盖）、`chernozhukov2021distributional`（路径上确界共形的分布型理论对照）、`zaffran2022adaptive`（自适应共形的学习率与时间序列适用性）。

**(b) 路径安全、生存与竞争风险（8 条）**：`broadie1997continuity` 与 `geman1996pricing`（路径边界/双边障碍的理论基准）、`bakshi2010first`（首次穿越概率与 intra-horizon risk 的度量思想）、`kaplan1958nonparametric`（KM 基准）、`cox1972regression`（Cox PH 风险模型）、`fine1999proportional`（先下破 vs 先上破的竞争风险）、`uno2011c`（Uno IPCW C-index）、`graf1999assessment`（IPCW Brier/IBS）。

**(c) 区间/预测评价、依赖稳健推断与机器学习（7 条）**：`engle2004caviar`（DQ 动态分位数检验，对应路线 A 的 50 组 DQ 检验）、`bracher2021evaluating`（IS/PathIS 的 interval score 定义）、`gneiting2007strictly`（严格恰当评分规则）、`diebold1995comparing`（DM 成对检验）、`hansen2011model`（MCS 模型置信集）、`driscoll1998consistent`（Driscoll–Kraay 空间 HAC，用于 Cox 推断）、`ke2017lightgbm`（LightGBM 分位数回归树）。

### 1.5 实证结果

**(a) 终点区间、校准与模型比较（8 条）**：`bracher2021evaluating` 与 `gneiting2007strictly`（IS 口径与评分理论）、`engle2004caviar`（DQ 检验结果）、`diebold1995comparing`（DM-HAC 成对损失差）、`hansen2011model`（MCS 筛选）、`bostrom2020mondrian` 与 `gibbs2021adaptive`（Event-Mondrian 与 ACI 的覆盖表现对比）、`savor2016earnings`（Event_Due 期间风险升高的经济解释）。

**(b) 路径安全、生存与竞争风险（8 条）**：`bakshi2010first`（终点越界率 vs 路径触界率的概念对照）、`broadie1997continuity`（离散监控下的路径安全与 ABM 反射基准）、`geman1996pricing`（双边路径边界）、`uno2011c` 与 `graf1999assessment`（Uno C、IBS/BSS 评价）、`fine1999proportional`（先下破/先上破的竞争风险 CIF）、`cox1972regression`（协变量风险比）、`driscoll1998consistent`（重叠窗口下的稳健推断）。

**(c) 机制、安慰剂与组合经济价值（5 条）**：`savor2016earnings` 与 `griffin2003got`（财报周期效应的机制解释）、`moreira2017volatility`（波动率目标/逆波动率组合的经济价值）、`barber2021limits`（条件覆盖局限与分组校准的边界）、`wisniewski2020application`（共形区间在金融风控中的落地参照）。

### 1.6 结论与局限

建议引用 8 条：`bakshi2010first` 与 `broadie1997continuity`（重申路径风险与离散监控差异）、`barber2023conformal`（非交换性下的覆盖保证边界）、`barber2021limits`（为何不能宣称逐点条件覆盖）、`gibbs2021adaptive` 与 `zaffran2022adaptive`（在线校准的适用条件与超参敏感性）、`moreira2017volatility`（经济价值的外推限度）、`wisniewski2020application`（金融应用与未来工作）。

---

## 2. 逐条核心观点与与本文关系（36 条）

### 2.1 共形预测基础与 CQR

- `vovk2005algorithmic`（Vovk, Gammerman & Shafer, 2005, Springer）：系统建立共形预测的交换性框架、有效性与 Mondrian 条件版本；本文所有共形校准与分组校准的理论总源头。
- `lei2018distribution`（Lei et al., 2018, JASA）：给出分割共形回归的有限样本边际覆盖与效率性质；本文滚动/尺度归一化共形校准的直接基础。
- `romano2019conformal`（Romano, Patterson & Candès, 2019, NeurIPS）：先用分位数回归拟合条件分位数，再用共形残差校准区间（CQR），兼顾自适应宽度与覆盖；本文 NormCQR 与 Event-Mondrian CQR 的母方法。
- `chernozhukov2021distributional`（Chernozhukov, Wüthrich & Zhu, 2021, PNAS）：将共形方法从点预测扩展到整条分布/函数（分布型共形）；为把“终点区间”提升为“路径上确界区间”提供理论类比。
- `barber2023conformal`（Barber et al., 2023, Ann. Stat.）：在交换性失效（如时间依赖、分布漂移）时刻画共形覆盖的偏差与稳健性；支撑本文对非平稳时间序列中名义覆盖≠实际覆盖的讨论。

### 2.2 在线/非平稳共形与 Mondrian 分组校准

- `gibbs2021adaptive`（Gibbs & Candès, 2021, NeurIPS）：提出 ACI，用在线梯度更新显著性水平 α_t，在分布漂移下维持长期覆盖；本文 ACI_NormCQR 轨道直接实现。
- `zaffran2022adaptive`（Zaffran et al., 2022, ICML）：分析 ACI 学习率在时间序列依赖下的效率，并提出 AgACI 等自适应改进；用于说明 ACI 超参选择与时间序列适用性。
- `barber2021limits`（Barber et al., 2021, Information and Inference）：证明分布无关的精确逐点条件覆盖在有限样本下一般不可能；为本文退而采用“事件状态级”分组校准（Event-Mondrian）提供理论依据。
- `bostrom2020mondrian`（Boström & Johansson, 2020, COPA/PMLR 128）：将 Mondrian 分组思想用于共形回归，按类别/组别分别校准；Event-Mondrian 的直接方法学来源。

### 2.3 分位数回归与区间/风险评价

- `koenker1978regression`（Koenker & Bassett, 1978, Econometrica）：提出分位数回归与弹球损失，给出估计与渐近性质；CQR、LightGBM 分位数目标与区间预测的统计基础。
- `gneiting2007strictly`（Gneiting & Raftery, 2007, JASA）：系统阐述严格恰当评分规则与预测评价；为 IS、pinball loss 等损失选择提供理论依据。
- `bracher2021evaluating`（Bracher et al., 2021, PLOS Comput. Biol.）：将 Winkler 区间评分推广到多分位点/区间格式，并给出加权区间评分；本文 IS 与 PathIS 的直接计算口径。
- `engle2004caviar`（Engle & Manganelli, 2004, JBES）：提出 CAViaR 与动态分位数（DQ）检验，检验 VaR/区间预测的动态条件覆盖；对应路线 A 的 50 组 DQ 检验。

### 2.4 高频波动率、HAR、跳跃、隔夜与 EWMA

- `andersen2003modeling`（Andersen et al., 2003, Econometrica）：用高频日内收益构造已实现波动率并建立 forecasting 框架；本文多频波动率特征的起点。
- `barndorff2004power`（Barndorff-Nielsen & Shephard, 2004, J. Fin. Econometrics）：提出幂变差/双幂变差，分离连续波动与跳跃；支撑 `har_jump`、`jump_ratio_w` 等跳跃特征。
- `corsi2009simple`（Corsi, 2009, J. Fin. Econometrics）：HAR-RV 用日/周/月已实现波动率近似长记忆；本文 `har_tot_d/w/m` 等 HAR 特征的直接来源。
- `lou2019tug`（Lou, Polk & Skouras, 2019, JFE）：隔夜与日内收益具有不同定价含义与投资者结构；支撑隔夜收益/隔夜方差占比特征与隔夜步在首次突破中的重要性。
- `riskmetrics1996`（J.P. Morgan & Reuters, 1996, Technical Document, 4th ed.）：EWMA 方差与 VaR 的业界标准；对应 B1_EWMA_t 基准与 B1_EWMA_t 区间。

### 2.5 财报、披露周期与事件研究

- `ball1968empirical`（Ball & Brown, 1968, JAR）：盈余信息在公告后被市场逐步吸收（PEAD 的起点）；说明财报周期信息为何可能持续影响 5 日收益路径。
- `bernard1989post`（Bernard & Thomas, 1989, JAR）：系统记录 PEAD 并讨论“延迟反应 vs 风险溢价”；为财报周期效应提供经典解释。
- `savor2016earnings`（Savor & Wilson, 2016, JF）：财报公告期承担系统性风险并伴随公告溢价；支持 Event_Due 状态风险上升的设定。
- `griffin2003got`（Griffin, 2003, Rev. Account. Stud.）：10-K/10-Q 在 EDGAR 上的披露时点本身引发投资者反应，且与盈余公告并不完全重合；支持以 SEC 财报日历（而非仅公告日）构造事前事件状态。

### 2.6 路径风险、首次穿越与障碍

- `broadie1997continuity`（Broadie, Glasserman & Kou, 1997, Math. Finance）：给出离散监控障碍期权的连续性修正，量化离散监控 vs 连续监控的偏差；对应本文 5 分钟离散监控与 ABM 反射基准的差异。
- `geman1996pricing`（Geman & Yor, 1996, Math. Finance）：用概率方法刻画双边障碍（double-barrier）期权的定价与对冲；对应本文同时设置上、下边界的路径安全区间。
- `bakshi2010first`（Bakshi & Panayotov, 2010, JFE）：在跳跃模型下计算首次穿越概率并度量区间内风险（intra-horizon risk）；是“终点风险 ≠ 路径风险”的直接金融学文献。

### 2.7 生存分析、竞争风险与依赖稳健推断

- `kaplan1958nonparametric`（Kaplan & Meier, 1958, JASA）：KM 乘积限估计处理删失生存时间；本文路径生存曲线的非参数基准。
- `cox1972regression`（Cox, 1972, JRSS-B）：Cox 比例风险模型及其部分似然；用于首次突破风险的协变量分析。
- `fine1999proportional`（Fine & Gray, 1999, JASA）：竞争风险下的子分布比例风险模型与 CIF；用于“先下破 vs 先上破”的竞争风险分析。
- `uno2011c`（Uno et al., 2011, Stat. Med.）：提出 IPCW 加权的 Uno C-index，在删失下评估风险排序；路线 B 的生存判别指标。
- `graf1999assessment`（Graf et al., 1999, Stat. Med.）：提出 IPCW 加权时间依赖 Brier 评分与 IBS，评估生存预测校准；路线 B 的 BSS/IBS 口径来源。
- `driscoll1998consistent`（Driscoll & Kraay, 1998, REStat）：空间相关面板数据的 Driscoll–Kraay HAC 协方差估计；用于处理重叠窗口与横截面市场共振下的 Cox 推断。

### 2.8 预测比较、模型置信集与机器学习

- `diebold1995comparing`（Diebold & Mariano, 1995, JBES）：用损失差序列检验预测精度差异；本文 DM-HAC 检验的基础。
- `hansen2011model`（Hansen, Lunde & Nason, 2011, Econometrica）：MCS 通过多重检验构造“包含所有最优模型”的置信集；路线 A/C 的模型筛选依据。
- `ke2017lightgbm`（Ke et al., 2017, NeurIPS）：高效的梯度提升决策树实现，支持分位数目标；本文 M1–M3 树模型与 M4 混合模型的算法基础。

### 2.9 风险管理与波动率目标

- `moreira2017volatility`（Moreira & Muir, 2017, JF）：按已实现/预测方差逆比例调整风险资产暴露可提升风险调整收益；对应路线 A 的逆波动率与波动率目标组合回测。

### 2.10 共形预测在金融/时间序列的应用

- `wisniewski2020application`（Wisniewski, Lindsay & Lindsay, 2020, COPA/PMLR 128）：将共形预测区间用于做市商外汇净头寸预测与风险管理；本文金融应用定位的先例。

---

## 3. 核验记录

### 3.1 核验方法与来源

1. **DOI 元数据**：对 29 条带 DOI 的条目（28 篇 article + 1 部 book），通过 `doi.org` 的 BibTeX 内容协商（`Accept: application/x-bibtex`）获取官方元数据，并与 Crossref / OpenAlex 记录交叉核对作者、卷期、页码、年份。
2. **会议论文**：NeurIPS 条目以 arXiv 编号（Romano 2019: 1905.03222；Gibbs 2021: 2106.00170）与 DBLP/OpenAlex 核对作者与页码；PMLR 条目直接抓取 PMLR 官方论文页（v128、v162），核对标题、作者顺序、卷号与页码。
3. **书与科技报告**：`vovk2005algorithmic` 由 OpenAlex/Springer DOI 核对；`riskmetrics1996` 由图书馆编目记录（4th ed., J.P. Morgan/Reuters, New York, 1996；作者 Longerstaey & Spencer）核对。
4. **经典页码**：对 JSTOR/OUP/Scopus 等只给首页的条目，用出版社页面、JSTOR 卷期目录或 Scopus/权威二级来源核对完整页码（如 Koenker & Bassett 33–50；Ball & Brown 159–178；Beaver 67–92；Bernard & Thomas 1–36；Merton 141–183；Garman & Klass 67–78；Newey & West 703–708；Christoffersen 841–862）。
5. **所有 36 条均经网络来源核验**；没有仅凭记忆写入的条目。少数条目仅对作者名字做了标准展开（如 Corsi, F. → Fulvio Corsi；Cox, D. R. → David R. Cox；Kaplan, E. L. → Edward L. Kaplan），不改变文献身份。

### 3.2 需要特别说明的更正与易错点

- **Savor & Wilson (2016) 标题更正**：`savor2016earnings` 的正式标题是 **“Earnings Announcements and Systematic Risk”**，*Journal of Finance* 71(1): 83–138，DOI `10.1111/jofi.12361`。原任务清单中的 “Earnings announcement premia and the limits to arbitrage” 实为 **Cohen, Dey, Lys & Sunder (2007)**, *Journal of Accounting and Economics* 43(2–3): 153–180，DOI `10.1016/j.jacceco.2007.01.008`（已核验，见备选）。
- **Broadie & Glasserman (1997) 作者更正**：离散障碍连续性修正的论文是 **Broadie, Glasserman & Kou (1997)**，*Mathematical Finance* 7(4): 325–349，DOI `10.1111/1467-9965.00035`（不是 Broadie & Glasserman 两人）。
- **Geman & Yor (1996) DOI 更正**：正确 DOI 为 `10.1111/j.1467-9965.1996.tb00122.x`（`...tb00126.x` 是另一篇）。
- **Griffin (2003) DOI 更正**：正确 DOI 为 `10.1023/A:1027351630866`（不是 `...30617`）。
- **Zaffran et al. (2022) 作者顺序**：按 PMLR 正式出版 PDF 为 Zaffran, Féron, Goude, Josse, Dieuleveut；arXiv 预印本顺序为 Zaffran, Dieuleveut, Féron, Goude, Josse。本 bib 采用 PMLR 出版顺序。
- **Wisniewski et al. (2020) 作者**：PMLR 页面为 3 位作者 Wojciech Wisniewski, David Lindsay, Siân Lindsay；DBLP 另有一条含 Smirnov/Cherubin 的重复错误记录，未采用。
- **Romano et al. (2019) 页码**：DBLP 与 OpenAlex 均为 **3538–3548**；Google Scholar 部分记录作 3543–3553。本 bib 采用 DBLP/OpenAlex 的 3538–3548。
- **Ke et al. (2017) 页码**：DBLP 与 Google Scholar 为 **3146–3154**；OpenAlex 某重复记录作 3108–3116，未采用。
- **Corsi (2009)**：卷 7(2) 为 2009 年，DOI 元数据标注在线 2008；本 bib 采用 2009（卷期年）。
- **Barber et al. (2021, limits)**：卷 10(2) 为 2021 年，2020 年 8 月 advance access；本 bib 年份取 2021 并加 note。
- **Cox (1972) 页码**：DOI 记录为 187–202；常见引用 187–220 包含讨论部分，本 bib 取 187–202 并加 note。
- **Barndorff-Nielsen & Shephard (2004)**：DOI 元数据仅列 Barndorff-Nielsen；OUP 页面确认合著者 Neil Shephard，页码 1–37。
- **Hansen et al. (2011) 与 Vovk et al. (2005)**：doi.org 返回的 BibTeX 缺少作者/标题字段，作者由 OpenAlex 与出版社记录补全。
- **Chernozhukov et al. (2021)**：PNAS 文章编号 `e2107794118`（OpenAlex/PNAS 核对）。
- **Driscoll & Kraay (1998)**：作者为 John C. Driscoll 与 Aart C. Kraay（部分文献作 Aart Kraay），页码 549–560。
- **Aït-Sahalia (2008)**：见第 4 节，与首次穿越/路径风险不对应，未采用。

### 3.3 编译测试

- 测试环境：TeX Live 2026（`/Library/TeX/texbin/bibtex`、`pdflatex`）。
- 测试方式：`\nocite{*}` + `\bibliographystyle{plain}` + `\bibliography{refs}`。
- 结果：BibTeX 无 error/warning；36 个 `\bibitem`；`pdflatex` 两遍通过。
- 结构自检：36 个 key 无重复；花括号平衡；article/inproceedings/book/techreport 必填字段均齐全。

---

## 4. 未采用 / 待核清单

1. **Aït-Sahalia (2008)**：检索到的 2008 年论文为 *Closed-form likelihood expansions for multivariate diffusions*（*Annals of Statistics* 36(2): 906–937），主题是扩散模型的似然展开；Aït-Sahalia & Jacod (2008) 为跳跃检验。两者都不是首次穿越/路径风险文献，故未采用；路径风险由 `broadie1997continuity`、`geman1996pricing`、`bakshi2010first` 覆盖。
2. **Lin & Michailidis（共形预测金融应用）**：未检索到与“Lin & Michailidis”对应的可靠共形预测金融论文，未采用，避免误引。若原意是 **Lin, Trivedi & Sun (2022)** 的 *Conformal Prediction with Temporal Quantile Adjustments*（NeurIPS 35: 31017–31030，DOI `10.52202/068431-2249`），已核验，列入备选。
3. **Magdon-Ismail et al. (2004) 回撤文献**：原清单列为可选；未完成核验且不进入核心论证，未采用。
4. **Reiner & Rubinstein (1991)**：实际为 **Rubinstein & Reiner (1991)**, “Breaking Down the Barriers”, *Risk* 4(8): 28–35（Haas 官方作者页与多篇论文引用核对）；属从业者杂志而非同行评议期刊，未放入 `refs.bib`，路径/障碍理论改由 `geman1996pricing`、`broadie1997continuity` 等承担；如需引用可补为备选。
5. **“Bollerslev et al. 2020”**：该年有多篇同作者论文，存在歧义；已核验 *Realized Semicovariances*（*Econometrica* 88(4): 1515–1551，DOI `10.3982/ECTA17056`）与 *Multivariate leverage effects and realized semicovariance GARCH models*（*J. Econometrics* 217(2): 411–430）。核心 36 条未纳入；隔夜/跳跃/非对称波动由 `lou2019tug`、`barndorff2004power` 与备选 `patton2015good`、`bollerslev2020semicovariances` 覆盖。
6. **“Xu & Xie 2021/2023”**：两篇均已核验（2021 ICML/PMLR 139: 11559–11569；2023 TPAMI 45(10): 11575–11587，DOI `10.1109/TPAMI.2023.3272339`）；因核心篇幅控制未入 36 条（在线/时间序列共形由 `gibbs2021adaptive`、`zaffran2022adaptive` 代表），列入备选。
7. **“Li & Ramesh 2007”**：实际发表为 **Li & Ramesh (2009)**, *Market Reaction Surrounding the Filing of Periodic SEC Reports*, *The Accounting Review* 84(4): 1171–1208，DOI `10.2308/accr.2009.84.4.1171`；已核验，列入备选（核心 EDGAR 文献用 `griffin2003got`）。
8. **“Bollerslev et al. 2020” / “Karatzas & Shreve” 等版本细节**：`karatzas1991brownian` 第 2 版实体书为 1991 年，Springer DOI 记录年份标注 1998；本 bib 未收录，列入备选并注明版本差异。

---

## 5. 已核验但未入 `refs.bib` 的备选（可按需补入；补入时保持 key 约定）

| 建议 key | 完整引用（已核验） | 用途 / 备注 |
|---|---|---|
| `angelopoulos2023conformal` | Angelopoulos & Bates (2023), *Conformal Prediction: A Gentle Introduction*, Foundations and Trends in ML 16(4): 494–591, DOI `10.1561/2200000101` | 共形预测综述；引言/科普可引 |
| `tibshirani2019conformal` | Tibshirani, Barber, Candès & Ramdas (2019), *Conformal Prediction Under Covariate Shift*, NeurIPS 32: 2526–2536 | 协变量偏移下的加权共形；与 ACI 互补 |
| `xu2023conformal` | Xu & Xie (2023), *Conformal Prediction for Time Series*, IEEE TPAMI 45(10): 11575–11587, DOI `10.1109/TPAMI.2023.3272339` | EnbPI/时间序列共形 |
| `xu2021conformal` | Xu & Xie (2021), *Conformal Prediction Interval for Dynamic Time-Series*, ICML 2021, PMLR 139: 11559–11569 | EnbPI 原始会议版 |
| `stankeviciute2021conformal` | Stankevičiūtė, Alaa & van der Schaar (2021), *Conformal Time-series Forecasting*, NeurIPS 34: 6216–6228 | 时间序列共形预测 |
| `gibbs2025conditional` | Gibbs, Cherian & Candès (2025), *Conformal Prediction with Conditional Guarantees*, JRSS-B 87(4): 1100–1126, DOI `10.1093/jrsssb/qkaf008` | 条件覆盖保证；Mondrian 近亲 |
| `merton1973theory` | Merton (1973), *Theory of Rational Option Pricing*, Bell J. Econ. Manage. Sci. 4(1): 141–183, DOI `10.2307/3003143` | 连续障碍/反射原理的经典来源 |
| `rubinstein1991breaking` | Rubinstein & Reiner (1991), *Breaking Down the Barriers*, Risk 4(8): 28–35 | 障碍期权分类（从业者文献） |
| `karatzas1991brownian` | Karatzas & Shreve (1991), *Brownian Motion and Stochastic Calculus*, 2nd ed., Springer, DOI `10.1007/978-1-4612-0949-2` | 首次穿越/反射原理教材（DOI 记录年 1998） |
| `garman1980estimation` | Garman & Klass (1980), *On the Estimation of Security Price Volatilities from Historical Data*, J. Business 53(1): 67–78, DOI `10.1086/296072` | GK 区间波动率估计量 |
| `patton2015good` | Patton & Sheppard (2015), *Good Volatility, Bad Volatility: Signed Jumps and the Persistence of Volatility*, REStat 97(3): 683–697, DOI `10.1162/REST_a_00503` | 正负跳跃/半方差 |
| `bollerslev2020semicovariances` | Bollerslev, Li, Patton & Quaedvlieg (2020), *Realized Semicovariances*, Econometrica 88(4): 1515–1551, DOI `10.3982/ECTA17056` | 已实现半协方差/非对称 |
| `frazzini2007earnings` | Frazzini & Lamont (2007), *The Earnings Announcement Premium and Trading Volume*, NBER Working Paper 13090, DOI `10.3386/w13090` | 公告溢价与成交量 |
| `li2009market` | Li & Ramesh (2009), *Market Reaction Surrounding the Filing of Periodic SEC Reports*, The Accounting Review 84(4): 1171–1208, DOI `10.2308/accr.2009.84.4.1171` | 10-K/10-Q 披露反应 |
| `cohen2007earnings` | Cohen, Dey, Lys & Sunder (2007), *Earnings Announcement Premia and the Limits to Arbitrage*, JAE 43(2–3): 153–180, DOI `10.1016/j.jacceco.2007.01.008` | 原清单误归 Savor & Wilson 的标题实际出处 |
| `winkler1972decision` | Winkler (1972), *A Decision-Theoretic Approach to Interval Estimation*, JASA 67(337): 187–191, DOI `10.1080/01621459.1972.10481224` | 区间得分（interval score）原始出处；正文已提 “Winkler 区间得分” |
| `christoffersen1998evaluating` | Christoffersen (1998), *Evaluating Interval Forecasts*, IER 39(4): 841–862, DOI `10.2307/2527341` | 条件覆盖/独立性检验 |
| `kupiec1995techniques` | Kupiec (1995), *Techniques for Verifying the Accuracy of Risk Measurement Models*, J. Derivatives 3(2): 73–84, DOI `10.3905/jod.1995.407942` | POF 失败率检验 |
| `gerds2006consistent` | Gerds & Schumacher (2006), *Consistent Estimation of the Expected Brier Score in General Survival Models with Right-Censored Event Times*, Biom. J. 48(6): 1029–1040, DOI `10.1002/bimj.200610301` | 期望 Brier 评分 |
| `politis1994stationary` | Politis & Romano (1994), *The Stationary Bootstrap*, JASA 89(428): 1303–1313, DOI `10.1080/01621459.1994.10476870` | 区块自助法（联合 Wald） |
| `schoenfeld1982partial` | Schoenfeld (1982), *Partial Residuals for the Proportional Hazards Regression Model*, Biometrika 69(1): 239–241, DOI `10.1093/biomet/69.1.239` | PH 假设检验 |
| `newey1987simple` | Newey & West (1987), *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, Econometrica 55(3): 703–708, DOI `10.2307/1913610` | HAC 协方差 |
| `meinshausen2006quantile` | Meinshausen (2006), *Quantile Regression Forests*, JMLR 7: 983–999 | 分位数随机森林 |
| `friedman2001greedy` | Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*, Ann. Stat. 29(5): 1189–1232, DOI `10.1214/aos/1013203451` | GBDT 基础 |
| `harvey2018impact` | Harvey et al. (2018), *The Impact of Volatility Targeting*, JPM 45(1): 14–33, DOI `10.3905/jpm.2018.45.1.014` | 波动率目标的直接影响评估 |
| `barroso2015momentum` | Barroso & Santa-Clara (2015), *Momentum Has Its Moments*, JFE 116(1): 111–120, DOI `10.1016/j.jfineco.2014.11.010` | 波动率缩放 |
| `mackinlay1997event` | MacKinlay (1997), *Event Studies in Economics and Finance*, JEL 35(1): 13–39 | 事件研究法 |
| `lin2022temporal` | Lin, Trivedi & Sun (2022), *Conformal Prediction with Temporal Quantile Adjustments*, NeurIPS 35: 31017–31030, DOI `10.52202/068431-2249` | 时间序列分位数调整共形 |
| `taylor1986modelling` | Taylor (1986), *Modelling Financial Time Series*, Wiley | EWMA/波动率建模经典 |
| `engle1982autoregressive` | Engle (1982), *Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation*, Econometrica 50(4): 987–1007, DOI `10.2307/1912773` | ARCH |
| `bollerslev1986generalized` | Bollerslev (1986), *Generalized Autoregressive Conditional Heteroskedasticity*, J. Econometrics 31(3): 307–327, DOI `10.1016/0304-4076(86)90063-1` | GARCH |
| `beaver1968information` | Beaver (1968), *The Information Content of Annual Earnings Announcements*, JAR 6: 67–92, DOI `10.2307/2490070` | 盈余公告信息含量 |
| `bernard1990evidence` | Bernard & Thomas (1990), *Evidence that Stock Prices Do Not Fully Reflect the Implications of Current Earnings for Future Earnings*, JAE 13(4): 305–340, DOI `10.1016/0165-4101(90)90008-R` | PEAD |
| `engelberg2018anomalies` | Engelberg, McLean & Pontiff (2018), *Anomalies and News*, JF 73(5): 1971–2001, DOI `10.1111/jofi.12718` | 新闻日收益/异象 |
| `dellavigna2009investor` | DellaVigna & Pollet (2009), *Investor Inattention and Friday Earnings Announcements*, JF 64(2): 709–749, DOI `10.1111/j.1540-6261.2009.01447.x` | 公告时点/注意力 |
| `barber2013earnings` | Barber, De George, Lehavy & Trueman (2013), *The Earnings Announcement Premium Around the Globe*, JFE 108(1): 118–138, DOI `10.1016/j.jfineco.2012.10.006` | 全球公告溢价 |
| `hirshleifer2009driven` | Hirshleifer, Lim & Teoh (2009), *Driven to Distraction: Extraneous Events and Underreaction to Earnings News*, JF 64(5): 2289–2325, DOI `10.1111/j.1540-6261.2009.01501.x` | 注意力分散/盈余反应 |
| `brown1985using` | Brown & Warner (1985), *Using Daily Stock Returns: The Case of Event Studies*, JFE 14(1): 3–31, DOI `10.1016/0304-405X(85)90042-X` | 日频事件研究法 |
| `huang2005relative` | Huang & Tauchen (2005), *The Relative Contribution of Jumps to Total Price Variance*, J. Fin. Econometrics 3(4): 456–499, DOI `10.1093/jjfinec/nbi025` | 跳跃贡献 |
| `romano2005stepwise` | Romano & Wolf (2005), *Stepwise Multiple Testing as Formalized Data Snooping*, Econometrica 73(4): 1237–1282, DOI `10.1111/j.1468-0262.2005.00615.x` | 逐步多重检验 |

---

## 6. 与当前正文的对接检查（2026-12-18 16:40）

对 `paper/main.tex` 与 `paper/sections/*.tex` 的 `\cite*` 命令做了自动比对：

- **正文当前引用 35 个不同 key，全部存在于 `refs.bib`，无缺失 key**；`unsrtnat` 编译不会出现 undefined citation。
- `refs.bib` 中的 `riskmetrics1996` 目前未被正文引用；建议在 `sections/02_data_design.tex` 的 B1 EWMA 说明处补 `\citep{riskmetrics1996}`（不补也可正常编译，只是该条不会进入参考文献表）。
- 正文第 21/79 行提到 “Winkler 区间得分”，当前引 `bracher2021evaluating,gneiting2007strictly`；若想直接引原始文献，备选表有 `winkler1972decision`（已核验；**当前不在 `refs.bib`**，引用前需先补入条目）。
- 附录第 7 行提到 “Garman–Klass 区间波动率”、结果第 84 行提到 “Schoenfeld 检验”，当前无对应 `\cite`；若需补引，备选表有 `garman1980estimation`、`schoenfeld1982partial`（均已核验；**当前不在 `refs.bib`**，引用前需先补入条目）。
- 标题/作者一致性提醒：`savor2016earnings` 的正式标题为 “Earnings Announcements and Systematic Risk”；`broadie1997continuity` 的作者为 Broadie, Glasserman & Kou；正文若在文字中提及标题或作者，请以 `refs.bib` 为准。
- 当前 36 条可直接支撑现有正文全部 35 个引用；若补入上述 3–4 条，条目数将变为 39–40，可再跑一遍 XeLaTeX + BibTeX 验证。

---

## 7. 使用提示

- 引用时直接使用 `refs.bib` 中的 key（全小写）；不要改动 key 的大小写。
- 若期刊/学校模板要求 `doi` 字段可点击，可在导言区加载 `hyperref` 与 `url`；`refs.bib` 中 DOI 均为纯文本，不含 URL 转义字符。
- 若需在正文增加备选文献，可直接从第 5 节复制条目（保持相同字段格式），并重新跑一遍 BibTeX。
- 所有 36 条核心文献的标题均已用双层花括号保护大小写，适配 `plain`/`unsrt`/`apalike` 等常见样式；若使用 `gbt7714` 等中文样式，也可直接使用。
