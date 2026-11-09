# 稿件逐句原文索引

对象：[main_en.tex](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex)。保留英文原文（含LaTeX命令），按源码行及句号拆分；同一行包含多个claim时列出该行对应的矩阵条目。数值表格与独立公式按其命题/表格的claim行审计，不将每个LaTeX语法行伪作英文句子。正文全部叙述句纳入，不按高风险关键词抽样。

### L19.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C01, C02, C03, C04, C05

> Motivated by limited synaptic capacity and discrete plasticity, we study a neuron model whose weights are integers, whose per-row algebraic sum is conserved, and whose total number of unit modifications is bounded; the constraint we study is a write budget with a conserved signed row sum, not integer representation or quantisation error.

### L19.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C06, C07

> We propose TC-CRP, which turns the task learning signal into budget-constrained zero-sum transfers: class-discriminative votes propose priority pairs and each pair is committed as a $+1/-1$ unit modification.

### L19.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C08, C09

> We prove feasibility, a conditional per-row optimality property and a memory identity, and we compare two cross-batch memories, cumulative demand (CUM) and residual tracking (H2), against the memoryless rule A.

### L19.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C10, C11, C12, C13, C14

> Randomising the coordinate choice while keeping votes, gating, unit actions, bound and budget fixed collapses accuracy to 10.8--11.6\%; interpolating from ranked to uniform selection with a temperature parameter shows that a tenfold increase in selection randomness costs almost nothing (86.5\% against 88.1\% on MNIST), while selection that approaches uniform collapses to 38.3\%.

### L19.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C15, C16, C17

> On five fresh seeds the CUM advantage over A excludes zero on both image tasks (+0.53 and +2.34 pp, descriptive 95\% intervals), yet the extra benefit of H2 over CUM remains unresolved in three independent data sets, including a tight-bound regime in which 45--91\% of proposed pairs are dropped.

### L19.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C18

> The memory advantage is task dependent: on CIFAR-10 the ranked rule is ahead of both memory rules.

### L19.S7
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:19)；矩阵：C19

> Removing the unit and budget constraints raises MNIST test accuracy from 88.1\% to 91.0\%, which bounds the cost of the constraints we study.


## \section{Introduction}\label{sec:intro}

### L22.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:22)；矩阵：C05, C20

> A learning rule usually expresses how parameters should change as a real-valued vector.

### L22.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:22)；矩阵：C05, C20

> When parameter writes can only occur in fixed units, that direction is not yet an executable action.

### L22.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:22)；矩阵：C05, C20

> If an increase of one weight must be compensated by a decrease of another weight in the same row, and the whole training run allows only a limited number of modifications, then per-coordinate rounding, independent truncation, or bounding the final weight magnitude alone cannot satisfy these requirements together.

### L22.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:22)；矩阵：C05, C20

> Learning must answer two connected questions: where the current batch signal asks for a change, and which modifications can actually be committed as legal unit actions within the remaining budget.

### L23.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23)；矩阵：C01, C21

> Activity-dependent regulation of biological synapses motivates the study of restricted plasticity.

### L23.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23)；矩阵：C01, C21

> Synaptic scaling experiments show that neuronal input strength changes systematically with activity conditions \citep{BIO98}.

### L23.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23)；矩阵：C01, C21

> That phenomenon does not, however, imply equally spaced integer weights or the conservation of a signed algebraic row sum.

### L23.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23)；矩阵：C01, C21

> We state these conditions explicitly as a mathematical model: parameters are integers, a unit transfer inside a row keeps the algebraic sum, and the number of historical writes defines the cost.

### L23.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:23)；矩阵：C01, C21

> This separation lets us study how an execution restriction affects update selection without equating the model with full non-negative synaptic capacity or receptor dynamics.

### L24.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24)；矩阵：C05, C22

> The cost here differs from a parameter norm.

### L24.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24)；矩阵：C05, C22

> If a coordinate is incremented and later decremented, the final parameter can be unchanged while both writes have occurred.

### L24.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24)；矩阵：C05, C22

> A short displacement in parameter space therefore does not imply few modifications.

### L24.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24)；矩阵：C05, C22

> We constrain training by the cumulative number of unit modifications $J$ rather than by a terminal weight difference.

### L24.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:24)；矩阵：C05, C22

> This also gives ``equal budget'' a precise meaning: compared methods consume the same number of weight unit modifications, though they need not read the same number of training samples or spend the same computation time.

### L25.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25)；矩阵：C06, C23

> TC-CRP separates the class-discriminative signal from the executor.

### L25.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25)；矩阵：C06, C23

> For samples on which the true class does not beat the strongest competing class, the signal adds the feature vector to the true class and subtracts it from the competing class; the executor then selects high- and low-priority coordinates in each active row and commits pairs of $+1/-1$ modifications.

### L25.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25)；矩阵：C06, C23

> The ranking gives a local and exact basis: if all candidates are executable and no budget prefix truncates the run, the selected endpoints maximise a linear alignment objective over the prescribed unit-action set.

### L25.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25)；矩阵：C06, C23

> This property explains how a single action follows the ranking signal.

### L25.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:25)；矩阵：C06, C23

> It does not turn training into a global optimiser of the classification loss.

### L26.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26)；矩阵：C09, C24, C25

> We further distinguish two forms of cross-batch memory.

### L26.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26)；矩阵：C09, C24, C25

> CUM accumulates historical centred votes; H2 subtracts the actions that were actually written from the same accumulated quantity.

### L26.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26)；矩阵：C09, C24, C25

> The former keeps historical priority, and the latter additionally tracks the difference between accumulated signal and accumulated execution.

### L26.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26)；矩阵：C09, C24, C25

> This subtraction is conceptually related to error feedback, but whether it changes the parameter trajectory and whether it improves accuracy are separate questions.

### L26.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:26)；矩阵：C09, C24, C25

> In closed-loop training, where votes depend on the current weights, an algebraic identity alone cannot establish that the two algorithms are equivalent or that one is better.

### L27.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:27)；矩阵：C08, C10, C11, C12, C13, C15, C16, C19, C26, C27

> Our work has three parts. (i) We give a compact definition that includes bound filtering, budget truncation and resumption, and we prove feasibility, a conditional per-row optimality property and a memory identity (Sections 3 and 4). (ii) We show that the coordinate choice carries the learning signal: with votes, gating, unit actions, bound and budget held fixed, uniform random selection collapses accuracy to 10.8--11.6\%, and a temperature interpolation shows that this signal survives a tenfold increase in selection randomness while collapsing only as selection approaches uniform (Sections 5.4 and 5.8). (iii) We delimit how far the memory rules travel: on five fresh seeds CUM beats A with intervals that exclude zero on both image tasks, H2 never adds a resolvable benefit over CUM across three independent data sets, the advantage disappears on CIFAR-10, and removing the constraint altogether raises MNIST accuracy by 2.9 pp (Sections 5.2 and 5.9 to 5.11).

### L27.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:27)；矩阵：C08, C10, C11, C12, C13, C15, C16, C19, C26, C27

> The evidence therefore supports a directional-selection claim and a bounded, task-dependent memory claim; it does not support a claim that the present method outperforms the implemented floating-point linear or multiclass perceptron references.


## \section{Related Work}\label{sec:related}

### L29.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:29)；矩阵：C28

> \textbf{Class-discriminative updates.} Multiclass online learning has long adjusted parameters between the true class and a competing class.

### L29.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:29)；矩阵：C28

> The max-score update of Crammer and Singer adds $x$ to the true class and subtracts $x$ from the highest-scoring wrong class \citep{CS03}.

### L29.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:29)；矩阵：C28

> Our supervised vote is related to that direction; the difference is that weights are frozen inside a batch, votes are aggregated, and the result then passes through a row-wise zero-sum integer unit executor.

### L29.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:29)；矩阵：C28

> A shared direction does not make the whole algorithm equivalent, and the theoretical results for online per-example updates do not transfer directly to batch aggregation, a fixed quota, and a history of budget truncation.

### L30.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:30)；矩阵：C29, C30

> \textbf{Discrete updates and error feedback.} signSGD compresses communication by transmitting gradient signs \citep{SIGN18}, but a sign representation does not require equal numbers of increments and decrements in a row, and it is not the same as modifying few coordinates.

### L30.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:30)；矩阵：C29, C30

> NITRO-D already combines local error signals with IntegerSGD for integer CNNs \citep{NITRO25}, so integer training is not an empty area.

### L30.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:30)；矩阵：C29, C30

> We focus on action selection when an integer unit step, an algebraic row sum, and a bounded number of historical writes hold simultaneously, and we therefore do not claim that existing learning rules generally fail on integers or constraints.

### L31.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31)；矩阵：C24, C31

> Error feedback stores and feeds back a compression error to correct later updates \citep{EF19}.

### L31.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31)；矩阵：C24, C31

> Safe-EF addresses non-smooth constrained optimisation \citep{SAFE25}, and dual averaging has been combined with EControl for composite objectives \citep{DA26}.

### L31.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31)；矩阵：C24, C31

> These works mean that ``remembering the unexecuted part'' or ``using feedback under constraints'' cannot by itself constitute novelty.

### L31.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31)；矩阵：C24, C31

> The object of our H2 is the ledger difference between integer centred votes and committed unit actions, and its executor also includes a $V\neq 0$ gate, bound-induced pair dropping, and a run-wide budget prefix.

### L31.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:31)；矩阵：C24, C31

> We do not inherit a convergence guarantee from the error-feedback literature; we state the properties that hold for this executor and use CUM as a control to test whether subtraction has an additional effect.

### L32.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32)；矩阵：C32

> \textbf{Temporal coding and event learning.} Event-driven networks can be trained in several supervised ways.

### L32.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32)；矩阵：C32

> EventProp, for example, computes exact gradients with the adjoint method and jump conditions rather than a surrogate gradient \citep{EP21}.

### L32.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32)；矩阵：C32

> We do not train continuous-time output neuron dynamics; we form integer inputs from first-spike or first-event latencies and decide with a single linear score layer.

### L32.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32)；矩阵：C32

> This lets input timing and restricted weight learning be studied separately, and it limits our interpretation of complex temporal tasks.

### L32.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:32)；矩阵：C32

> The real event experiment uses DVS Gesture \citep{DVS17} but keeps only the first event within the first second of each pooled channel; it is not an evaluation of temporal processing over the full event stream.

### L33.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> \textbf{Integer training in spiking networks.} Integer-valued training is an active direction.

### L33.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> I-LIF keeps integer-valued activations during training while the deployed network stays spike-driven \citep{ILIF24}, and a mixed-precision integer-only online rule replaces floating-point operations to cut memory use in convolutional and recurrent SNNs \citep{INTONLINE25}.

### L33.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> Those works constrain the \emph{representation}: bit widths, quantisation error and shadow weights.

### L33.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> Our constraint is different in kind.

### L33.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> Every parameter change is one unit in one coordinate, balanced by an opposite unit in the same row, and the total number of such writes is bounded.

### L33.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> A model can satisfy our constraint at any integer width, and conversely a mixed-precision trainer need not satisfy it.

### L33.S7
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:33)；矩阵：C30, C33

> A recent survey organises SNN training along strategy, supervision and locality and observes that fair comparison remains difficult because methods live in heterogeneous code bases \citep{NEUROTRAIN26}; along those axes our rule is a direct-training, supervised, spatially local executor whose update magnitude is fixed rather than free, and our comparisons hold the data, encoding and executor fixed.

### L34.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:34)；矩阵：C34

> \textbf{Scope of the cost claim.} The budget $J$ counts committed unit writes.

### L34.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:34)；矩阵：C34

> It is not time, not energy and not a hardware measurement: recent re-evaluations show that rate-coded SNN inference only beats an equivalent quantised network inside specific spike-rate and time-window regimes once data movement is accounted for \citep{ENERGY26}.

### L34.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:34)；矩阵：C34

> We therefore make no energy claim, and we report recorded wall-clock time separately from $J$.


## \section{Problem Setup and TC-CRP}\label{sec:setup}


## \subsection{Parameters, decision rule, and cost}\label{sec:params}

### L37.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37)；矩阵：C02, C03, C35, C36

> Let a sample be $(x_i,y_i)$ with $x_i\in\mathbb Z^d$ and $y_i\in\{1,\ldots,C\}$.

### L37.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37)；矩阵：C02, C03, C35, C36

> The model has no hidden layer, $W\in\mathbb Z^{C\times d}$ starts from $W_0=0$, every row satisfies $\mathbf1^\top W_c=0$, and $|W_{cj}|\le B_w$.

### L37.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37)；矩阵：C02, C03, C35, C36

> Prediction takes the unique maximum of $W_c^\top x_i$, and a tie for the maximum is always counted as an error.

### L37.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:37)；矩阵：C02, C03, C35, C36

> TTFS here denotes input encoding, not output spike racing.

### L38.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:38)；矩阵：C04, C05

> Each action adds one to one coordinate and subtracts one from another coordinate in the same row.

### L38.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:38)；矩阵：C04, C05

> Training cost is $J=2N_{\rm pair}$, where $N_{\rm pair}$ is the number of complete pairs committed in the history, and the even total budget is $\mathcal B$.

### L38.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:38)；矩阵：C04, C05

> This counts every weight unit modification, including writes that a later reverse modification cancels.

### L38.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:38)；矩阵：C04, C05

> A zero row sum also does not preserve the weight $L_1$ norm: $(0,0)\to(1,-1)$ keeps the row sum and increases $L_1$.

### L38.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:38)；矩阵：C04, C05

> The algebraic row sum, the terminal weight magnitude, and the cumulative modification budget are therefore three different constraints.


## \subsection{Compact core definition}\label{sec:core}

### L40.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:40)；矩阵：C37

> Fix $1\le k\le\lfloor d/2\rfloor$ and $B_w\ge1$, with all memories initialised to zero.

### L40.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:40)；矩阵：C37

> Inside batch $t$ with index set $\mathcal I_t$ the pre-batch weights are frozen:

### L50.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:50)；矩阵：C06, C09, C36, C39

> Ties between competing classes take the smallest class index.

### L50.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:50)；矩阵：C06, C09, C36, C39

> A sets $g_t=V_t$ and stores no memory; CUM and H2 set $\widetilde M_t=M_{t-1}+U_t$ and $g_t=\widetilde M_t$.

### L50.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:50)；矩阵：C06, C09, C36, C39

> Only rows with $V_{t,c}\ne0$ act: the coordinates are sorted by $g$ in descending order, with equal values ordered by ascending index, to give $\pi_c$, and the rule proposes

### L55.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:55)；矩阵：C04, C41, C42

> If either endpoint would leave the bound after its unit step, the whole pair is dropped and no replacement is drawn.

### L55.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:55)；矩阵：C04, C41, C42

> The surviving pairs are ordered by class index and then by $\ell$, and only a prefix of complete pairs satisfying $J+2\le\mathcal B$ is committed.

### L55.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:55)；矩阵：C04, C41, C42

> Writing $\Delta W_t$ for the sum of the committed actions and $n_t$ for the number of committed pairs,

### L61.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:61)；矩阵：C43

> The demand $U$ of a batch is incorporated exactly once.

### L61.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:61)；矩阵：C43

> If the run is saved or reaches an intermediate budget point inside a batch, the original pair list and the commit cursor are retained; resumption continues the commit without recomputing $V$ or adding $U$ again, and H2 subtracts only what was actually committed.

### L61.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:61)；矩阵：C43

> Equation (4) describes a complete batch; a partially committed state uses the same $\widetilde M_t$ of that batch together with the modifications committed so far.


## \subsection{The three rules and execution semantics}\label{sec:rules}

### L63.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:63)；矩阵：C09, C25, C38

> A is the memoryless default rule of the framework.

### L63.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:63)；矩阵：C09, C25, C38

> Its ranking may use either $V$ or $U$, because (2) only rescales a row by a positive factor and shifts it by a constant, which leaves the coordinate order unchanged.

### L63.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:63)；矩阵：C09, C25, C38

> CUM and H2 rank by their own historical memory, and the subtraction in H2 can change the relative priority of the next batch and, through $W$, the future votes.

### L63.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:63)；矩阵：C09, C25, C38

> The two rules may therefore commit different actions and, in free training, receive different subsequent signals.

### L64.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:64)；矩阵：C38, C44

> ``Demand'' here refers specifically to the integer centred signal of (2).

### L64.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:64)；矩阵：C38, C44

> It is not calibrated as a physical amount of writing that one batch can complete.

### L64.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:64)；矩阵：C38, C44

> The factor $d$ does not affect the ranking of A, but it fixes the relative scale between signal accumulation and unit subtraction in H2, and changing it changes the memory rule.

### L64.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:64)；矩阵：C38, C44

> We keep this original definition, and we do not infer from the word ``residual'' that the demand has been correctly calibrated, nor do we read the magnitude of accumulated demand as the number of batches still required.

### L65.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> The gate and the pairing order are part of the algorithm.

### L65.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> A row with $V=0$ does not act even when it holds non-zero memory; a non-zero constant $V$ can produce $U=0$ and still selects pairs by the tie rule.

### L65.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> The negative endpoints in (3) come from the original order of the last $k$ entries of the same descending list, not from a reversal of the lowest values.

### L65.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> Under complete execution the endpoint set determines the linear objective, but under pair dropping or prefix commits the pairing order changes the actual action.

### L65.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> The fixed class order also means that a limited remaining budget is not re-allocated globally across classes.

### L65.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:65)；矩阵：C39, C40, C42

> Keeping these rules is what makes the formulas, the experiments and the resumable implementation agree.


## \section{Theoretical Properties}\label{sec:theory}

### L67.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:67)；矩阵：C02, C03, C04, C08, C45

> The properties below treat safe arithmetic and complete pairs as the state-commit boundary; proofs are in Appendix~\ref{app:proofs}.

### L68.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:68)；矩阵：C02, C03, C04, C08, C45

> \textbf{Proposition 1 (feasibility).} Starting from zero, after any committed complete pair the weights remain integers, every row sum stays zero, and the bound holds.

### L68.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:68)；矩阵：C02, C03, C04, C08, C45

> Inside a batch each coordinate of a row is modified at most once, and each row commits at most $k$ pairs; throughout the run $J\le\mathcal B$.

### L68.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:68)；矩阵：C02, C03, C04, C08, C45

> The statement allows in-batch budget truncation and does not guarantee that the budget is reached within a finite number of epochs.

### L69.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:69)；矩阵：C46

> The reason is that each pair has one $+1$ and one $-1$, the two ends of the sorted list do not overlap, the bound check precedes the commit, and the budget increases in whole pairs.

### L69.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:69)；矩阵：C46

> A machine implementation still has to protect finite integer ranges.

### L69.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:69)；矩阵：C46

> The current weights use int32 and the memories and centred demands use int64; scoring uses float64 and runs within the range where integer dot products are exactly representable.

### L69.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:69)；矩阵：C46

> We therefore prove integrality and conservation of the update state, not that the entire execution stack uses integer hardware.

### L70.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:70)；矩阵：C08, C23

> \textbf{Proposition 2 (conditional per-row linear optimality).} For a row that satisfies the $V\neq0$ gate, if no candidate is blocked by the bound and the run is not truncated by the budget prefix, its action $P_k(g)$ satisfies

### L74.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:74)；矩阵：C23, C47

> Moving a positive endpoint to a larger $g$ and a negative endpoint to a smaller $g$ does not decrease the objective, and since $k\le d/2$ filling up to $k$ pairs does not decrease it either.

### L74.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:74)；矩阵：C23, C47

> The statement holds for the current-batch signal of A and for the respective memory signals of CUM and H2.

### L74.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:74)；矩阵：C23, C47

> On the action set with exactly $k$ pairs every action has squared norm $2k$, so maximising the inner product is equivalent to minimising the Euclidean distance to $g$; when fewer than $k$ pairs are allowed the norm is no longer constant and the same inference does not hold.

### L75.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:75)；矩阵：C23, C48

> Bound-induced dropping and budget prefixes preserve Proposition 1 but not the optimality of (5) over the remaining feasible set.

### L75.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:75)；矩阵：C23, C48

> Appendix~\ref{app:proofs} gives a counterexample with gain 8 and a feasible alternative with gain 9.

### L75.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:75)；矩阵：C23, C48

> The per-row property also does not cover a global budget allocation across classes, nor a decrease of the prediction loss, convergence, or generalisation.

### L75.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:75)；矩阵：C23, C48

> It justifies an unobstructed unit selection without presenting the ranking heuristic as a solution to the whole training problem.

### L76.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:76)；矩阵：C08, C49

> \textbf{Proposition 3 (memory identity).} Let $D$ be the sum of the $U$ of all batches that have started, including the current batch whose signal has been incorporated but whose pairs are not fully committed.

### L76.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:76)；矩阵：C08, C49

> On each trajectory,

### L80.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:80)；矩阵：C25, C49

> The identity follows by induction: starting a batch adds the same $U$ to $D$ and to the memory, and every committed action adds $\delta$ to $W$ and subtracts $\delta$ only from the H2 memory.

### L80.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:80)；矩阵：C25, C49

> In free training the two methods usually have different $D$, so one cannot write $M_{\rm CUM}-M_{\rm H2}=W$ across trajectories.

### L80.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:80)；矩阵：C25, C49

> The identity states the ledger meaning of subtraction and cannot by itself determine its accuracy effect.


## \section{Experiments}\label{sec:exp}


## \subsection{Comparison questions and common setup}\label{sec:setup-exp}

### L83.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:83)；矩阵：C50

> The experiments answer four questions separately: whether memory improves performance at an equal number of historical modifications; whether subtraction changes execution when the vote input is fixed; whether the same phenomena appear on a real event representation; and where the implemented same-feature neighbours stand.

### L83.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:83)；矩阵：C50

> These correspond to fixed-endpoint testing, a shared-vote replay, descriptive event tests, and a best-validation reference panel.

### L83.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:83)；矩阵：C50

> They cannot be merged into a single ranking.

### L84.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:84)；矩阵：C37

> A/CUM/H2 all start from zero weights, and the memory rules start from zero memory; batch size is 128, $k=128$, the margin threshold is 1, $B_w=10^9$, and tied predictions count as errors.

### L84.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:84)；矩阵：C37

> The image tasks use $d=784$ and $C=10$; the event task uses $d=2048$ and $C=11$.

### L84.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:84)；矩阵：C37

> We freeze the encoding, the executor and the decision rule and compare the three original memory rules.

### L84.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:84)；矩阵：C37

> Accuracy is reported in percent, differences in percentage points (pp), and $\pm$ denotes the sample standard deviation across seeds.

### L84.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:84)；矩阵：C37

> Original files and code entries are listed in Appendix~\ref{app:files}, and per-seed primary values are in Appendix~\ref{app:raw}.


## \subsection{Images: the equal-action-budget primary comparison}\label{sec:images}

### L86.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:86)；矩阵：C51

> MNIST \citep{MN98} and Fashion-MNIST \citep{FM17} both use integer TTFS inputs.

### L86.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:86)；矩阵：C51

> The inherited cache provides a pool of 59000 samples; each seed then splits it into 53100 training and 5900 validation samples, with a test set of 10000.

### L86.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:86)；矩阵：C51

> The five seeds are 101, 211, 307, 401 and 503, and they change both the split and the training order, while initialisation stays at zero.

### L86.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:86)；矩阵：C51

> Within a seed the three methods share the split and the order-generation rule.

### L87.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:87)；矩阵：C51, C52

> The pre-specified validation points are $J=3187200$, $6374400$ and $12748800$; the primary result uses only the fixed test endpoint at the largest $J$, and no checkpoint is selected by validation value.

### L87.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:87)；矩阵：C51, C52

> All 30 training cells reached that endpoint, and each cell was tested once after all training had finished.

### L87.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:87)；矩阵：C51, C52

> The test set has been used in earlier work of this project, so these are comparisons under a fixed protocol rather than a first blind evaluation on an untouched test set.

### L89.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:89)；矩阵：C51, C52

> \caption{Image test accuracy at the fixed endpoint $J=12{,}748{,}800$, mean $\pm$ sample SD over five seeds (\%), which is the sample standard deviation across seeds rather than a standard error.}

### L102.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:102)；矩阵：C53

> Table~\ref{tab:image-acc} reports the fixed-endpoint test accuracies.

### L102.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:102)；矩阵：C53

> The memory rules have a higher mean than A on both tasks.

### L102.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:102)；矩阵：C53

> CUM$-$A is positive in all ten task--seed pairs, and the average difference is larger on Fashion-MNIST.

### L102.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:102)；矩阵：C53

> Directional agreement across seeds or a higher mean does not replace the pre-specified joint uncertainty analysis.

### L104.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:104)；矩阵：C54

> \caption{All six pre-specified paired differences, in percentage points.

### L104.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:104)；矩阵：C54

> Each entry uses a 99.1667\% paired $t$ interval with a Bonferroni correction over six contrasts; under the paired $t$ model the family covers at least 95\%.}

### L123.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:123)；矩阵：C54, C55

> \caption{The four memory-versus-A simultaneous intervals all contain zero, and H2$-$CUM points in opposite directions on the two tasks.

### L123.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:123)；矩阵：C54, C55

> Grey dots are per-seed differences, blue dots with error bars are the means and the Bonferroni simultaneous intervals of Table~\ref{tab:main-contrasts}, the solid line is zero, and the dashed line is the pre-set $+0.5$ pp reference for a feedback benefit.

### L123.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:123)；矩阵：C54, C55

> The dashed line is not a significance boundary; all six contrasts are shown in full.}

### L126.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126)；矩阵：C54, C55

> Figure~\ref{fig:primary} shows all six contrasts in full.

### L126.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126)；矩阵：C54, C55

> All four simultaneous intervals for the memory-versus-A contrasts contain zero, so the primary test does not confirm a significant improvement.

### L126.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126)；矩阵：C54, C55

> H2$-$CUM is $+0.422$ pp on MNIST and $-1.196$ pp on Fashion-MNIST, which is also inconsistent in direction.

### L126.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126)；矩阵：C54, C55

> Both intervals extend above $+0.5$ pp and neither lies inside $[-0.5,+0.5]$ pp, so the results neither exclude an extra benefit of that size nor demonstrate equivalence.

### L126.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:126)；矩阵：C54, C55

> We therefore keep the independent accuracy effect of execution subtraction as an open question.

### L127.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:127)；矩阵：C22

> An equal $J$ only equalises the number of weight unit modifications.

### L127.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:127)；矩阵：C22

> Different rules have different active rows and legal pairs per batch, so they traverse different numbers of samples by the time they reach the same endpoint.

### L127.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:127)；矩阵：C22

> Appendix~\ref{app:raw} lists sample counts, vote batches and timing; these fields describe the comparison boundary and do not justify calling equal modification counts equal data exposure or equal computation.


## \subsection{Shared votes: the mechanical effect of subtraction}\label{sec:shared}

### L129.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:129)；矩阵：C56

> To remove the confound that different weights produce different input votes, we reuse a 32-batch vote sequence generated by A with seed 2026 and feed exactly the same exogenous $V$ to CUM and H2.

### L129.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:129)；矩阵：C56

> Each task uses one sequence with 128 samples per batch; this comparison concerns actions and parameters only, and no new model accuracy is evaluated.

### L131.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:131)；矩阵：C57

> \caption{Mechanical comparison under a shared exogenous $V$. ``Different steps'' means that the weights or the pair list differ at that step; it does not mean that all components of the 31 states differ.}

### L144.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144)；矩阵：C57, C58

> Table~\ref{tab:shared} reports the mechanical comparison.

### L144.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144)；矩阵：C57, C58

> Identical inputs and identical total pair counts still produce different terminal states, so subtraction is not mechanically inert on these sequences.

### L144.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144)；矩阵：C57, C58

> This supports comparing CUM and H2 as different execution policies, but it does not identify the causal source of accuracy differences in free training.

### L144.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144)；矩阵：C57, C58

> In particular, the replay cannot show that subtraction denoises, compensates a bias, or improves long-run classification.

### L144.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:144)；矩阵：C57, C58

> Both methods commit 40832 pairs, that is $J=81664$, on each task.


## \subsection{Random-pairing control}\label{sec:rand}

### L146.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146)；矩阵：C10, C59

> The random-pairing control (RAND) keeps the frozen A mechanism except for coordinate selection.

### L146.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146)；矩阵：C10, C59

> Inside a batch the weights are frozen, votes are the same class-discriminative integer votes, the same $V\neq0$ gate applies, and every committed pair still costs two unit modifications under the same bound and the same cumulative budget.

### L146.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146)；矩阵：C10, C59

> For every class row with $V\neq0$, in ascending class order, RAND draws one uniform random permutation $\rho$ of length $d$ from a dedicated CPU generator and uses $(p_\ell,n_\ell)=(\rho_\ell,\rho_{d-k+\ell})$ for $\ell=1,\ldots,k$, with the seed $1000003+\text{run seed}$ fixed by the protocol.

### L146.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146)；矩阵：C10, C59

> A pair whose endpoint is at the bound is dropped with no replacement or resampling, and only a prefix of the class-then-index pair list is committed.

### L146.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:146)；矩阵：C10, C59

> There is no memory, and the vote values never influence the choice.

### L147.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:147)；矩阵：C59

> RAND is a deliberately weak negative control: it destroys directional information rather than providing a strong competitor.

### L147.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:147)；矩阵：C59

> It therefore tests whether the ranking step matters, and it cannot test the value of residual subtraction or establish superiority over a strong baseline.

### L147.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:147)；矩阵：C59

> Because RAND changes its own weights and therefore its future votes, the comparison is between two complete policies rather than a single-step causal estimate.

### L149.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:149)；矩阵：C60

> \caption{Random-pairing control at the fixed endpoint $J=12{,}748{,}800$.

### L149.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:149)；矩阵：C60

> RAND uses five seeds and the frozen A endpoints serve as the reference arm; differences are $100\times(\text{A}-\text{RAND})$ in percentage points, and SD is the sample standard deviation across the five seeds.

### L149.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:149)；矩阵：C60

> Each task family uses a 97.5\% two-sided paired $t$ interval with four degrees of freedom, so the two comparisons cover at least 95\% jointly under the paired $t$ model.}

### L162.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:162)；矩阵：C61

> Table~\ref{tab:rand} reports the control.

### L162.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:162)；矩阵：C61

> Both simultaneous lower bounds are far above zero and far above the pre-set 0.5 pp interpretation threshold, so under this task and configuration the directional choice is necessary: removing it drives accuracy to near-chance levels.

### L162.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:162)；矩阵：C61

> The result must be read with its limits.

### L162.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:162)；矩阵：C61

> It does not show that the method outperforms strong competitors, and it says nothing about the value of residual subtraction.

### L164.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164)；矩阵：C52, C62, C63

> RAND committed the full quota in every batch, because random weights leave almost every sample below the margin so that all ten class rows satisfy the $V\neq0$ gate; consequently every RAND cell traversed exactly 12 epochs (637200 samples, 4980 vote batches).

### L164.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164)；矩阵：C52, C62, C63

> The two arms are therefore matched on modification budget, not on sample exposure.

### L164.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164)；矩阵：C52, C62, C63

> Some RAND test accuracies fall below the 10\% chance level, which reflects a constant preference for a few classes under random weights rather than an ability to learn less than chance.

### L164.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:164)；矩阵：C52, C62, C63

> The research question was formulated after the A results were known, so this control is an add-on randomised-control protocol, not a pre-registered blind test, and it does not replace or recompute the six memory contrasts.


## \subsection{Real events: a minimal supplement on DVS128 Gesture}\label{sec:events}

### L166.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:166)；矩阵：C64

> The full supplement is reported in Appendix~\ref{app:events}.

### L166.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:166)；矩阵：C64

> On DVS128 Gesture at the fixed endpoint $J=168{,}960$ the three-seed means are $36.458\pm2.842$\% for A, $40.394\pm1.446$\% for CUM and $41.435\pm1.912$\% for H2, and a single real-valued row-zero-sum ridge fit reaches $31.944$\%.

### L166.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:166)；矩阵：C64

> All three descriptive 95\% paired intervals cross zero, so this small sample supports neither a significant improvement nor an equivalence verdict, and it does not change the conclusion drawn from the image tasks.


## \subsection{Same-feature nearest neighbours: a separate best-validation panel}\label{sec:nn}

### L168.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:168)；矩阵：C65

> To avoid comparing only inside the framework, we report an existing same-feature five-method panel.

### L168.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:168)；矩阵：C65

> It covers two tasks and three seeds (2026, 1, 2); all methods use the same features, the same split within a seed, the unique-maximum decision rule and a single layer with 7840 parameters.

### L168.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:168)；矩阵：C65

> The metric is the best validation accuracy within 20 epochs, with 20 validation evaluations and zero test evaluations per cell.

### L168.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:168)；矩阵：C65

> This panel differs from the fixed-$J$ test protocol above and does not match the number of historical modifications.

### L169.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169)；矩阵：C27, C65, C66

> The three-seed means are listed in Appendix~\ref{app:nn}.

### L169.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169)；矩阵：C27, C65, C66

> The zero-sum floating-point linear reference reaches 90.22 on MNIST and 82.80 on Fashion-MNIST, and the multiclass perceptron 90.45 and 84.26, both higher than the three unit-pairing rules (A 87.98 and 78.69, CUM 88.61 and 81.16, H2 88.66 and 81.35), and they belong to the positioning of the present method.

### L169.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169)；矩阵：C27, C65, C66

> The former carries the historical code name \texttt{float\_linear\_free} but centres the weight rows; the latter cannot be called non-integer merely because its dtype is floating point.

### L169.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169)；矩阵：C27, C65, C66

> Neither shares the unit-pairing execution or the historical modification bound, so the differences mix update magnitude, execution choice and cost, and they cannot be attributed to a single constraint.

### L169.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:169)；矩阵：C27, C65, C66

> This panel does not support a general accuracy advantage of TC-CRP, and it is not a theoretical upper bound on its achievable accuracy.


## \subsection{Budget validity and capacity audit}\label{sec:capacity}

### L171.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:171)；矩阵：C67

> Because the bound is part of the model, we also audited the saved weights of all 99 endpoints (90 image validation checkpoints from three arms, five seeds and three budget points, plus 9 event endpoints).

### L171.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:171)；矩阵：C67

> The configured bound is $B_w=10^9$.

### L171.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:171)；矩阵：C67

> The largest absolute weight anywhere is 5467 on the image tasks and 61 on the event task, which is $5.5\times10^{-6}$ and $6.1\times10^{-8}$ of the bound respectively; no coordinate reaches the bound in any saved state, and every row sum is exactly zero.

### L172.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> The snapshot alone does not prove that the bound never bound during training, because per-step drop counts were not recorded.

### L172.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> A run-wide argument closes that gap.

### L172.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> Each started batch changes any coordinate of a row by at most one unit, so $|W_{cj}|$ can never exceed the number of started batches; the endpoint checkpoints record that count, at most 5554 for the images and 66 for the events.

### L172.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> Hence $|W|\le5554\ll10^9$ throughout every run, provided the per-batch invariant holds and resumption does not re-commit a batch, both of which are covered by the frozen core and its synthetic checks.

### L172.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> The weight bound is therefore inactive in these experiments, and this paper studies integer, zero-sum learning under a limited unit-modification budget rather than learning under tight capacity.

### L172.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:172)；矩阵：C67, C68

> We did not retrain with a smaller bound, because choosing a bound from the observed distribution would make the result a selection artefact.

### L173.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:173)；矩阵：C69

> The same audit re-ran the existing 90 validation points from saved predictions and labels instead of re-evaluating models.

### L173.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:173)；矩阵：C69

> Appendix~\ref{app:raw} reports the resulting curve.

### L173.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:173)；矩阵：C69

> Its descriptive pattern is that the memory rules keep a positive mean advantage over A at all three points while the advantage shrinks, and that the H2-versus-CUM ordering reverses between the two tasks at the largest point ($-0.410$, $-0.146$ and $+0.512$ pp on MNIST against $+1.315$, $+0.397$ and $-1.169$ pp on Fashion-MNIST).

### L173.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:173)；矩阵：C69

> These three points carry no significance stars and do not change the primary endpoint or its test.

### L174.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> Four confirmation runs, reported in full in Appendix~\ref{app:routeb}, refine the picture.

### L174.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> First, interpolating the coordinate rule from ranked to uniform with a temperature parameter shows a wide regime in which directional information is sufficient: a tenfold increase in selection randomness leaves MNIST accuracy at 86.5\% against 88.1\% for the ranked endpoint, while selection approaching uniform collapses to 38.3\% (44.7\% on Fashion-MNIST).

### L174.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> Second, when the weight bound is made to bind, with 45--91\% of proposed pairs dropped, all 54 cells still reach the budget with zero row sums, and the H2$-$CUM difference stays unresolved ($+0.05$, $-0.96$ and $+0.76$ pp at $B_w=16,64,256$); the prediction that subtraction helps more under saturation is not supported.

### L174.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> Third, on five fresh seeds the CUM advantage over A excludes zero on both image tasks ($+0.532$ pp, $[+0.061,+1.003]$ on MNIST; $+2.342$ pp, $[+1.114,+3.570]$ on Fashion-MNIST), while H2$-$CUM crosses zero again.

### L174.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> Fourth, the ranking does not survive everywhere: on CIFAR-10 the ranked rule reaches 17.38\% against 16.15\% and 16.53\% for CUM and H2, so the memory advantage is task dependent, whereas random selection remains far below all three at 10.80\%.

### L174.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:174)；矩阵：C12, C13, C14, C15, C17, C18, C19, C70, C71, C72, C73, C74

> A read-only reference that relaxes the unit and budget constraints reaches 91.04\% on MNIST and 82.82\% on Fashion-MNIST, placing the cost of the constraints at about 2.9 and 6.6 pp.


## \section{Discussion and Conclusion}\label{sec:conclusion}

### L176.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:176)；矩阵：C75

> We separated restricted learning into signal formation, unit execution and historical memory, so that each statement has a clear object.

### L176.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:176)；矩阵：C75

> Committed pairs keep the constraints at every committed state, the conditional ranking theorem explains one selection on an unobstructed row, and the memory identity explains how signal and execution enter the ledger.

### L176.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:176)；矩阵：C75

> These properties make the algorithm definable and auditable, but they do not prove that the memory signal is the best direction for a classification task, and they do not guarantee that the budget is exhausted or that a given accuracy is reached.

### L177.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:177)；矩阵：C76, C77

> The experiments separate mechanical effect from task benefit.

### L177.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:177)；矩阵：C76, C77

> Under a shared vote input, subtraction is enough to change actions and weight trajectories; in free training the H2-versus-CUM accuracy difference changes direction across tasks, and the current intervals establish neither a stable benefit nor its absence.

### L177.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:177)；矩阵：C76, C77

> The mean improvement of the memory rules over A has also not passed the pre-specified simultaneous image intervals. ``Historical signal is worth keeping'' is thus an empirical observation supported by the means, while ``subtracting the executed part yields an extra accuracy benefit'' remains an open mechanism question whose resolution would change the conclusion of the paper.

### L178.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:178)；矩阵：C34, C68, C78

> The study has three scope limits.

### L178.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:178)；矩阵：C34, C68, C78

> First, a zero row sum is an algebraic constraint on signed parameters and cannot be read directly as conservation of a non-negative biological resource; the current $B_w$ is also loose, so the experiments do not test learning under strong saturation.

### L178.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:178)；矩阵：C34, C68, C78

> Second, $J$ counts write events and excludes the cost of forming votes, ranking, storing memory and reading samples; the recorded times are not hardware energy evidence.

### L178.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:178)；矩阵：C34, C68, C78

> Third, the model has only a linear readout, and both the image and the event tasks use a fixed first-time representation; the event experiment in particular contains three order seeds and six fixed test subjects and cannot be generalised to full event dynamics or to the subject population.

### L179.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:179)；矩阵：C77, C79

> The current results form a bounded but complete argument: constrained unit updates can be defined precisely and admit feasibility and a conditional local selection guarantee; cross-batch memory has an observable mean effect, and execution subtraction has an identifiable trajectory effect; neither upgrades automatically into a statistically confirmed accuracy advantage.

### L179.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:179)；矩阵：C77, C79

> Keeping these layers apart helps explain the relation between legal actions, changed trajectories and task benefit in learning systems with restricted parameter modification.


## \section*{AI usage statement}

### L183.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183)；矩阵：C80

> Generative AI tools (large language models and coding agents) were used for the following tasks: implementing the method and the experiment scripts; comparing candidate experimental designs; organising mathematical definitions and proofs; retrieving and reading literature; checking existing experiment records; interpreting results; and drafting, translating and typesetting this manuscript.

### L183.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183)；矩阵：C80

> They were also used to execute the pre-approved, hash-frozen experiment scripts; every run, parameter and output is the one recorded in the ledgers listed in Appendix~\ref{app:files}.

### L183.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183)；矩阵：C80

> They were not used to generate, select or alter any reported measurement, figure or dataset, and no number in this paper was produced or adjusted by a language model.

### L183.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183)；矩阵：C80

> No AI tool is credited as an author.

### L183.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:183)；矩阵：C80

> The authors reviewed and edited all AI-assisted output, verified the formulas, claims, citations and numerical values against the code, the original records and the cited sources, and take full responsibility for the content of this submission.


## \section*{Reproducibility statement}

### L185.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:185)；矩阵：C81

> The algorithm is fully defined by (1)--(4) together with the gate, the dropping rule, the commit order and the resumption rule; Appendices~\ref{app:proofs}--\ref{app:encoding} give the proofs, counterexamples, encodings, splits and arithmetic conditions.

### L185.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:185)；矩阵：C81

> Fixed protocols, source snapshots, per-cell records, checkpoint hashes and the audit entries are listed in Appendix~\ref{app:files}.

### L185.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:185)；矩阵：C81

> Synthetic CPU checks cover the invariants, the bound dropping, the budget prefix, the resumption semantics and the arithmetic guards.

### L185.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:185)；矩阵：C81

> The primary image comparison uses five seeds with a shared split per seed, a single fixed test endpoint and one test evaluation per cell; the event supplement and the nearest-neighbour panel follow their own frozen protocols and are reported separately.


## \section*{Ethics statement}

### L187.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187)；矩阵：C34, C82

> This work studies a training rule for spiking neural networks and uses only public benchmark datasets (MNIST, Fashion-MNIST, CIFAR-10 and DVS128 Gesture).

### L187.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187)；矩阵：C34, C82

> It involves no human subjects, no personal or sensitive data, and no deployed model.

### L187.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187)；矩阵：C34, C82

> The intended use is the study of constrained learning dynamics; the main risk is over-reading small accuracy differences, which is why the paper reports intervals and scope limits instead of deployment claims.

### L187.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187)；矩阵：C34, C82

> The authors declare no competing interests.

### L187.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:187)；矩阵：C34, C82

> The unit-modification budget $J$ is an algorithmic accounting device and is not a measurement of energy, latency or hardware cost.


## \section{Proofs and Counterexamples}\label{app:proofs}


## \subsection{Feasibility}\label{app:feas}

### L190.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> The initial state satisfies integrality, the zero row sum and the bound.

### L190.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> For any legal pair $(p,n)$ with $p\ne n$, the action $e_p-e_n$ is integer and its components sum to zero.

### L190.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> Both new values are checked to be inside the bound before the commit, so the bound still holds afterwards; induction over committed pairs gives the parameter invariants.

### L190.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> Since the first $k$ and the last $k$ positions do not overlap when $2k\le d$, and each endpoint appears once in the list, each coordinate of a row takes part in at most one pair per batch.

### L190.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> Dropping pairs or committing a prefix does not break this property.

### L190.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> Every pair adds 2 to $J$, and a pair is committed only when $J+2\le\mathcal B$, so the budget invariant holds.

### L190.S7
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:190)；矩阵：C02, C03, C45

> Resumption continues along the same list cursor and cannot repeat a committed pair or incorporate $U$ again.

### L191.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:191)；矩阵：C45, C47, C48, C49

> The state here is the API state after a complete pair commit.

### L191.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:191)；矩阵：C45, C47, C48, C49

> The proof does not address the transient hardware state between two physical writes and does not assume that they are atomic on arbitrary storage.

### L191.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:191)；矩阵：C45, C47, C48, C49

> If few rows are active, no legal action exists, or the epoch limit is reached, $J$ can be strictly smaller than the budget; this does not violate the upper bound.


## \subsection{Ranking optimality and the Euclidean reading}\label{app:opt}

### L193.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:193)；矩阵：C45, C47, C48, C49

> Any feasible $\delta$ has the same number $m$ of $+1$ and $-1$ entries with $m\le k$.

### L193.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:193)；矩阵：C45, C47, C48, C49

> For a given $m$, exchanging endpoints lets the positive endpoints take the $m$ largest entries and the negative endpoints the $m$ smallest, which yields

### L197.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> When $m<k\le d/2$, $F(m+1)-F(m)=g_{\pi_{m+1}}-g_{\pi_{d-m}}\ge0$.

### L197.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> The maximum is therefore attained at $m=k$, and the complete endpoint set of (3) realises it.

### L197.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> The stable tie rule selects one of the solutions.

### L197.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> If exactly $k$ pairs are executed, $\|\delta\|_2^2=2k$, so minimising $\|g-\delta\|_2^2$ is equivalent to maximising the inner product.

### L197.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> With at most $k$ pairs that norm is not constant; for example, a non-zero constant $V$ gives $g=U=0$, where the zero action is the nearest point while $k$ forced pairs still attain the linear objective.

### L197.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:197)；矩阵：C47

> The two readings must not be conflated.


## \subsection{Two execution conditions that break optimality}\label{app:counter}

### L199.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:199)；矩阵：C48

> Use one-based indices and let $g=(10,9,8,3,2,1)$, $d=6$ and $k=2$.

### L199.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:199)；矩阵：C48

> The frozen pairs are $(1,5)$ and $(2,6)$, and each has linear gain 8.

### L200.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:200)；矩阵：C48

> \textbf{Bound-induced dropping.} Let $B_w=1$ and $W=(0,0,1,0,-1,0)$, whose row sum is zero.

### L200.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:200)；矩阵：C48

> The negative endpoint of pair $(1,5)$ would leave the bound, so it is dropped and only $(2,6)$ with gain 8 remains.

### L200.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:200)；矩阵：C48

> Pair $(1,6)$ is legal with gain 9.

### L200.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:200)；矩阵：C48

> Over the action set that allows at most two pairs and respects this bound, the frozen dropping result is not optimal.

### L201.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:201)；矩阵：C48

> \textbf{Budget prefix.} If the bound blocks nothing but only one pair of budget remains in the whole run, the executor keeps the first pair $(1,5)$ with gain 8, whereas $(1,6)$ would give 9.

### L201.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:201)；矩阵：C48

> A prefix of the original list is therefore not the same as re-solving for the reduced quota.

### L201.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:201)；矩阵：C48

> These counterexamples do not weaken the integrality, row-sum and budget guarantees; they delimit the linear optimality statement.


## \subsection{Memory identity}\label{app:mem}

### L203.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:203)；矩阵：C49

> When a batch starts, $D$ and the CUM/H2 memory receive the same $U$ of that trajectory while $W$ is unchanged.

### L203.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:203)；矩阵：C49

> Each committed action $\delta$ adds $\delta$ to $W$, and only the H2 memory subtracts $\delta$.

### L203.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:203)；矩阵：C49

> By induction from $D=M=W=W_0=0$, every complete commit state satisfies (6).

### L203.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:203)；矩阵：C49

> Saving and pausing do not change these quantities, and resumption does not add $U$ again, so partially committed states also satisfy it.

### L203.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:203)；矩阵：C49

> In two free runs, $D$ is determined by different votes produced by different weights, so the identity can only be used trajectory by trajectory.


## \section{Encoding, Data and Implementation Details}\label{app:encoding}


## \subsection{Image features and splits}\label{app:img-enc}

### L206.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:206)；矩阵：C83

> Image greyscale values are integers $v\in\{0,\ldots,255\}$ with $T=1024$ and 256 quantisation levels, and brighter pixels fire earlier.

### L206.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:206)；矩阵：C83

> For $v>0$, let the segment index be $h=255-v$ and take the midpoint of the integer interval $[4h,4h+3]$ rounded down, that is $x=4(255-v)+1$; $v=0$ produces no spike and uses the silent sentinel 1024.

### L206.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:206)；矩阵：C83

> Each image is flattened to 784 int32 dimensions without a hidden layer, dataset mean or per-line centring.

### L206.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:206)；矩阵：C83

> This is the fixed \texttt{quantized\_latency\_first} encoding, not a per-pixel spike count or event count.

### L207.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:207)；矩阵：C51

> The inherited cache excludes the 1000 samples that a historical loader with seed 1701 held out from the original training set, which gives a pool of 59000 samples.

### L207.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:207)；矩阵：C51

> A new seed uses the first 5900 indices of a CPU \texttt{randperm} for validation and the remaining 53100 for training; another generator with the same seed produces a fresh training permutation each epoch.

### L207.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:207)；矩阵：C51

> The three methods share the split and the order rule within a seed but stop where each reaches its own $J$, so the actual prefix length differs.

### L207.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:207)；矩阵：C51

> Twenty epochs are a training cap rather than a fixed number of epochs for every method.

### L207.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:207)；矩阵：C51

> The 90 validation checkpoints record a budget curve only and were not used to select the test endpoint.


## \subsection{Event features and ridge}\label{app:event-enc}

### L209.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:209)；矩阵：C84

> The training archive contains 98 raw recordings and the test archive 24, and all labelled rows of the 122 recordings were converted into 1176 training and 288 test segments.

### L209.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:209)；矩阵：C84

> Subject identifiers 1--23 are used for training and 24--29 for testing; class 11 (other) is retained, and so are the duplicated labelled segments of class 8.

### L209.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:209)；矩阵：C84

> The test set contains 48 segments of class 8 and 24 of each of the other ten classes, and no segment was removed or rebalanced.

### L210.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:210)；矩阵：C84

> For an annotation start $t_0$ we consider only events in the window $[t_0,\min(t_{\rm end},t_0+10^6))$ microseconds.

### L210.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:210)；矩阵：C84

> A coordinate $(u,v,p)$ maps to $(\lfloor u/4\rfloor,\lfloor v/4\rfloor,p)$.

### L210.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:210)；矩阵：C84

> For each channel we take the smallest actual timestamp $t_{\min}$ and encode $\lfloor1024(t_{\min}-t_0)/10^6\rfloor$; a channel without events is set to 1024.

### L210.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:210)；矩阵：C84

> Taking the smallest timestamp rather than the file order avoids the effect of local timestamp inversions on the first-event definition.

### L210.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:210)；矩阵：C84

> Polarity is a separate channel, and event counts or later event times are not added to the features.

### L211.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:211)；矩阵：C85

> For the ridge reference, training features are $\Phi_i=(x_i-\bar x_i\mathbf1)/1024$, the target $Y$ is one-hot, and the solution is $\alpha=(\Phi\Phi^\top+I)^{-1}Y$ with $W=(\Phi^\top\alpha)^\top$, after which every row is centred.

### L211.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:211)；矩阵：C85

> The value $\lambda=1$ is fixed, the bias is zero, and no validation tuning is performed; with raw inputs at prediction time, a global positive factor and a zero row sum leave the argmax unchanged.

### L211.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:211)；矩阵：C85

> Its row-sum check uses a floating-point tolerance rather than exact integer conservation.


## \subsection{Arithmetic, checkpoints and resource accounting}\label{app:arith}

### L213.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:213)；矩阵：C46

> The reference core refuses to execute when an int64 demand or memory accumulation cannot be certified safe, which prevents silent overflow.

### L213.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:213)；矩阵：C46

> A sufficient condition for exact float64 dot products is that the inputs and weights are exactly representable integers and that $d\max|x|\max|W|\le2^{53}$.

### L213.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:213)；矩阵：C46

> With $\max|x|=1024$ and $B_w=10^9$, the upper bounds are $8.02816\times10^{14}$ for the images and $2.097152\times10^{15}$ for the events, both below $2^{53}$.

### L213.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:213)；矩阵：C46

> This is a conditional certification for the present arithmetic configuration and does not generalise to arbitrary $d$, $B_w$ or run length.

### L214.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:214)；矩阵：C86

> Saved state includes $W$, memory, $J$, the pending pairs and cursor, the data permutation and the random number state.

### L214.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:214)；矩阵：C86

> If a budget point falls inside a batch, \texttt{samples\_seen} already counts every sample that formed the votes of that batch even when part of the actions are not yet committed.

### L214.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:214)；矩阵：C86

> Resumption first consumes the pending actions and does not reread that batch.

### L214.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:214)；矩阵：C86

> Source snapshots, protocols and checkpoint hashes make the algorithm identity of each reported number traceable.

### L215.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:215)；矩阵：C87

> Run records come from a single NVIDIA GeForce RTX 4050 Laptop GPU with a CPU pairing core, in WSL with Python 3.8.5 and PyTorch 2.4.1+cu121.

### L215.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:215)；矩阵：C87

> The complete image training, validation and test window was 729.155 s; the event v1 stopping window was 2.892 s and the v2 window 5.989 s; the random-pairing control used one window of 198.949 s.

### L215.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:215)；矩阵：C87

> These windows include different preparation and saving boundaries, and the event windows include exact reuse, so they cannot be combined into cross-task or cross-entry speed ratios.

### L215.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:215)；矩阵：C87

> No hardware energy was measured.


## \subsection{Update rules of the same-feature neighbours}\label{app:nn-rules}

### L217.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:217)；矩阵：C65, C66

> The floating-point linear reference parameterises a zero row sum as $W_c=P_c-\operatorname{mean}(P_c)\mathbf1$ with $P$ starting at zero, uses SGD with learning rate 0.001, and minimises a batch-mean multiclass hinge $\max(0,1+\max_{c\ne y}s_c-s_y)$.

### L217.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:217)；矩阵：C65, C66

> The multiclass perceptron reference starts from zero $W$, forms the same class-discriminative votes, and applies $W_c\leftarrow W_c+V_c$ directly on active rows without the unit-pairing or row-centring executor.

### L217.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:217)；矩阵：C65, C66

> Both use batch size 128 and the best validation within 20 epochs, and no additional tuning was performed for this manuscript.

### L217.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:217)；矩阵：C65, C66

> They keep the comparable input, architecture and decision rule while relaxing different execution restrictions, so we use them for positioning rather than for a single-factor ablation.


## \section{Raw Values, Statistics and Cost}\label{app:raw}

### L219.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:219)；矩阵：C65, C66

> Table~\ref{tab:raw-img} lists the per-seed image endpoints, Table~\ref{tab:cost} the image cost fields, Table~\ref{tab:raw-event} the per-seed event values, Table~\ref{tab:raw-nn} the per-seed nearest-neighbour validation values, Table~\ref{tab:capacity} the capacity audit, Table~\ref{tab:curve} the existing validation curve and Table~\ref{tab:raw-rand} the per-seed random-pairing results.


## \subsection{Per-seed image endpoints}\label{app:raw-img}

### L222.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:222)；矩阵：C51, C53, C54, C55, C88

> \caption{Per-seed image test accuracy at the fixed endpoint (\%).}

### L242.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:242)；矩阵：C88

> Every cell has denominator 10000 and no tied maximum on the test set.

### L242.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:242)；矩阵：C88

> With the paired difference $d_s$ computed per task and seed, the six primary intervals are

### L246.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:246)；矩阵：C51, C53, C54, C55, C88

> This is the pre-specified paired $t$ interval; the small number of seeds, the historical use of the test set and the across-seed change of the split limit its interpretation and it is not a distribution-free guarantee.

### L246.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:246)；矩阵：C51, C53, C54, C55, C88

> All six contrasts are reported in full, and no uncorrected interval replaces the primary decision.


## \subsection{Image cost fields}\label{app:cost}

### L249.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:249)；矩阵：C22, C87

> \caption{Image cost fields, five-seed means.

### L249.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:249)；矩阵：C22, C87

> Sample traversals may repeat samples, and vote batches are \texttt{vote\_calls} rather than weight writes.}

### L265.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:265)；矩阵：C22, C87

> The recorded time starts after the cell state is initialised or restored and accumulates until the save, so it contains training, any validation already performed, earlier checks and saving overhead, and excludes feature preparation and the later centralised test.

### L265.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:265)；矩阵：C22, C87

> It is not pure kernel time.

### L265.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:265)；矩阵：C22, C87

> All three image methods finish at $J=12748800$, and the per-seed cost fields remain in each cell's \texttt{result.json}.


## \subsection{Per-seed event values and execution volume}\label{app:raw-event}

### L268.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:268)；矩阵：C64, C110

> \caption{Per-seed event test values and execution volume.

### L268.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:268)；矩阵：C64, C110

> The two \texttt{reused=true} cells report \texttt{elapsed\_seconds}=0 because no training was rerun in this stage.}

### L287.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:287)；矩阵：C65, C66

> Each row has denominator 288, and the single ridge fit is 92/288.

### L287.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:287)；矩阵：C65, C66

> The three intervals use $\bar d\pm t_{2,0.975}s_d/\sqrt3$ and describe variation across order seeds only, with no inference about the six test subjects.

### L287.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:287)；矩阵：C65, C66

> All three arms end at $J=168960$.


## \subsection{Per-seed best validation values of the same-feature references}\label{app:raw-nn}

### L290.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:290)；矩阵：C65, C66

> \caption{Per-seed best validation accuracy (\%) of the same-feature panel.}

### L307.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:307)；矩阵：C65, C66

> All entries are best validation percentages without test values, and this three-seed set is not pooled with the five-seed set of Appendix~\ref{app:raw-img} for differences or intervals.

### L307.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:307)；矩阵：C65, C66

> The reference comparison keeps its original 20-epoch protocol without a new parameter search.


## \subsection{Capacity audit of the saved endpoints}\label{app:capacity}

### L310.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:310)；矩阵：C67, C68

> \caption{Capacity audit over all saved endpoints. ``At bound'' counts coordinates whose absolute value equals $B_w=10^9$, and ``max batches'' is the largest number of started batches recorded at any endpoint of that task.}

### L323.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:323)；矩阵：C67, C68

> Every state has exactly zero row sums.

### L323.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:323)；矩阵：C67, C68

> Because each started batch can change a coordinate by at most one unit, $\max|W|$ cannot exceed the number of started batches, and the recorded maxima satisfy this bound.

### L323.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:323)；矩阵：C67, C68

> The bound is therefore inactive in these runs; the capacity-limited regime was not evaluated, and no smaller bound was chosen after seeing the weight distribution.


## \subsection{Existing validation budget curve}\label{app:curve}

### L326.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:326)；矩阵：C69

> \caption{Existing validation curve, recomputed from saved predictions and labels without new model evaluations.

### L326.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:326)；矩阵：C69

> Five-seed mean $\pm$ sample SD (\%), at the three fixed budget points.}

### L342.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:342)；矩阵：C60

> All 90 points were recomputed from the saved prediction tensors and their labels and agreed with the recorded values.

### L342.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:342)；矩阵：C60

> The CUM$-$A mean is $+1.495$, $+1.451$ and $+0.451$ pp on MNIST and $+3.580$, $+2.892$ and $+2.515$ pp on Fashion-MNIST, while H2$-$CUM is $-0.410$, $-0.146$ and $+0.512$ pp on MNIST against $+1.315$, $+0.397$ and $-1.169$ pp on Fashion-MNIST.

### L342.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:342)；矩阵：C60

> These are descriptive readings of an existing curve with no retrospective significance test, and they do not reselect the primary endpoint.


## \subsection{Random-pairing control per seed}\label{app:raw-rand}

### L345.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:345)；矩阵：C60

> \caption{Per-seed random-pairing control results at the fixed endpoint $J=12{,}748{,}800$.}


## \section{Traceable Reproduction Entries}\label{app:files}

### L366.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> Algorithm: core definition and proofs, reference implementation and pairing implementation are archived with the project records under \texttt{docs/budget\_tracking\_v1/} and \texttt{snn\_cuda/snn\_cuda/}.

### L366.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> Images: the fixed protocol and the per-cell records of the equal-$J$ comparison.

### L366.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> Events: the revised protocol, the per-cell records of the v2 run and the stopping record of the original budget.

### L366.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> Mechanism: the shared-vote summary.

### L366.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> Neighbours: the per-cell records of the same-feature panel.

### L366.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> The random-pairing control adds a frozen protocol, an approval record, a ledger, per-cell results, a summary and an independent artifact audit.

### L366.S7
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:366)；矩阵：C89

> The audit verified ten training cells, thirty validation records, ten test records and ten reference endpoints against saved prediction tensors and hashes, and reported no problems.


## \section{Route-B Confirmation Experiments}\label{app:routeb}

### L368.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368)；矩阵：C90, C91, C92

> This appendix reports the confirmation experiments added after the first draft.

### L368.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368)；矩阵：C90, C91, C92

> All runs use the frozen executor of Section~\ref{sec:core}; routing, gating, bound and budget rules are unchanged, and each experiment has its own frozen protocol, cache identity and ledger under \texttt{docs/budget\_tracking\_v1/route\_b\_experiments\_20260923/}.

### L368.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368)；矩阵：C90, C91, C92

> The total is 144 training cells and a recorded wall-clock window of 2882 seconds on one RTX 4050.

### L368.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:368)；矩阵：C90, C91, C92

> No historical record was modified.


## \subsection{Temperature interpolation of the coordinate rule}\label{app:temp}

### L370.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:370)；矩阵：C12, C93

> The temperature selector draws the $k$ positive endpoints as the Gumbel-top-$k$ of the scaled logits $g/(\tau\max|g|+10^{-12})$ and the $k$ negative endpoints from the remaining coordinates with the sign of the logits reversed, so $\tau\to0$ recovers the ranked rule and large $\tau$ approaches uniform sampling.

### L370.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:370)；矩阵：C12, C93

> Settings: MNIST and Fashion-MNIST, seeds 101/211/307, $J=12{,}748{,}800$, $B_w=10^9$; 30 cells, all reaching the budget.

### L372.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:372)；矩阵：C94

> \caption{Temperature interpolation, test accuracy (\%), three-seed mean $\pm$ sample SD.

### L372.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:372)；矩阵：C94

> The last column is the ranked endpoint A from the equal-$J$ protocol (five seeds).}\label{tab:app-temp}

### L383.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:383)；矩阵：C12, C13, C14, C95, C96

> The smallest temperature reproduces the ranked endpoint to within seed noise (88.03 against 88.11 on MNIST), which serves as a consistency check.

### L383.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:383)；矩阵：C12, C13, C14, C95, C96

> Accuracy then falls by only 1.5 pp as $\tau$ grows a thousandfold from 0.01 to 10, and collapses by 48 pp from $\tau=10$ to $\tau=100$.

### L383.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:383)；矩阵：C12, C13, C14, C95, C96

> Directional information therefore has a wide sufficient regime rather than a narrow optimum.


## \subsection{A harder task reverses the memory ranking}\label{app:cifar}

### L385.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:385)；矩阵：C97

> CIFAR-10 is converted with the same encoder as the image tasks: RGB, Rec.601 grey scale, 256 levels and a first-spike latency per pixel, giving $d=1024$.

### L385.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:385)；矩阵：C97

> The 50{,}000 training images form the pool; each seed holds out 5{,}000 for validation and trains on the rest; the test set is 10{,}000.

### L385.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:385)；矩阵：C97

> Seeds 101/211/307; $J\in\{3.19,6.37,12.75\}$ million with the largest point as the test endpoint; 12 cells, all reaching the budget.

### L387.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:387)；矩阵：C97

> \caption{CIFAR-10 first-spike task, test accuracy (\%), three-seed mean $\pm$ sample SD.}\label{tab:app-cifar}

### L397.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:397)；矩阵：C18, C61, C98, C99

> Directional selection is still necessary (A exceeds RAND by 6.6 pp and RAND sits near the 10\% chance level), but the memory rules no longer help: A is ahead of CUM by 1.2 pp and of H2 by 0.9 pp.

### L397.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:397)；矩阵：C18, C61, C98, C99

> The absolute level is low because a single linear readout on grey-scale first spikes is far from the state of the art on this dataset; the experiment is a mechanism replication, not a performance comparison.


## \subsection{When the weight bound actually binds}\label{app:bound}

### L399.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:399)；矩阵：C71, C100

> Here $J=320{,}000$ and $B_w\in\{16,64,256\}$; three arms, two datasets, three seeds, 54 cells, all reaching the budget.

### L399.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:399)；矩阵：C71, C100

> The table reports the fraction of proposed pairs dropped at the bound, test accuracy, the largest $|W|$ and the number of coordinates sitting exactly at the bound (means over seeds).

### L401.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:401)；矩阵：C100

> \caption{Tight-bound regime. ``Drop'' is the fraction of proposed pairs removed because an endpoint was at the bound.

### L401.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:401)；矩阵：C100

> The full table for both datasets appears in \texttt{analysis/e3\_tight\_bound.csv}.}\label{tab:app-bound}

### L421.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:421)；矩阵：C17, C71, C72, C73, C74

> Three points follow.

### L421.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:421)；矩阵：C17, C71, C72, C73, C74

> The bound genuinely binds now, unlike the $10^9$ setting where no coordinate ever reached it.

### L421.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:421)；矩阵：C17, C71, C72, C73, C74

> Feasibility survives the pressure: all 54 cells reach the budget and every row sum stays zero.

### L421.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:421)；矩阵：C17, C71, C72, C73, C74

> And the pre-registered expectation that subtraction would help more under saturation is not supported: H2 minus CUM is $+0.05$, $-0.96$ and $+0.76$ pp at $B_w=16,64,256$, without a consistent sign.


## \subsection{Five fresh seeds}\label{app:seeds}

### L423.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:423)；矩阵：C101

> Seeds 607/709/811/907/1009 were not used in any earlier protocol.

### L423.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:423)；矩阵：C101

> Settings match the equal-$J$ comparison; 30 cells, all reaching $J=12{,}748{,}800$; $B_w=10^9$.

### L425.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:425)；矩阵：C102

> \caption{Fresh seeds: paired test-accuracy differences (pp) with descriptive 95\% paired $t$ intervals.

### L425.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:425)；矩阵：C102

> These intervals are not the pre-registered Bonferroni family.}\label{tab:app-seeds}

### L440.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:440)；矩阵：C15, C16, C102

> The CUM advantage over A excludes zero on both tasks, which the earlier five seeds did not achieve, while H2 minus CUM crosses zero for the third time in this project (after the original image comparison and the event supplement).


## \subsection{Cost of the constraint: a diagnostic reference}\label{app:costref}

### L442.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:442)；矩阵：C103

> The historical H1 arm relaxes the unit-amplitude and support limits; it uses different seeds and a different protocol, so the comparison is a capability reference rather than a paired test.

### L442.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:442)；矩阵：C103

> Its artifacts are read only.

### L444.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:444)；矩阵：C19

> \caption{Constraint cost.

### L444.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:444)；矩阵：C19

> H1 relaxes the unit and budget constraints; A is the fixed-budget ranked rule.

### L444.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:444)；矩阵：C19

> Different seeds and protocols; not paired.}\label{tab:app-h1}

### L457.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:457)；矩阵：C19

> The gap, about 2.9 pp on MNIST and 6.6 pp on Fashion-MNIST, is the price of the constraint we study.

### L457.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:457)；矩阵：C19

> It is a direction, not a matched comparison: seeds, epoch caps and execution rules differ.


## \subsection{Reachability ceiling of the budget axis}\label{app:ceiling}

### L459.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459)；矩阵：C104, C105, C106, C107

> The extended-budget experiment initially requested $J=25{,}497{,}600$ and the first cell stopped at $J=19{,}675{,}904$ after 20 epochs.

### L459.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459)；矩阵：C104, C105, C106, C107

> With 53{,}100 training samples per epoch, a batch of 128 and at most 1{,}280 committed pairs per batch, one epoch admits at most about $1.06\times10^6$ unit actions, so the 20-epoch ceiling is about $2.12\times10^7$; the request was above it.

### L459.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459)；矩阵：C104, C105, C106, C107

> A second attempt with $J=19{,}123{,}200$ completed the ranked arm on all six cells but stopped the cumulative arm at $J=18{,}964{,}736$, showing that the memory arms reach the epoch ceiling earlier because they commit fewer actions per batch.

### L459.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459)；矩阵：C104, C105, C106, C107

> The final point list ends at $J=16{,}000{,}000$, where all 18 cells complete.

### L459.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:459)；矩阵：C104, C105, C106, C107

> Over $J\in\{3.19,6.37,12.75,16.00\}$ million the memory advantage stays positive and no new crossing appears; the two largest memory readings are slightly below their own peak at 12.75 million (MNIST $-0.25$ and $-0.80$ pp, Fashion-MNIST $-0.86$ and $-0.58$ pp) with only three seeds, so we report this as descriptive rather than as saturation.

### L460.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:460)；矩阵：C108

> This manuscript added no training beyond these cells and no model evaluation beyond the per-cell test calls recorded in the ledgers.


## \section{Same-feature best-validation panel}\label{app:nn}

### L463.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:463)；矩阵：C65, C27

> \caption{Same-feature nearest neighbours: three-seed mean of the best validation accuracy within 20 epochs (\%).

### L463.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:463)；矩阵：C65, C27

> These are validation rather than test results, and the panel is not matched on historical modification counts.}

### L478.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:478)；矩阵：C65

> The panel uses the same features, the same split within a seed, the unique-maximum decision rule and a single layer with 7840 parameters for all five methods, over seeds 2026, 1 and 2.

### L478.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:478)；矩阵：C65

> The metric is the best validation accuracy within 20 epochs, with 20 validation evaluations and zero test evaluations per cell.


## \section{Real-event supplement: DVS128 Gesture}\label{app:events}

### L480.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:480)；矩阵：C84

> DVS128 Gesture \citep{DVS17} uses the official subject-disjoint split: 1176 labelled segments from 23 training subjects and 288 segments from 6 test subjects.

### L480.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:480)；矩阵：C84

> For each segment we keep only events within one second of the start and not beyond the annotated end; the $128\times128$ space is pooled to $32\times32$ with both polarities, and the integer latency of the first event in each channel forms a 2048-dimensional input.

### L480.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:480)；矩阵：C84

> The representation comes from real events but does not retain later spikes of the same channel.

### L481.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> The budget was revised once, transparently.

### L481.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> With the original endpoint $J=337920$, A with seed 101 reached the endpoint while CUM with seed 101 reached only $J=302080$ after 20 epochs and the queue stopped at that gate; no event validation or test accuracy was evaluated at that time.

### L481.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> Based on training reachability the endpoint was then set to $J=168960$, the two corresponding saved states were reused exactly, and the remaining seven cells were trained.

### L481.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> The three seeds 101, 211 and 307 change only the training order, with no validation-based selection.

### L481.S5
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> One ridge fit with fixed $\lambda=1$ was added, and ten test evaluations were run after all models were frozen.

### L481.S6
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:481)；矩阵：C109

> The revision and the reuse mean that this set of results is a descriptive supplement rather than a confirmation of the original budget protocol.

### L483.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:483)；矩阵：C64, C110

> \caption{Event test accuracy at the fixed endpoint $J=168{,}960$ (\%).

### L483.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:483)；矩阵：C64, C110

> A/CUM/H2 are three-seed means $\pm$ sample SD; the ridge entry is a single real-valued row-zero-sum fit without an equal-$J$ constraint and without a cross-seed SD.}

### L498.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:498)；矩阵：C64, C110

> \caption{Event paired differences with descriptive 95\% paired $t$ intervals (pp).

### L498.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:498)；矩阵：C64, C110

> The intervals are not multiplicity-adjusted and reflect variation across three order seeds rather than uncertainty over the subject population.}

### L514.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:514)；矩阵：C110

> \caption{Both memory rules lie above A on the real event endpoint, while all three intervals cross zero.

### L514.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:514)；矩阵：C110

> The panels show per-seed test accuracy for the three integer rules with a mean line for each method; the dashed line is the single ridge result of 31.944\%.

### L514.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:514)；矩阵：C110

> No interval error bars are drawn here, and the statistical intervals are given in Table~\ref{tab:event-contrasts}.}

### L517.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:517)；矩阵：C110

> Table~\ref{tab:event-acc} reports the endpoint accuracies and Figure~\ref{fig:event} the per-seed values.

### L517.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:517)；矩阵：C110

> Both memory rules have a higher mean than A, and the three per-seed H2$-$CUM differences are all positive with an average of $+1.042$ pp.

### L517.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:517)；矩阵：C110

> All three intervals cross zero, so this small sample supports neither a significant improvement nor an equivalence verdict.

### L517.S4
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:517)；矩阵：C110

> The observation supplements the runnability and mechanism comparison on a real event input, and it does not change the conclusion that the extra benefit remains uncertain on the image tasks.

### L518.S1
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:518)；矩阵：C85, C111

> The ridge reference uses the same input representation; features are centred first and every weight row is centred after the fit, so it is a real-valued row-zero-sum reference in the floating-point sense.

### L518.S2
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:518)；矩阵：C85, C111

> It has no integer unit modifications and no matched historical write cost, and it uses a single fixed $\lambda=1$ fit without tuning, so its 92/288 result does not represent the best linear model for this representation.

### L518.S3
位置：[原文](D:/works/tc_crp/docs/budget_tracking_v1/english_draft_v1/main_en.tex:518)；矩阵：C85, C111

> The overall accuracy also indicates that this first-event linear system does not yet demonstrate an advantage on complex gesture temporal modelling.
