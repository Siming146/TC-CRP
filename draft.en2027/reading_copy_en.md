# TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers

English reading copy (32 pages). Formulas and tables lose their layout here; use the PDF for the authoritative version.

## Page 1

Under review as a conference paper at ICLR 2027
TC-CRP: BUDGETED INTEGER LEARNING
THROUGH ZERO-SUM WEIGHT TRANSFERS
Anonymous authors
Paper under double-blind review
ABSTRACT
Biological synapses have bounded capacity, and their changes are constrained by
the units that constitute them. Programmable synaptic devices face correspond-
ing limits in conductance range and write endurance, with each parameter change
requiring programming operations. These constraints motivate learning rules that
turn desired changes into useful actions within a ﬁnite write allowance. We intro-
duce TC-CRP, which converts class-discriminative learning signals into budget-
constrained, zero-sum integer weight transfers. Votes identify coordinates worth
modifying, and an executor realises their priorities as paired ±1 updates. Each
pair costs two unit writes; a batch quota and a cumulative ledger control param-
eter modiﬁcation throughout training. Complete-pair commits preserve integer
weights, exact row balance and coordinate bounds, making the write allowance
enforceable as learning proceeds. With full unobstructed execution, ranked se-
lection maximises per-row alignment with the learning signal over the prescribed
unit-action set, providing a principled basis for allocating limited writes. Because
coordinates are bounded and the budget is spent across batches, a batch’s proposed
changes may require decisions about what to carry forward. Historical accumula-
tion and execution subtraction let later priorities reﬂect past signals while retaining
the same legal actions. At matched write counts on the two primary image tasks,
directional selection outperforms a random-coordinate control. TC-CRP thus con-
nects controllable parameter-modiﬁcation cost with supervised learning and pro-
vides a framework for examining how update selection and historical memory use
a limited write allowance.
1
INTRODUCTION
Learning from spike timing requires adjusting synaptic weights so that temporal input patterns sup-
port reliable decisions. For on-device adaptation, this learning must operate through the parame-
ter changes available to the synaptic implementation: multi-memristive synapses use programming
pulses, and analog in-memory training must account for conductance range and device endurance
(Boybat et al., 2018; Rasch et al., 2024). Allocating a ﬁnite number of writes to useful weight
changes is therefore a concrete training problem for classiﬁers that read spike or event timing.
EventProp provides exact gradients for spiking networks, while NITRO-D develops integer-only
neural-network training (Wunderlich & Pehle, 2021; Pirillo et al., 2025). Error feedback carries
information across compressed updates, including in constrained optimisation, and residual learning
addresses non-ideal pulse responses in resistive devices (Karimireddy et al., 2019; Islamov et al.,
2025; Wu et al., 2026). These advances motivate a further question when integer unit steps, row
conservation and a cumulative write limit are required together: how should a learning signal select
useful parameter changes while satisfying all three requirements throughout training?
To address these issues, we introduce Task-driven Competition for Constrained Redistribution of
Parameters (TC-CRP), a supervised learning rule that allocates a ﬁnite write allowance through
zero-sum integer weight transfers. In the primary setting, we study a classiﬁer that reads integer ﬁrst-
spike latencies and assigns classes with linear scores, and we further probe preliminary two-layer
extensions and constrained readouts atop frozen conventional features in Appendix K. Its elementary
update adds one to one coordinate and subtracts one from another in the same weight row, preserving
the row sum at a cost of two unit writes. The rule admits a pair only when both coordinates remain
1

## Page 2

Under review as a conference paper at ICLR 2027
within bounds and the remaining budget covers the complete transfer. This construction makes the
modiﬁcation cost controllable at every update: even a later reversal consumes additional writes, so
the budget accounts for the full learning history. By preserving valid weights at each update, this
construction also removes the need for a separate corrective update. The guarantee applies along
the learning trajectory, where each completed update must remain usable for the next decision.
Because the resource constraint applies to the sequence of modiﬁcations, enforcing it requires the
write history alongside the ﬁnal weights.
Within this write allowance, TC-CRP uses class-discriminative votes to choose which coordinates
to modify. When the true class fails to beat its strongest competitor, the input contributes positively
to the true-class row and negatively to the competing row; aggregated votes then rank coordinates
within each active row. Selecting at most k pairs limits each row to 2k unit writes per batch, while
the cumulative count J controls total parameter modiﬁcation. Under full unobstructed execution,
ranked selection maximises per-row linear alignment with the priority signal over the prescribed
unit-action set. Zero row sums additionally make class scores invariant to a common additive shift
of the encoded latencies. Thus the same paired action supports directed learning, a controlled write
cost and sensitivity to relative encoded timing. The rule turns a potentially dense vote into a sparse
set of actual weight changes. A small per-row quota directly limits modiﬁcation work while allowing
all input coordinates to compete for that quota. The optimisation statement explains why the chosen
endpoints are useful: among the prescribed unit changes in that setting, they follow the priority
signal most closely.
These per-batch choices also raise a temporal allocation problem: a quota, a coordinate bound or
the remaining budget can restrict how much of a learning signal is expressed immediately. We
therefore compare three ways of assigning priorities within the same action set. The default rule
A uses the current signal; CUM carries accumulated centred demand; H2 additionally subtracts
committed actions, allowing subsequent priorities to reﬂect both demand and execution history.
All three share the same integer, row-balance, bound and budget guarantees. With the permitted
parameter modiﬁcations held ﬁxed, these rules let us distinguish the contributions of directional
selection, retained signals and executed changes (Section 3.3). Accumulation lets information from
earlier batches inﬂuence a later choice even when the immediate write quota is small. Execution
subtraction distinguishes demand already expressed through committed actions from demand merely
retained in memory. Comparing CUM with H2 therefore tests a speciﬁc question about learning
history: whether using the record of executed changes improves allocation beyond accumulation
alone.
We evaluate these choices through matched-write classiﬁcation comparisons and controlled tests of
update selection and memory (Section 5). At the ﬁxed terminal write count, A exceeds the speciﬁed
random-coordinate control by 76.554 percentage points on MNIST and 66.620 on Fashion-MNIST,
demonstrating the value of directional selection. Memory variants attain higher mean accuracy than
A on both primary image tasks, on DVS128 Gesture and on N-MNIST; the primary simultane-
ous intervals for the image-task gains include zero. Shared-vote experiments further isolate how
execution subtraction changes action trajectories, showing how the memory rules redirect subse-
quent writes. Additional experiments in Appendices J–L benchmark TC-CRP at matched cumula-
tive writes against adapted Manhattan sign updates, threshold-triggered residual accumulation, and
budgeted integer S4NN, isolate row conservation via an unpaired ±1 ablation, probe two-layer pro-
totypes and frozen-feature CIFAR10-DVS readouts, and quantify persistent training memory and
software runtime.
Our contributions are threefold.
• Learning with a controllable write cost.
TC-CRP allocates a ﬁnite parameter-
modiﬁcation allowance through supervised zero-sum unit transfers, enforcing the cumu-
lative limit throughout training (Section 3).
• Constraint-preserving, directed updates. Complete pairs retain integer weights, row bal-
ance and bounds; ranked selection has an exact alignment objective under full unobstructed
execution (Section 4).
• Evidence on direction, memory, and scope. Matched-write comparisons (both internal
and against adapted external rules), shared-vote tests, unpaired ±1 ablations, and prelimi-
nary multilayer and frozen-feature probes establish the role of directional selection, isolate
2

## Page 3

Under review as a conference paper at ICLR 2027
how historical demand and executed actions shape subsequent updates, and delineate cur-
rent scope, storage, and scaling trade-offs (Section 5; Appendices J–L).
2
RELATED WORK
Class-discriminative updates. The max-score update of Crammer and Singer adds x to the true
class and subtracts x from the highest-scoring wrong class (Crammer & Singer, 2003). Our super-
vised vote follows that direction. We freeze weights within a batch, aggregate votes, and pass the
result through a row-wise zero-sum integer unit executor. The analysis therefore addresses batch
aggregation, a ﬁxed quota and a history of budget truncation.
Discrete updates and error feedback. signSGD compresses communication by transmitting gra-
dient signs (Bernstein et al., 2018), coarse-grain Manhattan updates apply ﬁxed-magnitude sign
steps to memristive crossbars (Prezioso et al., 2015), and NITRO-D combines local error signals
with IntegerSGD for integer CNNs (Pirillo et al., 2025). These methods address representation,
pulse granularity, and communication. Our action-selection problem couples integer unit steps, a
zero row sum and a bound on historical writes; a compressed or sign-based update still needs an
execution rule when these three requirements apply together.
Error feedback stores compression error for later updates (Karimireddy et al., 2019); sparsiﬁed SGD
with memory explicitly accumulates and subtracts transmitted updates (Stich et al., 2018). In com-
putational memory, mixed-precision training accumulates updates in high precision and programs
the resistive device only when the residual crosses a magnitude threshold (Nandakumar et al., 2020).
Safe-EF addresses non-smooth constrained optimisation (Islamov et al., 2025), and dual averaging
has been combined with EControl for composite objectives (Gao et al., 2025). Error diffusion com-
pensates requested-versus-implemented setpoints in discrete-time control (Bernstein et al., 2016),
while residual learning has been studied for pulse-updated resistive devices with limited response
granularity (Wu et al., 2026). We examine accumulation and subtraction within an executor with
paired zero-sum unit actions, a V̸ = 0 gate, bound-induced dropping and a run-wide budget preﬁx.
CUM isolates accumulation from execution subtraction; the resulting analysis concerns this action
set and its budget, and Appendix J compares TC-CRP against adapted Manhattan and threshold-
accumulation rules at matched cumulative writes.
Temporal coding and event learning. EventProp computes exact gradients with the adjoint method
and jump conditions (Wunderlich & Pehle, 2021), while S4NN trains multilayer single-spike net-
works via temporal backpropagation (Kheradpisheh & Masquelier, 2020). Our primary evaluation
forms integer inputs from ﬁrst-spike or ﬁrst-event latencies and decides with a linear score layer,
concentrating the study on restricted weight learning; Appendices J–K additionally test a budgeted
integer S4NN adaptation, two-layer prototypes, and constrained readouts on frozen conventional
features (analogous in workﬂow to edge readout adaptation (BrainChip Inc., 2026)). In the DVS
Gesture experiment (Amir et al., 2017), each pooled channel contributes its ﬁrst event within the
ﬁrst second. The task tests this compressed latency representation and its weight updates.
Integer training in spiking networks. I-LIF uses integer-valued training activations and spike-
driven inference (Luo et al., 2024); full-integer online training also addresses convolutional and
recurrent SNNs (Gomez & Tang, 2025). Integer representation determines numerical values, while
a historical unit-modiﬁcation budget accounts for executed changes. NeuroTrain surveys training
signals and locality in SNNs (Caviglia et al., 2026). Our writes stay within a row; vote formation
uses labels and competing-class scores, and action selection sorts coordinates within that row.
Cost accounting. The budget J counts committed unit writes, while recorded wall-clock time
is reported separately. Hardware energy depends on implementation and activity: an analytical
comparison of rate-coded SNN inference with quantised networks ﬁnds advantages only in partic-
ular spike-rate and time-window regimes once data movement is counted (Yan et al., 2026). Our
experiments measure the write count and elapsed time, alongside block writeback locality, write
concentration, and host CPU+GPU platform energy in Appendix L.
TC-CRP brings class-discriminative votes and historical priorities into one explicitly budgeted ac-
tion sequence. The executor preserves feasibility at every complete commit and gives each selected
transfer a known write cost. Ranked selection supplies an exact per-row objective under full un-
obstructed execution, and shared-vote experiments isolate how execution subtraction changes the
3

## Page 4

Under review as a conference paper at ICLR 2027
Figure 1: The TC-CRP execution pipeline turns discriminative votes into legal unit updates. Each
batch forms a centred demand U, ranks coordinates by priority g, and proposes k pairs with one
increment and one decrement each. The executor checks both endpoints and the remaining budget
before committing a pair. Bound dropping (1) and budget-preﬁx truncation (2) determine which
proposals survive. The dashed edge traces the effect of committed updates on subsequent votes; the
grey block shows optional cross-batch memory.
trajectory. This organisation connects learning signals to the actions a constrained parameter store
is allowed to execute, while letting the experiments identify which choices improve classiﬁcation.
3
PROBLEM SETUP AND TC-CRP
Figure 1 connects class-discriminative votes, coordinate ranking and paired weight transfers, with
optional memory supplying priorities across batches.
3.1
PARAMETERS, DECISION RULE, AND COST
Let a sample be (xi, yi) with xi ∈Zd and yi ∈{1, . . . , C}. In the core formulation, the model is
a single linear layer: W ∈ZC×d starts from W0 = 0, every row satisﬁes 1⊤Wc = 0, and |Wcj| ≤
Bw; Appendix K additionally probes two-layer prototypes and frozen-frontend linear readouts under
the same cumulative write ledger. Prediction takes the unique maximum of W ⊤
c xi, counting a tied
maximum as an error. TTFS encodes the input latencies; the classiﬁer reads linear scores.
Each action adds one to one coordinate and subtracts one from another coordinate in the same
row. Training cost is J = 2Npair, where Npair is the number of complete pairs committed in the
history, and the even total budget is B. This counts every weight unit modiﬁcation, including writes
later cancelled by a reverse modiﬁcation. Row-sum conservation allows the weight L1 norm to
grow: (0, 0) →(1, −1) keeps the row sum and increases L1. Algebraic row sum, terminal weight
magnitude and cumulative modiﬁcation budget thus constrain different aspects of the execution.
3.2
COMPACT CORE DEFINITION
Fix 1 ≤k ≤⌊d/2⌋and Bw ≥1, with all memories initialised to zero. Inside batch t with index set
It the pre-batch weights are frozen:
sic = W ⊤
c xi,
ri = arg max
c̸=yi sic,
ai = 1[siyi ≤siri],
(1)
Vt,c =
X
i∈It
ai (1[yi = c] −1[ri = c]) xi,
Ut,c = dVt,c −(1⊤Vt,c)1.
(2)
Ties between competing classes take the smallest class index. The memoryless A rule sets gt = Vt;
CUM and H2 set f
Mt = Mt−1 + Ut and gt = f
Mt. Only rows with Vt,c̸ = 0 act: the coordinates are
4

## Page 5

Under review as a conference paper at ICLR 2027
sorted by g in descending order, with equal values ordered by ascending index, to give πc, and the
rule proposes
(pcℓ, ncℓ) = (πc,ℓ, πc,d−k+ℓ),
δcℓ= epcℓ−encℓ,
ℓ= 1, . . . , k.
(3)
If either endpoint would leave the bound after its unit step, the whole pair is dropped and no re-
placement is drawn. The surviving pairs are ordered by class index and then by ℓ, and only a preﬁx
of complete pairs satisfying J + 2 ≤B is committed. Writing ∆Wt for the sum of the committed
actions and nt for the number of committed pairs,
Wt = Wt−1 + ∆Wt,
Jt = Jt−1 + 2nt,
Mt = f
Mt −1[H2] ∆Wt
(CUM, H2).
(4)
The demand U of a batch is incorporated exactly once. If the run is saved or reaches an intermediate
budget point inside a batch, the original pair list and the commit cursor are retained; resumption
continues the commit without recomputing V or adding U again, and H2 subtracts only what was
actually committed. Equation (4) describes a complete batch; a partially committed state uses the
same f
Mt of that batch together with the modiﬁcations committed so far.
3.3
THE THREE RULES AND EXECUTION SEMANTICS
A is the memoryless default rule of the framework. Its ranking may use either V or U, because
(2) only rescales a row by a positive factor and shifts it by a constant, which leaves the coordinate
order unchanged. CUM and H2 rank by their own historical memory, and the subtraction in H2 can
change the relative priority of the next batch and, through W, the future votes. The two rules may
therefore commit different actions and, in free training, receive different subsequent signals.
“Demand” denotes the integer centred signal of (2). The unit-pair executor determines actual writes.
The factor d leaves A’s ranking unchanged and sets the relative scale between signal accumulation
and unit subtraction in H2; changing it changes the memory rule. We retain this scale throughout
the main experiments and examine calibration separately in Appendix I.
The gate and pairing order are part of the algorithm. Only rows with V̸ = 0 act, even if inactive
rows hold memory; a non-zero constant V can produce U = 0 and still select pairs by the tie rule.
The negative endpoints in (3) retain the original order of the last k entries in the descending list.
Under complete execution the endpoint set determines the linear objective; under pair dropping or
preﬁx commits the pairing order determines which actions survive. Fixed class order allocates any
limited remaining budget as a class-ordered preﬁx. These rules align the formulas, experiments and
resumable implementation.
4
THEORETICAL PROPERTIES
The properties below treat safe arithmetic and complete pairs as the state-commit boundary; proofs
are in Appendix A.
Proposition 1 (feasibility). Starting from zero, after any committed complete pair the weights
remain integers, every row sum stays zero, and the bound holds. Inside a batch each coordinate of
a row is modiﬁed at most once, and each row commits at most k pairs; throughout the run J ≤B.
The statement allows in-batch budget truncation and does not guarantee that the budget is reached
within a ﬁnite number of epochs.
Each pair contains one +1 and one −1; the two ends of the sorted list are disjoint, the bound check
precedes commitment, and the budget increases in whole pairs. The implementation protects ﬁnite
integer ranges: weights use int32, memories and centred demands use int64, and ﬂoat64 scoring
stays within the range of exactly representable integer dot products. Proposition 1 establishes inte-
grality and conservation for every committed update state.
Proposition 2 (conditional per-row linear optimality). For a row that satisﬁes the V̸ = 0 gate,
if no candidate is blocked by the bound and the run is not truncated by the budget preﬁx, its action
Pk(g) satisﬁes
Pk(g) ∈arg
max
δ∈{−1,0,1}d, 1⊤δ=0, ∥δ∥1≤2k g⊤δ.
(5)
5

## Page 6

Under review as a conference paper at ICLR 2027
Moving a positive endpoint to a larger g and a negative endpoint to a smaller g weakly increases the
objective; with k ≤d/2, ﬁlling up to k pairs does likewise. The statement holds for A’s current-
batch signal and for the respective memory signals of CUM and H2. On the action set with exactly k
pairs, every action has squared norm 2k, so maximising the inner product also minimises Euclidean
distance to g. Allowing fewer pairs changes the action norm and the distance objective.
Bound-induced dropping and budget preﬁxes preserve Proposition 1 while changing the selection
problem: Appendix A gives a case where the committed action gains 8 and another feasible action
gains 9. Proposition 2 characterises unobstructed per-row unit selection. The experiments examine
how those local choices affect prediction across batches.
Proposition 3 (memory identity). Let D be the sum of the U of all batches that have started, includ-
ing the current batch whose signal has been incorporated but whose pairs are not fully committed.
On each trajectory,
MCUM = D,
MH2 = D −(W −W0).
(6)
The identity follows by induction: starting a batch adds the same U to D and to memory, while
every committed action adds δ to W and subtracts δ from H2 memory. Each identity refers to its
own training trajectory, whose accumulated demand D can differ between CUM and H2. Thus
subtraction has an exact ledger interpretation; its classiﬁcation effect is measured separately.
5
EXPERIMENTS
5.1
COMPARISON QUESTIONS AND COMMON SETUP
The experiments test constraint preservation, the classiﬁcation effect of directional selection, and
the effects of accumulation and execution subtraction. We audit committed states and the conditions
of Proposition 2 (Section 5.2), isolate ranked selection with a random-coordinate control at equal J
(Section 5.3), and test execution subtraction under shared votes (Section 5.4). Fixed-J classiﬁca-
tion results and same-feature references then place these mechanisms in task context (Appendices C
and F). Real-event supplements and separate calibration diagnostics probe their behaviour in addi-
tional settings.
A/CUM/H2 all start from zero weights, and the memory rules start from zero memory; batch size is
128, k = 128, the margin threshold is 1, Bw = 109, and tied predictions count as errors. The image
tasks use d = 784 and C = 10; the event task uses d = 2048 and C = 11 for DVS128 Gesture
and d = 2312 and C = 10 for N-MNIST. We freeze the encoding, the executor and the decision
rule, and vary only the ranking signal: the current-batch vote of A, the accumulated memory of
CUM, and the execution-subtracted memory of H2. Accuracy is reported in percent, differences in
percentage points (pp), and ± denotes the sample standard deviation across seeds. Original ﬁles and
code entries are listed in Appendix D, and per-seed primary values are in Appendix C.
MNIST (LeCun et al., 1998) and Fashion-MNIST (Xiao et al., 2017) both use integer TTFS inputs.
The inherited cache provides a pool of 59000 samples; each seed then splits it into 53100 training
and 5900 validation samples, with a test set of 10000. The ﬁve seeds are 101, 211, 307, 401 and
503, and they change both the split and the training order, while initialisation stays at zero. Within a
seed the three methods share the split and the order-generation rule.
With Ntrain = 53,100 and batch size 128 (⌈Ntrain/128⌉= 415 batches per pass), one pass has
maximum theoretical write capacity 2kC⌈Ntrain/128⌉= 1,062,400. The pre-speciﬁed validation
points are multipliers q ∈{3, 6, 12} of this capacity, J = 3187200, 6374400 and 12748800; these
measure capacity multiples rather than actual epochs, since inactive rows alter batch progression.
The primary result uses the ﬁxed test endpoint at the largest J; all 30 training cells reached it, and
each was tested once after training. The test set was also used in earlier work of this project, so the
results are comparisons under a ﬁxed protocol.
An equal J matches the number of committed weight-unit modiﬁcations. Active rows and legal
pairs vary across rules, so sample exposure and computation vary by the time each reaches that
endpoint (Appendix C).
Beyond these primary comparisons, Appendix E tests selection temperature, CIFAR-10 inputs,
smaller weight bounds, new seeds, larger write budgets and the less restricted H1 rule. Five fresh
6

## Page 7

Under review as a conference paper at ICLR 2027
Table 1: Random-pairing control at the ﬁxed endpoint J = 12,748,800. RAND uses ﬁve seeds and
the frozen A endpoints serve as the reference arm; differences are 100×(A−RAND) in percentage
points, and SD is the sample standard deviation across the ﬁve seeds. Each task family uses a 97.5%
two-sided paired t interval with four degrees of freedom, so the two comparisons cover at least 95%
jointly under the paired t model.
Task
RAND (%)
A (%)
Mean diff. (pp)
SD (pp)
Simultaneous (pp)
MNIST
11.558 ± 2.518
88.112
+76.554
2.495
[72.654, 80.454]
Fashion-MNIST
9.612 ± 6.621
76.232
+66.620
5.914
[57.375, 75.865]
seeds give CUM−A differences of +0.532 and +2.342 pp, with descriptive 95% intervals exclud-
ing zero. On CIFAR-10, mean accuracy is 17.38% for A, 16.15% for CUM and 16.53% for H2.
Smaller bounds preserve feasibility while the beneﬁt of subtraction varies with conﬁguration. The
temperature study probes cumulative memory, and H1 supplies an unpaired capability reference.
5.2
BUDGET VALIDITY AND CAPACITY AUDIT
Because the bound is part of the model, we also audited the saved weights of all 99 endpoints
(90 image validation checkpoints from three arms, ﬁve seeds and three budget points, plus 9 event
endpoints). The conﬁgured bound is Bw = 109, chosen in the primary runs to isolate priority-
allocation behaviour without endpoint saturation. The largest absolute weight anywhere is 5467
on the image tasks and 61 on the event task, which is 5.5 × 10−6 and 6.1 × 10−8 of the bound
respectively; no coordinate reaches the bound in any saved state, and every row sum is exactly zero.
A run-wide argument complements the snapshots: each started batch changes any coordinate by at
most one unit, and the maximum recorded batch counts are 5554 for images and 66 for events. With
resumption protected against recommitting a batch by the core’s synthetic checks, the conﬁgured
bound stays inactive in these runs. Appendix E.3 separately evaluates binding bounds (Table 14):
at Bw = 16 and J = 320,000, MNIST A/CUM/H2 reach 85.56%/86.44%/86.39% (three-seed test
means) while rejecting 45.1%/90.6%/90.7% of proposed pairs at the bound, with all 54 grid runs
reaching their budgets and preserving exact zero row sums.
The same audit recomputed all 90 existing validation points from saved predictions and labels. Ap-
pendix C reports the curve. Memory rules have a positive mean advantage over A at all three points,
with a shrinking gap. The H2-versus-CUM ordering reverses between tasks at the largest point
(−0.410, −0.146 and +0.512 pp on MNIST against +1.315, +0.397 and −1.169 pp on Fashion-
MNIST). The ﬁxed test endpoint remains the primary comparison.
5.3
RANDOM-PAIRING CONTROL
RAND changes A’s coordinate selection while retaining its vote-generation rule, V̸ = 0 gate, bound
checks and budget accounting. The resulting weight trajectories generate different numerical votes.
In each active row, in ascending class order, RAND draws a uniform permutation ρ from a dedicated
CPU generator seeded by 1000003 + run seed and proposes (ρℓ, ρd−k+ℓ), ℓ= 1, . . . , k. Blocked
pairs are dropped, and the remaining budget admits a preﬁx of complete pairs. RAND selects
coordinates independently of vote magnitude and stores no memory.
RAND isolates the contribution of directional ranking by replacing A’s coordinate order with a uni-
form random permutation while retaining the same executor. At equal J, the comparison measures
the classiﬁcation effect of these two complete policies, including the future votes generated by their
evolving weights. Table 1 shows that A outperforms RAND on both tasks at equal J. Both si-
multaneous lower bounds exceed zero and the pre-set 0.5 pp interpretation threshold. Directional
selection therefore has a substantial effect in the tested setting.
All RAND cells committed the full quota and traversed 637200 samples in 4980 vote batches (12
epochs), compared with A’s mean traversals of 685507.2 and 659702.4 on the two tasks. The contrast
matches committed modiﬁcations while exposing the policies to different sample counts. Some
RAND cells score below 10%. The control was designed after A’s results were known; the six
primary memory contrasts retain their original protocol.
7

## Page 8

Under review as a conference paper at ICLR 2027
Table 2: Mechanical comparison under a shared exogenous V . “Different steps” means that the
weights or the pair list differ at that step; it does not mean that all components of the 31 states differ.
Task
Batches
First step
Differing steps
Terminal L1 difference
MNIST
32
identical
31/32
4008
Fashion-MNIST
32
identical
31/32
604
Table 3: Test accuracy at the ﬁxed endpoint: mean ± sample standard deviation across ﬁve seeds
(%). MNIST and Fashion-MNIST are image tasks at J = 12,748,800. N-MNIST is an event task
with d = 2312, evaluated at its own reachable endpoint J = 14,407,680.
Method
MNIST
Fashion-MNIST
N-MNIST
A
88.112 ± 0.474
76.232 ± 1.590
76.90 ± 1.10
CUM
88.454 ± 0.379
79.298 ± 0.440
87.07 ± 0.55
H2
88.876 ± 0.546
78.102 ± 0.954
87.82 ± 0.30
5.4
SHARED VOTES: THE MECHANICAL EFFECT OF SUBTRACTION
We feed CUM and H2 the same 32-batch vote sequence generated by A with seed 2026. Each task
uses one sequence of 128-sample batches. Holding V ﬁxed isolates changes in actions and parameter
states caused by the memory update. Table 2 isolates the mechanical effect of subtraction: identical
vote inputs and pair counts lead CUM and H2 to different terminal states. Both commit 40832 pairs,
or J = 81664, on each task. The shared-vote replay therefore establishes a difference in executed
trajectories, while the free-training experiments assess classiﬁcation.
5.5
MEMORY UNDER AN EQUAL WRITE BUDGET
At the ﬁxed endpoint J = 12,748,800, both memory rules have higher mean accuracy than A on
both image tasks: CUM−A is +0.342 pp on MNIST and +3.066 pp on Fashion-MNIST, and H2−A
is +0.764 and +1.870 pp. The four primary simultaneous intervals include zero, while H2−CUM
changes sign across tasks (+0.422 and −1.196 pp). Appendix C reports the full panel (Table 4)
and per-seed differences (Figure 2). Five fresh seeds in Appendix E.4 add descriptive CUM−A
intervals that exclude zero. Together, these results show a task-dependent mean beneﬁt of memory
and continuing uncertainty under the primary simultaneous analysis.
Table 3 adds N-MNIST, an event task evaluated under the same restricted action set at its own reach-
able endpoint J = 14,407,680. Every contrast excludes zero there: CUM−A is +10.17 pp with a
descriptive interval of [8.33, 12.01], H2−A is +10.92 pp [9.45, 12.39], and H2−CUM is +0.75 pp
[0.06, 1.45], with all ﬁve seeds agreeing in sign within each contrast. These intervals describe order
randomness under one ﬁxed split and carry no multiplicity adjustment, so we read them neither as a
general advantage of memory nor as evidence that subtraction is ineffective. Appendix H gives the
encoding, split and budget.
5.6
REAL EVENTS: A MINIMAL SUPPLEMENT ON DVS128 GESTURE
The event supplement in Appendix G extends the comparison to DVS128 Gesture. At J = 168,960,
three-seed means are 36.458 ± 2.842% for A, 40.394 ± 1.446% for CUM and 41.435 ± 1.912%
for H2; a single real-valued row-zero-sum ridge ﬁt reaches 31.944%. Memory again raises mean
accuracy, with broad descriptive 95% paired intervals that all cross zero.
5.7
SAME-FEATURE NEAREST NEIGHBOURS: A SEPARATE BEST-VALIDATION PANEL
The same-feature comparison evaluates A, CUM and H2 alongside a zero-sum ﬂoating-point linear
rule and a multiclass perceptron. It covers two tasks and three seeds (2026, 1, 2); all methods
share features, seed-speciﬁc splits, the unique-maximum decision rule and a single layer with 7840
parameters. The metric is best validation accuracy within 20 epochs, with 20 validation evaluations
and zero test evaluations per cell. Historical modiﬁcation counts vary across methods.
8

## Page 9

Under review as a conference paper at ICLR 2027
The three-seed means are listed in Appendix F. The zero-sum ﬂoating-point linear reference reaches
90.22 on MNIST and 82.80 on Fashion-MNIST, and the multiclass perceptron reaches 90.45 and
84.26. Both exceed the three unit-pairing rules (A 87.98 and 78.69, CUM 88.61 and 81.16, H2
88.66 and 81.35). The former carries the historical code name float_linear_free and centres
its weight rows. The panel locates TC-CRP among same-feature alternatives; its different update
magnitudes, execution rules and write costs motivate the ﬁxed-J analysis of the proposed mecha-
nism. The calibrated variants, which separate target construction from tracking and classiﬁcation,
are analysed in Appendix I; write-matched external comparisons, tight-bound audits, and latency-
offset probes appear in Appendix J, multilayer and frozen-frontend probes in Appendix K, and
persistent storage, writeback locality, runtime, and platform energy in Appendix L.
6
DISCUSSION AND CONCLUSION
TC-CRP makes the write allowance an operational part of supervised learning. Each accepted pair
changes two integer coordinates, preserves their row sum, and records a ﬁxed cost in the cumulative
ledger. Bounding and budget checks precede commitment so every completed step keeps the model
inside its execution constraints, while ranked selection directs feasible transfers along the learning
signal with an exact per-row alignment result under unobstructed execution.
Across tasks, directional ranking consistently outperforms random pairing at equal write counts,
conﬁrming that supervised priorities allocate a ﬁnite budget productively. Cumulative memory and
execution subtraction alter update trajectories and raise mean accuracy in several settings, though
their classiﬁcation beneﬁt depends on the task and tighter demand tracking does not guarantee higher
accuracy (Appendices E, H, and I). Under matched write accounting, TC-CRP is competitive with
tuned threshold-accumulation rules under both wide and tightly clamped bounds (where residual
tracking remains exact), though it does not consistently outperform them in accuracy across tasks:
H2 leads on Fashion-MNIST at J = 750,000 (+1.73 pp across all ﬁve seeds) and attains comparable
accuracy on N-MNIST at J = 300,000 (78.89% vs. 78.72%) with roughly 54% fewer sample
exposures (15,437 vs. 33,331) and no per-task threshold tuning, while trailing on N-MNIST at J =
750,000–2,000,000 and on frozen CIFAR10-DVS features (Appendices J and K). Against a unit-
quantum integer adaptation of S4NN (317,600 parameters plus separate initialisation writes), at TC-
CRP-calibrated low-write points on MNIST (J = 109,000, ≈0.34 unit writes per parameter), H2
reaches 84.23% while S4NN reaches 65.59% under the original authors’ scoring and 3.97% under
strict scoring (73.62% earliest-spike ties, with ties counted as errors for both models), narrowing
by J = 277,000 to 86.04% versus 83.25% (74.37% strict); meanwhile, a separate single-seed
development run (seed 101) of integer S4NN reaches 94.80% strict validation accuracy at J =
12,748,800 (Appendix J). Row conservation proves critical on raw latency inputs, preserving exact
uniform-shift invariance and stability across real observation-window offsets, yet narrows on learned
non-negative features. Preliminary two-layer probes clarify linear splitting failure and hard-clipping
dead-zones while demonstrating a ﬁve-seed MNIST hidden-layer gain (89.70% vs. 78.86% frozen
at 2 × 106 writes), a piecewise-linear path, and adaptable frozen-frontend CIFAR10-DVS readouts
(70.78% at 250,000 readout writes; Appendix K), while Appendix L quantiﬁes history storage,
writeback locality versus coordinate concentration, shared-target savings, isolated runtime, and host-
platform energy.
Scope and limitations. The established guarantee governs logical unit writes rather than device
physics: peripheral scoring, sorting, discardable training history, and hybrid front-end pretraining
sit outside J. While Appendix L measures block writeback locality, hotspot concentration, soft-
ware runtime, and host-platform energy, dedicated neuromorphic chip energy and physical cell en-
durance remain unmeasured, and fewer reversals do not eliminate hotspot wear. Signed row balance
and paired transfers serve shift invariance and narrow in beneﬁt on non-negative embeddings, while
severe bound blocking or budget preﬁxes preserve feasibility yet delimit alignment optimality (Ap-
pendices E.3 and J). Finally, primary intervals show no uniform accuracy gain from subtraction
alone, TC-CRP does not consistently outperform tuned threshold accumulation across datasets and
budgets, and the S4NN comparisons examine TC-CRP-calibrated low-to-moderate budgets where
S4NN’s 317,600–928,800 parameters receive few unit writes per parameter alongside separate non-
zero initialisation writes, whereas a separate single-seed development run reaches 94.80% strict val-
idation accuracy on MNIST at J = 12,748,800 (with scope strictly tied to the tested architectures
and integer adaptation). Moreover, the two-layer results remain preliminary single-hidden-layer
9

## Page 10

Under review as a conference paper at ICLR 2027
probes using straight-through or exact error propagation rather than deeper architectures or full mul-
tilayer TTFS spiking dynamics: clipped-ReLU two-layer A collapses on Fashion-MNIST (37.51%
vs. 69.85% frozen across ﬁve seeds), piecewise-linear two-layer H2 uses a single validation seed,
frozen-feature readouts exclude front-end training from J (Appendix K), and reused ofﬁcial test
splits remain ﬁxed-protocol contrasts rather than fresh blind tests.
Outlook. Next steps centre on scaling preliminary hidden-layer probes to deeper multi-seed integer
spiking dynamics over broader tasks, designing selectors aware of active bounds and remaining bud-
gets, and testing resistive-device non-idealities, hotspot endurance, and neuromorphic chip energy.
By combining legal actions, explicit write accounting, and priority-based allocation in a single up-
date rule, TC-CRP provides a clear baseline for adaptive learning within a prescribed modiﬁcation
budget.
AI USAGE STATEMENT
Generative AI tools and coding agents assisted implementation, experimental design, literature re-
trieval, mathematical analysis, record checking, interpretation, drafting, translation, typesetting and
ﬁgure-generation code. They also executed authorized experiment scripts and helped recompute
statistics from saved outputs. Reported empirical measurements derive from recorded program out-
puts and datasets; this revision preserves the historical raw measurements alongside the frozen-
protocol rebuttal comparisons, tight-bound and window-offset audits, multilayer probes, and stor-
age, locality, and platform-energy benchmarks added in Appendices J–L. The authors reviewed the
code, evidence, claims and citations and retain responsibility for the submitted content.
ETHICS STATEMENT
This work studies constrained learning on public benchmark datasets (MNIST, Fashion-MNIST,
CIFAR-10, DVS128 Gesture, N-MNIST, and CIFAR10-DVS). The study uses existing recordings
of human gestures under the published DVS128 Gesture protocol and involves no deployment. Small
samples, reused test sets across project stages, and protocol changes call for care when interpreting
accuracy differences. We report the budget J as a count of committed unit writes and wall-clock
time as a separate measurement.
REPRODUCIBILITY STATEMENT
The algorithm is fully deﬁned by (1)–(4) together with the gate, the dropping rule, the commit order
and the resumption rule; Appendices A–B give the proofs, counterexamples, encodings, splits and
arithmetic conditions. Fixed protocols, source snapshots, per-cell records, checkpoint hashes and
the audit entries are listed in Appendix D, and additional protocols and per-seed records appear in
Appendices J–L. Synthetic CPU checks cover the invariants, the bound dropping, the budget preﬁx,
the resumption semantics and the arithmetic guards. The primary image comparison uses ﬁve seeds
with a shared split per seed, a single ﬁxed test endpoint and one test evaluation per cell; the event,
external-baseline, multilayer, write-locality, platform-energy, and nearest-neighbour panels follow
their own frozen protocols and are reported separately.
The accompanying English-indexed supplement (supplement/README.md) supplies route-B
source, synthetic checks, external-baseline, multilayer, S4NN, and overhead protocols, per-seed
records, veriﬁcation digests, and calibration evidence. Together with the paper, the released core
speciﬁes the algorithm; each reported number traces to a per-cell record and checkpoint hash, and
the synthetic CPU checks run with the supplied inputs. Datasets, checkpoints and saved predictions
remain in the project archive, alongside raw-data tensor rebuilds matching historical input digests,
410 veriﬁed epoch permutations across the 30 primary runs, and portable CPU reproduction receipts
across six representative Route-B cells.
REFERENCES
Arnon Amir, Brian Taba, David Berg, Timothy Melano, Jeffrey McKinstry, Carmelo Di Nolfo,
Tapan Nayak, Alexander Andreopoulos, Guillaume Garreau, Marcela Mendoza, Jeff Kusnitz,
10

## Page 11

Under review as a conference paper at ICLR 2027
Michael Debole, Steve Esser, Tobi Delbruck, Myron Flickner, and Dharmendra Modha. A low
power, fully event-based gesture recognition system. In IEEE Conference on Computer Vision
and Pattern Recognition, pp. 7243–7252, 2017. URL https://openaccess.thecvf.co
m/content_cvpr_2017/html/Amir_A_Low_Power_CVPR_2017_paper.html.
Andrey Bernstein, Niek J. Bouman, and Jean-Yves Le Boudec. Real-time minimization of average
error in the presence of uncertainty and convexiﬁcation of feasible sets, 2016. URL https:
//arxiv.org/abs/1612.07287. arXiv:1612.07287.
Jeremy Bernstein, Yu-Xiang Wang, Kamyar Azizzadenesheli, and Animashree Anandkumar.
signSGD: Compressed optimisation for non-convex problems. In International Conference on
Machine Learning, volume 80 of PMLR, pp. 560–569, 2018. URL https://proceedings.
mlr.press/v80/bernstein18a.html.
Irem Boybat, Manuel Le Gallo, S. R. Nandakumar, Timoleon Moraitis, Thomas Parnell, Tomas
Tuma, Bipin Rajendran, Yusuf Leblebici, Abu Sebastian, and Evangelos Eleftheriou. Neuromor-
phic computing with multi-memristive synapses. Nature Communications, 9:2514, 2018. doi:
10.1038/s41467-018-04933-y.
BrainChip Inc. Edge learning for keyword spotting (Akida documentation example), 2026. URL
https://doc.brainchipinc.com/examples/edge/plot_1_edge_learnin
g_kws.html. Consulted 2026-11-15.
Alessio Caviglia, Filippo Marostica, Roberta Bardini, Alessandro Savino, and Stefano Di Carlo.
NeuroTrain: Surveying local learning rules for spiking neural networks with an open benchmark-
ing framework, 2026. URL https://arxiv.org/abs/2605.15058. arXiv:2605.15058.
Koby Crammer and Yoram Singer. Ultraconservative online algorithms for multiclass problems.
Journal of Machine Learning Research, 3:951–991, 2003. URL https://jmlr.org/pap
ers/volume3/crammer03a/crammer03a.pdf.
Yuan Gao, Anton Rodomanov, Jeremy Rack, and Sebastian Stich. Composite optimization with
error feedback: the dual averaging approach, 2025. URL https://arxiv.org/abs/2510
.03507. arXiv:2510.03507.
Ismael Gomez and Guangzhi Tang.
Full integer arithmetic online training for spiking neural
networks. In International Conference on Artiﬁcial Neural Networks, 2025. URL https:
//arxiv.org/abs/2509.06636. arXiv:2509.06636.
Rustem Islamov, Yarden As, and Ilyas Fatkhullin. Safe-EF: Error feedback for non-smooth con-
strained optimization. In International Conference on Machine Learning, volume 267 of PMLR,
pp. 26542–26585, 2025. URL https://proceedings.mlr.press/v267/islamov25
a.html.
Sai Praneeth Karimireddy, Quentin Rebjock, Sebastian Stich, and Martin Jaggi. Error feedback
ﬁxes SignSGD and other gradient compression schemes. In International Conference on Machine
Learning, volume 97 of PMLR, pp. 3252–3261, 2019. URL https://proceedings.mlr.
press/v97/karimireddy19a.html.
Saeed Reza Kheradpisheh and Timothée Masquelier. Temporal backpropagation for spiking neural
networks with one spike per neuron. International Journal of Neural Systems, 30(6):2050027,
2020. doi: 10.1142/S0129065720500276.
Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner. Gradient-based learning applied
to document recognition. Proceedings of the IEEE, 86(11):2278–2324, 1998. URL https:
//bottou.org/papers/lecun-98h.
Xinhao Luo, Man Yao, Yuhong Chou, Bo Xu, and Guoqi Li. Integer-valued training and spike-driven
inference spiking neural network for high-performance and energy-efﬁcient object detection. In
European Conference on Computer Vision, 2024. URL https://arxiv.org/abs/2407
.20708. arXiv:2407.20708.
11

## Page 12

Under review as a conference paper at ICLR 2027
S. R. Nandakumar, M. Le Gallo, C. Piveteau, V. Joshi, G. Mariani, I. Boybat, G. Karunaratne,
R. Khaddam-Aljameh, U. Egger, A. Petropoulos, T. Antonakopoulos, B. Rajendran, A. Sebastian,
and E. Eleftheriou. Mixed-precision deep learning based on computational memory. Frontiers in
Neuroscience, 14:406, 2020. doi: 10.3389/fnins.2020.00406.
Garrick Orchard, Ajay Jayawant, Gregory K. Cohen, and Nitish Thakor. Converting static image
datasets to spiking neuromorphic datasets using saccades. Frontiers in Neuroscience, 9:437, 2015.
doi: 10.3389/fnins.2015.00437.
Alberto Pirillo, Luca Colombo, and Manuel Roveri. NITRO-D: Native integer-only training of deep
convolutional neural networks. In European Conference on Artiﬁcial Intelligence, 2025. doi:
10.3233/FAIA250855. URL https://arxiv.org/abs/2407.11698v3. Author
version: arXiv:2407.11698v3.
Mirko Prezioso, Farnood Merrikh-Bayat, Brian D. Hoskins, Gina C. Adam, Konstantin K. Likharev,
and Dmitri B. Strukov. Training and operation of an integrated neuromorphic network based on
metal-oxide memristors. Nature, 521(7550):61–64, 2015. doi: 10.1038/nature14441.
Malte J. Rasch, Fabio Carta, Omobayode Fagbohungbe, and Tayfun Gokmen.
Fast and robust
analog in-memory deep neural network training. Nature Communications, 15:7133, 2024. doi:
10.1038/s41467-024-51221-z.
Sebastian U. Stich, Jean-Baptiste Cordonnier, and Martin Jaggi. Sparsiﬁed SGD with memory. In
Advances in Neural Information Processing Systems, 2018. URL https://arxiv.org/ab
s/1809.07599.
Zhaoxian Wu, Quan Xiao, Tayfun Gokmen, Omobayode Fagbohungbe, and Tianyi Chen. Analog
in-memory training on general non-ideal resistive elements: The impact of response functions,
2026. URL https://arxiv.org/abs/2502.06309v5. arXiv:2502.06309v5; ﬁrst
posted 2025.
Timo C. Wunderlich and Christian Pehle. Event-based backpropagation can compute exact gradients
for spiking neural networks. Scientiﬁc Reports, 2021. doi: 10.1038/s41598-021-91786-z. URL
https://arxiv.org/abs/2009.08378v3.
Han Xiao, Kashif Rasul, and Roland Vollgraf. Fashion-MNIST: a novel image dataset for bench-
marking machine learning algorithms, 2017. URL https://arxiv.org/abs/1708.077
47. arXiv:1708.07747.
Zhanglu Yan, Zhenyu Bai, Kaiwen Tang, and Weng-Fai Wong. Reconsidering the energy efﬁciency
of spiking neural networks inference from analytical perspectives, 2026. URL https://arxi
v.org/abs/2409.08290v6. arXiv:2409.08290v6.
A
PROOFS AND COUNTEREXAMPLES
A.1
FEASIBILITY
The initial state satisﬁes integrality, the zero row sum and the bound. For any legal pair (p, n) with
p̸ = n, the action ep −en is integer and its components sum to zero. Both new values are checked to
be inside the bound before the commit, so the bound still holds afterwards; induction over committed
pairs gives the parameter invariants. Since the ﬁrst k and the last k positions do not overlap when
2k ≤d, and each endpoint appears once in the list, each coordinate of a row takes part in at most one
pair per batch. Dropping pairs or committing a preﬁx does not break this property. Every pair adds
2 to J, and a pair is committed only when J + 2 ≤B, so the budget invariant holds. Resumption
continues along the same list cursor and cannot repeat a committed pair or incorporate U again.
Proposition 1 concerns the API state after each complete pair commit. A physical implementation
must manage the transient state between its two writes. When active rows, legal actions or available
epochs are exhausted, J can remain below the budget; the invariant is the upper bound J ≤B.
12

## Page 13

Under review as a conference paper at ICLR 2027
A.2
RANKING OPTIMALITY AND THE EUCLIDEAN READING
Any feasible δ has the same number m of +1 and −1 entries with m ≤k. For a given m, exchanging
endpoints lets the positive endpoints take the m largest entries and the negative endpoints the m
smallest, which yields
F(m) =
m
X
ℓ=1
gπℓ−
d
X
ℓ=d−m+1
gπℓ.
When m < k ≤d/2, F(m + 1) −F(m) = gπm+1 −gπd−m ≥0. The maximum is attained at
m = k, and the complete endpoint set of (3) realises it. The stable tie rule selects one solution.
With exactly k executed pairs, ∥δ∥2
2 = 2k, so minimising ∥g −δ∥2
2 is equivalent to maximising
the inner product. With at most k pairs, the action norm varies: for a non-zero constant V giving
g = U = 0, the zero action is nearest to g while k forced pairs still attain the linear objective. The
distance interpretation therefore applies to the ﬁxed-k action set.
A.3
TWO EXECUTION CONDITIONS THAT BREAK OPTIMALITY
Use one-based indices and let g = (10, 9, 8, 3, 2, 1), d = 6 and k = 2. The frozen pairs are (1, 5)
and (2, 6), and each has linear gain 8.
Bound-induced dropping. Let Bw = 1 and W = (0, 0, 1, 0, −1, 0), whose row sum is zero. The
negative endpoint of pair (1, 5) would leave the bound, so it is dropped and only (2, 6) with gain
8 remains. Pair (1, 6) is legal with gain 9. Over the action set that allows at most two pairs and
respects this bound, the frozen dropping result is not optimal.
Budget preﬁx. With one pair of budget remaining and no bound obstruction, the executor commits
the ﬁrst pair (1, 5) with gain 8; the feasible pair (1, 6) would give 9. Re-solving for the reduced
quota therefore changes the selected action. This counterexample identiﬁes the budget condition in
Proposition 2.
A.4
MEMORY IDENTITY
When a batch starts, D and the CUM/H2 memory receive the same U of that trajectory while W
is unchanged. Each committed action δ adds δ to W, and only the H2 memory subtracts δ. By
induction from D = M = W = W0 = 0, every complete commit state satisﬁes (6). Saving
and pausing do not change these quantities, and resumption does not add U again, so partially
committed states also satisfy it. In two free runs, D is determined by different votes produced by
different weights, so the identity can only be used trajectory by trajectory.
B
ENCODING, DATA AND IMPLEMENTATION DETAILS
B.1
IMAGE FEATURES AND SPLITS
Image greyscale values are integers v ∈{0, . . . , 255} with T = 1024 and 256 quantisation levels,
and brighter pixels ﬁre earlier. For v > 0, let the segment index be h = 255 −v and take the
midpoint of the integer interval [4h, 4h + 3] rounded down, giving x = 4(255 −v) + 1; v = 0 uses
the silent sentinel 1024. The ﬁxed quantized_latency_first encoding ﬂattens each image
to 784 int32 ﬁrst-spike latencies, which feed the single linear layer directly.
The inherited cache excludes the 1000 samples that a historical loader with seed 1701 held out from
the original training set, leaving 59000 samples. A new seed uses the ﬁrst 5900 indices of a CPU
randperm for validation and the remaining 53100 for training; another generator with the same
seed produces a fresh training permutation each epoch. The three methods share the split and order
rule within a seed, and each stops at its own J, giving different preﬁx lengths. The training cap
is 20 epochs. The 90 validation checkpoints trace the budget curve; the test endpoint was ﬁxed in
advance.
13

## Page 14

Under review as a conference paper at ICLR 2027
B.2
EVENT FEATURES AND RIDGE
The training archive contains 98 raw recordings and the test archive 24, and all labelled rows of the
122 recordings were converted into 1176 training and 288 test segments. Subject identiﬁers 1–23
are used for training and 24–29 for testing; class 11 (other) is retained, and so are the duplicated
labelled segments of class 8. The test set contains 48 segments of class 8 and 24 of each of the other
ten classes, and no segment was removed or rebalanced.
For an annotation start t0 we consider events in the window [t0, min(tend, t0 + 106)) microseconds.
A coordinate (u, v, p) maps to (⌊u/4⌋, ⌊v/4⌋, p). For each channel we take the smallest actual
timestamp tmin and encode ⌊1024(tmin −t0)/106⌋; a channel without events is set to 1024. The
minimum timestamp deﬁnes the ﬁrst event even when the ﬁle contains local timestamp inversions.
Polarity occupies separate channels. Each channel contributes one latency feature.
For the ridge reference, training features are Φi = (xi −¯xi1)/1024, the target Y is one-hot, and the
solution is α = (ΦΦ⊤+ I)−1Y with W = (Φ⊤α)⊤, after which every row is centred. The ﬁxed
choice λ = 1 and zero bias use the original protocol. With raw inputs at prediction time, a global
positive factor and a zero row sum preserve the argmax. The ﬂoating-point row-sum check uses a
numerical tolerance.
B.3
ARITHMETIC, CHECKPOINTS AND RESOURCE ACCOUNTING
The reference core checks int64 demand and memory accumulation before execution to prevent
silent overﬂow. Exact ﬂoat64 dot products follow when inputs and weights are exactly representable
integers and d max |x| max |W| ≤253. At max |x| = 1024 and Bw = 109, the image and event
upper bounds are 8.02816 × 1014 and 2.097152 × 1015, both below 253. These checks certify the
arithmetic conﬁguration used here.
Saved state includes W, memory, J, the pending pairs and cursor, the data permutation and the
random number state. If a budget point falls inside a batch, samples_seen already counts every
sample that formed the votes of that batch even when part of the actions are not yet committed.
Resumption ﬁrst consumes the pending actions and does not reread that batch. Source snapshots,
protocols and checkpoint hashes make the algorithm identity of each reported number traceable.
Run records come from a single NVIDIA GeForce RTX 4050 Laptop GPU with a CPU pairing core,
in WSL with Python 3.8.5 and PyTorch 2.4.1+cu121. The complete image training, validation and
test window was 729.155 s; the event v1 stopping window was 2.892 s and the v2 window 5.989 s;
the random-pairing control used one window of 198.949 s. Their preparation and saving boundaries
differ, and the event windows include exact reuse. We report these observed durations alongside the
committed-write counts.
B.4
UPDATE RULES OF THE SAME-FEATURE NEIGHBOURS
The ﬂoating-point linear reference parameterises a zero row sum as Wc = Pc −mean(Pc)1 with
P starting at zero, uses SGD with learning rate 0.001, and minimises a batch-mean multiclass hinge
max(0, 1 + maxc̸=y sc −sy). The multiclass perceptron reference starts from zero W, forms the
same class-discriminative votes, and applies Wc ←Wc +Vc directly on active rows. Both use batch
size 128 and the best validation within 20 epochs, with no additional tuning for this manuscript.
Their shared input, architecture and decision rule position TC-CRP against methods with different
execution rules.
C
RAW VALUES, STATISTICS AND COST
Table 5 lists the per-seed image endpoints, Table 6 the image cost ﬁelds, Table 7 the per-seed event
values, Table 8 the per-seed nearest-neighbour validation values, Table 9 the capacity audit, Table 10
the existing validation curve and Table 11 the per-seed random-pairing results.
14

## Page 15

Under review as a conference paper at ICLR 2027
Table 4: All six pre-speciﬁed paired differences, in percentage points. Each entry uses a 99.1667%
paired t interval with a Bonferroni correction over six contrasts; under the paired t model the family
covers at least 95%.
Task
Contrast
Mean (pp)
Bonferroni simultaneous interval (pp)
MNIST
CUM−A
+0.342
[−0.340, +1.024]
MNIST
H2−A
+0.764
[−1.274, +2.802]
MNIST
H2−CUM
+0.422
[−1.158, +2.002]
Fashion-MNIST
CUM−A
+3.066
[−0.163, +6.295]
Fashion-MNIST
H2−A
+1.870
[−2.999, +6.739]
Fashion-MNIST
H2−CUM
−1.196
[−3.067, +0.675]
CUM−A
H2−A
H2−CUM
−2
0
2
4
6
Paired test accuracy difference (pp)
MNIST
CUM−A
H2−A
H2−CUM
Fashion-MNIST
Equal J comparison at J = 12,748,800 (5 paired seeds)
Per-seed difference
Mean with Bonferroni simultaneous interval
+0.5 pp reference
Figure 2: The four memory-versus-A simultaneous intervals all contain zero, and H2−CUM points
in opposite directions on the two tasks. Grey dots show per-seed differences; blue dots and error bars
show the means and Bonferroni simultaneous intervals of Table 4. The solid line marks zero and the
dashed line marks the pre-set +0.5 pp feedback-beneﬁt reference. All six contrasts are shown.
C.1
MEMORY VARIANTS IN THE FIXED-BUDGET COMPARISON
Table 3 reports ﬁxed-endpoint test accuracy. On the two image tasks both memory rules have a
higher mean than A, and CUM−A is positive in all ten task–seed pairs, with a larger average dif-
ference on Fashion-MNIST. The event task in the third column is discussed in Section 5.5 and
Appendix H. Figure 2 shows the paired differences and the pre-speciﬁed simultaneous intervals.
Figure 2 shows all six contrasts. The four simultaneous memory-versus-A intervals include zero.
H2−CUM is +0.422 pp on MNIST and −1.196 pp on Fashion-MNIST; both corresponding inter-
vals extend above +0.5 pp and outside [−0.5, +0.5] pp. The mean pattern favours memory over
A, while the magnitude and direction of an additional H2 effect remain open under the primary
analysis.
C.2
PER-SEED IMAGE ENDPOINTS
Every cell has denominator 10000 and no tied maximum on the test set. With the paired difference
ds computed per task and seed, the six primary intervals are
¯d ± t4, 1−0.05/(2×6)
sd
√
5.
These are the pre-speciﬁed paired t intervals for all six contrasts. Their interpretation reﬂects ﬁve
seeds, seed-speciﬁc splits and earlier use of the test set in this project.
15

## Page 16

Under review as a conference paper at ICLR 2027
Table 5: Per-seed image test accuracy at the ﬁxed endpoint (%).
Task
Seed
A (%)
CUM (%)
H2 (%)
MNIST
101
87.72
88.25
89.65
MNIST
211
87.60
87.89
88.75
MNIST
307
88.04
88.82
89.17
MNIST
401
88.60
88.68
88.25
MNIST
503
88.60
88.63
88.56
Fashion-MNIST
101
77.88
79.86
78.49
Fashion-MNIST
211
76.95
79.37
78.11
Fashion-MNIST
307
73.75
79.08
79.35
Fashion-MNIST
401
75.69
79.49
77.82
Fashion-MNIST
503
76.89
78.69
76.74
Table 6: Image cost ﬁelds, ﬁve-seed means. Sample traversals count repeat exposures; vote batches
count vote_calls. Write counts appear in the J column.
Task
Method
Sample traversals
Vote batches
Recorded time (s)
MNIST
A
685507.2
5357.4
19.070
MNIST
CUM
709807.2
5547.4
21.582
MNIST
H2
708680.8
5538.6
21.585
Fashion-MNIST
A
659702.4
5155.8
19.222
Fashion-MNIST
CUM
692527.2
5412.4
21.053
Fashion-MNIST
H2
693013.6
5416.2
21.539
C.3
IMAGE COST FIELDS
Recorded time runs from cell initialisation or restoration to saving. It includes training, earlier vali-
dation and checks, and save overhead; feature preparation and the later centralised test are recorded
separately. All three image methods ﬁnish at J = 12748800, with per-seed cost ﬁelds in each cell’s
result.json.
C.4
PER-SEED EVENT VALUES AND EXECUTION VOLUME
Table 7: Per-seed event test values and execution volume. The two reused=true cells report
elapsed_seconds=0 because no training was rerun in this stage.
Method
Seed
Correct/total
Accuracy (%)
Samples
Vote batches
A
101
114/288
39.583333
7312
62
A
211
98/288
34.027778
7312
62
A
307
103/288
35.763889
7312
62
CUM
101
113/288
39.236111
7568
64
CUM
211
115/288
39.930556
7568
64
CUM
307
121/288
42.013889
7440
63
H2
101
114/288
39.583333
7440
63
H2
211
119/288
41.319444
7824
66
H2
307
125/288
43.402778
7440
63
Each row has denominator 288, and the single ridge ﬁt is 92/288. The three intervals use ¯d ±
t2,0.975sd/
√
3 to describe variation across order seeds. All three arms end at J = 168960.
C.5
PER-SEED BEST VALIDATION VALUES OF THE SAME-FEATURE REFERENCES
All entries are best validation percentages from the original 20-epoch, three-seed protocol. The
ﬁve-seed ﬁxed-endpoint test comparison appears separately in Appendix C.2.
16

## Page 17

Under review as a conference paper at ICLR 2027
Table 8: Per-seed best validation accuracy (%) of the same-feature panel.
Task
Seed
A
CUM
H2
Zero-sum ﬂoat linear
Perceptron
MNIST
2026
87.779659
88.711864
88.745761
90.372884
91.203392
MNIST
1
87.847459
88.508475
88.457626
89.779663
89.508474
MNIST
2
88.305086
88.610172
88.762712
90.508473
90.644068
Fashion-MNIST
2026
78.474575
80.745763
80.576271
82.711864
84.288138
Fashion-MNIST
1
78.220338
80.932206
81.152540
82.474577
83.559322
Fashion-MNIST
2
79.372883
81.813562
82.322037
83.203393
84.932202
Table 9: Capacity audit over all saved endpoints. “At bound” counts coordinates whose absolute
value equals Bw = 109, and “max batches” is the largest number of started batches recorded at any
endpoint of that task.
Task
States
max |W|
Bw
max |W|/Bw
At bound
Max batches
MNIST
45
5467
109
5.47 × 10−6
0
5554
Fashion-MNIST
45
4778
109
4.78 × 10−6
0
5430
DVS128 Gesture
9
61
109
6.10 × 10−8
0
66
C.6
CAPACITY AUDIT OF THE SAVED ENDPOINTS
Every state has exactly zero row sums. The per-batch unit-step bound and the recorded batch counts
certify that Bw = 109 is inactive in these original runs. The separate smaller-bound experiments are
reported in Appendix E.3.
C.7
EXISTING VALIDATION BUDGET CURVE
Table 10: Existing validation curve, recomputed from saved predictions and labels without new
model evaluations. Five-seed mean ± sample SD (%), at the three ﬁxed budget points.
Task
Method
J = 3,187,200
J = 6,374,400
J = 12,748,800
MNIST
A
86.329 ± 0.986
86.624 ± 0.915
87.166 ± 0.376
MNIST
CUM
87.824 ± 0.439
88.075 ± 0.933
87.617 ± 0.332
MNIST
H2
87.414 ± 0.959
87.929 ± 0.556
88.129 ± 0.432
Fashion-MNIST
A
74.973 ± 3.249
76.407 ± 1.568
77.437 ± 1.554
Fashion-MNIST
CUM
78.553 ± 1.058
79.298 ± 0.813
79.953 ± 0.808
Fashion-MNIST
H2
79.868 ± 1.031
79.695 ± 0.780
78.783 ± 1.112
All 90 points were recomputed from saved predictions and labels and matched the recorded values.
The CUM−A mean is +1.495, +1.451 and +0.451 pp on MNIST and +3.580, +2.892 and +2.515
pp on Fashion-MNIST, while H2−CUM is −0.410, −0.146 and +0.512 pp on MNIST against
+1.315, +0.397 and −1.169 pp on Fashion-MNIST. The existing curve reveals shrinking memory
gaps and task-dependent reversal across the three budgets.
C.8
RANDOM-PAIRING CONTROL PER SEED
D
TRACEABLE REPRODUCTION ENTRIES
Algorithm:
core deﬁnition and proofs,
reference implementation and pairing implemen-
tation are archived with the project records under docs/budget_tracking_v1/ and
snn_cuda/snn_cuda/. Images: the ﬁxed protocol and the per-cell records of the equal-J com-
parison. Events: the revised protocol, the per-cell records of the v2 run and the stopping record
of the original budget. Mechanism: the shared-vote summary. Neighbours: the per-cell records of
the same-feature panel. The random-pairing control adds a frozen protocol, an approval record, a
ledger, per-cell results, a summary and an independent artifact audit. The audit veriﬁed ten training
17

## Page 18

Under review as a conference paper at ICLR 2027
Table 11: Per-seed random-pairing control results at the ﬁxed endpoint J = 12,748,800.
Task
Seed
A (%)
RAND (%)
Difference (pp)
MNIST
101
87.72
10.91
76.81
MNIST
211
87.60
9.39
78.21
MNIST
307
88.04
15.24
72.80
MNIST
401
88.60
9.35
79.25
MNIST
503
88.60
12.90
75.70
Fashion-MNIST
101
77.88
17.04
60.84
Fashion-MNIST
211
76.95
7.32
69.63
Fashion-MNIST
307
73.75
2.18
71.57
Fashion-MNIST
401
75.69
16.10
59.59
Fashion-MNIST
503
76.89
5.42
71.47
cells, thirty validation records, ten test records and ten reference endpoints against saved prediction
tensors and hashes, and reported no problems.
E
ROUTE-B CONFIRMATION EXPERIMENTS
The follow-up experiments added after the ﬁrst draft vary selection temperature, task, weight bound,
seed and write budget, and include a less restricted H1 reference. All arms use complete-pair com-
mitment and the same budget accounting, with selectors and memory speciﬁed below. The ﬁnal
ledgers record 144 completed training cells and 2882 seconds on one RTX 4050. E5 also has at least
eight earlier attempts, including a recorded 31.179-second ﬁrst window; its second early window is
absent from the retained summary. The records therefore cover at least 152 attempts. Appendix E.6
traces E5 endpoint revisions and retained adjustment records.
E.1
TEMPERATURE SELECTION WITH CUMULATIVE MEMORY
The implemented TAU rule accumulates U as cumulative demand and draws positive endpoints
by Gumbel-top-k on logits g/(τ max |g| + 10−12), then negative endpoints from the remaining
coordinates using negated logits. Temperature varies stochastic selection within this memory rule.
For a ﬁxed signal with distinct rankings, small temperature approaches the ranked endpoint sets;
ties, pairing order, blocked pairs and budget preﬁxes still shape the executed trajectory. The study
uses two image tasks, seeds 101/211/307, J = 12,748,800 and Bw = 109; all 30 cells reach the
budget. Within TAU, mean MNIST accuracy changes from 88.03% at τ = 0.01 to 86.53% at τ = 10
Table 12: Cumulative-memory TAU: test accuracy (%), three-seed mean ± sample SD. All ﬁve
columns are temperatures; no A endpoint is included.
Task
τ = 0.01
τ = 0.1
τ = 1
τ = 10
τ = 100
MNIST
88.03 ± 0.63
88.34 ± 1.20
88.03 ± 0.46
86.53 ± 0.31
38.31 ± 5.05
Fashion-MNIST
79.21 ± 0.57
78.70 ± 0.40
77.96 ± 1.79
77.68 ± 0.96
44.73 ± 3.93
and 38.31% at τ = 100; Fashion-MNIST changes from 79.21% to 77.68% and 44.73%. The broad
high-accuracy range at lower temperatures and the drop near uniform selection reveal the importance
of directional priority within cumulative memory.
E.2
A HARDER TASK REVERSES THE MEMORY RANKING
CIFAR-10 is converted with the same encoder as the image tasks: RGB, Rec.601 grey scale, 256
levels and a ﬁrst-spike latency per pixel, giving d = 1024. The 50,000 training images form the
pool; each seed holds out 5,000 for validation and trains on the rest; the test set is 10,000. Seeds
101/211/307; J ∈{3.19, 6.37, 12.75} million with the largest point as the test endpoint; 12 cells,
all reaching the budget. A exceeds RAND by about 6.6 pp in mean accuracy and exceeds CUM and
H2 by about 1.2 and 0.9 pp. The CIFAR-10 result reverses the mean memory ranking seen on the
two simpler image tasks, illustrating the task dependence of historical priorities.
18

## Page 19

Under review as a conference paper at ICLR 2027
Table 13: CIFAR-10 ﬁrst-spike task, test accuracy (%), three-seed mean ± sample SD.
Method
A
CUM
H2
RAND
Test accuracy (%)
17.38 ± 0.97
16.15 ± 1.13
16.53 ± 1.76
10.80 ± 1.57
E.3
WHEN THE WEIGHT BOUND ACTUALLY BINDS
Here J = 320,000 and Bw ∈{16, 64, 256}; three arms, two tasks and three seeds give 54 completed
cells. Table 14 reports all 18 task–bound–method conﬁgurations. Accuracy and drop fractions
summarize the three seeds; max |W| is the maximum across them. All 54 cells reach the budget
Table 14: Weight-bound grid, all conﬁgurations. Drop is the fraction of proposed pairs removed at
the bound. Bw = 256 produces no dropping.
Task
Arm
Bw
Drop
Test (%)
max |W|
MNIST
A
16
0.451
85.56
16
MNIST
CUM
16
0.906
86.44
16
MNIST
H2
16
0.907
86.39
16
MNIST
A
64
0.003
84.42
64
MNIST
CUM
64
0.397
86.51
64
MNIST
H2
64
0.403
85.55
64
MNIST
A
256
0.000
82.67
81
MNIST
CUM
256
0.000
86.12
131
MNIST
H2
256
0.000
86.88
130
Fashion-MNIST
A
16
0.144
70.72
16
Fashion-MNIST
CUM
16
0.881
78.03
16
Fashion-MNIST
H2
16
0.880
76.89
16
Fashion-MNIST
A
64
0.000
70.98
57
Fashion-MNIST
CUM
64
0.251
77.13
64
Fashion-MNIST
H2
64
0.246
77.60
64
Fashion-MNIST
A
256
0.000
70.98
57
Fashion-MNIST
CUM
256
0.000
78.32
129
Fashion-MNIST
H2
256
0.000
78.37
129
with zero row sums. The bound binds at 16 and in some conﬁgurations at 64; it stays inactive at 256.
H2−CUM means at bounds 16/64/256 are −0.047/−0.963/+0.760 pp on MNIST and −1.133/+
0.467/ + 0.043 pp on Fashion-MNIST. Subtraction’s relative accuracy varies non-monotonically as
the bound tightens. At MNIST bound 64, all three differences are negative (−0.99, −1.00, −0.90
pp).
E.4
FIVE FRESH SEEDS
Seeds 607/709/811/907/1009 were not used in any earlier protocol. Settings match the equal-J
comparison; 30 cells, all reaching J = 12,748,800; Bw = 109. The descriptive CUM−A intervals
Table 15: Fresh seeds: paired test-accuracy differences (pp) with descriptive 95% paired t intervals;
the pre-registered Bonferroni family is reported in Table 4.
Task
Contrast
Mean
Sample SD
Descriptive 95% interval
MNIST
CUM−A
+0.532
0.380
[+0.061, +1.003]
MNIST
H2−A
+0.442
0.890
[−0.663, +1.547]
MNIST
H2−CUM
−0.090
0.741
[−1.010, +0.830]
Fashion-MNIST
CUM−A
+2.342
0.989
[+1.114, +3.570]
Fashion-MNIST
H2−A
+2.224
2.009
[−0.270, +4.718]
Fashion-MNIST
H2−CUM
−0.118
1.700
[−2.229, +1.993]
exclude zero on both tasks, adding a second seed panel to the original multiplicity-adjusted analysis.
The new H2−CUM intervals include zero, as do those from the original image comparison and the
19

## Page 20

Under review as a conference paper at ICLR 2027
event supplement. Across these settings, CUM’s mean advantage over A is more stable than the
extra effect of H2.
E.5
LESS RESTRICTED H1: AN UNPAIRED REFERENCE
The historical H1 arm relaxes unit-amplitude and support limits and supplies a capability reference
under different seeds and protocol. Its saved artifacts supply the comparison. H1 retains integer
Table 16: Historical H1 reference and ﬁxed-budget A (mean ± sample SD), shown with their re-
spective seeds, epoch protocols and execution restrictions.
Task
Method
Seeds
Test accuracy (%)
MNIST
H1 (relaxed)
5
91.04 ± 0.25
MNIST
A (ﬁxed budget)
5
88.11 ± 0.47
Fashion-MNIST
H1 (relaxed)
5
82.82 ± 0.16
Fashion-MNIST
A (ﬁxed budget)
5
76.23 ± 1.59
weights and zero row sums while relaxing unit-amplitude and support restrictions. Its accuracy is
about 2.9 and 6.6 pp higher under a separate protocol. The comparison places the proposed unit-pair
rules alongside a nearby, higher-accuracy alternative.
E.6
REACHABILITY CEILING OF THE BUDGET AXIS
E5 initially requested J = 25,497,600. With 53100 samples, batch size 128, 20 epochs and at most
1280 pairs per batch, the theoretical ceiling is 20⌈53100/128⌉2560 = 21,248,000. The ﬁrst A cell
stopped at 19,675,904. A second attempt targeted 19,123,200: six A cells completed and one CUM
cell stopped at 18,964,736. The ﬁnal endpoint was set to 16,000,000, where all 18 cells completed.
The resulting four-point curve follows a reachability-informed protocol. Memory-minus-A means
stay positive at all four budgets; from 12.75 to 16.00 million, the gaps decrease by 0.25/0.80 pp for
CUM/H2 on MNIST and 0.86/0.58 pp on Fashion-MNIST.
The resource record comprises the ﬁnal-run counts and windows above together with the retained
early-attempt summaries. This manuscript revision reuses those records.
F
SAME-FEATURE BEST-VALIDATION PANEL
Table 17: Same-feature nearest neighbours: three-seed mean of the best validation accuracy within
20 epochs (%). The panel reports validation outcomes under each method’s own historical modiﬁ-
cation count.
Method
MNIST
Fashion-MNIST
A
87.9774
78.6893
CUM
88.6102
81.1638
H2
88.6554
81.3503
Zero-sum ﬂoating-point linear
90.2203
82.7966
Multiclass perceptron
90.4520
84.2599
The panel uses the same features, the same split within a seed, the unique-maximum decision rule
and a single layer with 7840 parameters for all ﬁve methods, over seeds 2026, 1 and 2. The met-
ric is the best validation accuracy within 20 epochs, with 20 validation evaluations and zero test
evaluations per cell.
G
REAL-EVENT SUPPLEMENT: DVS128 GESTURE
DVS128 Gesture (Amir et al., 2017) uses the ofﬁcial subject-disjoint split: 1176 labelled segments
from 23 training subjects and 288 segments from 6 test subjects. For each segment we use events
20

## Page 21

Under review as a conference paper at ICLR 2027
Table 18: Event test accuracy at the ﬁxed endpoint J = 168,960 (%). A/CUM/H2 are three-seed
means ± sample SD; the ridge entry is a single real-valued row-zero-sum ﬁt without an equal-J
constraint and without a cross-seed SD.
Method
Test accuracy (%)
Fit or run identity
A
36.458 ± 2.842
three order seeds; equal J
CUM
40.394 ± 1.446
three order seeds; equal J
H2
41.435 ± 1.912
three order seeds; equal J
Real-valued row-zero-sum ridge
31.944
single λ = 1 ﬁt; not equal J
Table 19: Event paired differences with descriptive 95% paired t intervals (pp), calculated across
three order seeds without multiplicity adjustment.
Contrast
Mean (pp)
Descriptive 95% interval (pp)
CUM−A
+3.935
[−5.288, +13.158]
H2−A
+4.977
[−5.739, +15.692]
H2−CUM
+1.042
[−0.452, +2.536]
within one second of the start and up to the annotated end; the 128 × 128 space is pooled to 32 ×
32 with both polarities, and the integer latency of the ﬁrst event in each channel forms a 2048-
dimensional input. Each channel contributes its ﬁrst event from the real recording.
The event endpoint was revised once after a training-reachability check. At the original J = 337920,
A with seed 101 reached the endpoint while CUM with seed 101 reached J = 302080 after 20
epochs, stopping the queue before event accuracy evaluation. The revised endpoint J = 168960
reused the two saved states exactly and trained the remaining seven cells. Seeds 101, 211 and 307
vary training order; a single ridge ﬁt uses ﬁxed λ = 1, and ten test evaluations follow model freezing.
The ﬁnal event panel is a descriptive supplement under this disclosed revision.
Table 18 reports
endpoint accuracies and Figure 3 shows per-seed values. Both memory rules have a higher mean
than A, and all three H2−CUM seed differences are positive, averaging +1.042 pp. The descriptive
intervals cross zero. This real-event panel extends the feasibility and memory comparison to ﬁrst-
event input.
The ridge reference uses the same input representation, centres features and weight rows, and ﬁts
once at λ = 1. It obtains 92/288 correct predictions as a real-valued row-zero-sum comparison. The
paired unit-update rules reach higher mean accuracy on this ﬁrst-event representation.
H
N-MNIST EVENT DATASET
N-MNIST (Orchard et al., 2015) records handwritten digits with a 34 × 34 ATIS sensor. We use
the ofﬁcial split of 60000 training and 10000 test records and the encoding shared with the other
event experiments: a one-second window from the ﬁrst event, both polarities on separate planes, no
pooling, and a per-coordinate earliest-event latency quantised to 0 to 1023 with 1024 for a coordinate
that stays silent. Each record is therefore a 2312-dimensional integer vector and no ﬂoating-point
front end is involved. The reachability probe of seed 101 spends 19.15, 16.81 and 16.88 times
the per-epoch capacity of 1,200,640 for A, CUM and H2, so the endpoint is ﬁxed at twelve times
capacity, J = 14,407,680. Seeds 101, 211, 307, 401 and 503 give 15 cells, all reaching the endpoint
before any test row was read, and each cell was tested once. The saved weights are integer with
exactly zero row sums, and the accuracy values in Table 3 are the ﬁve-seed means of these cells.
I
CALIBRATED EXTENSIONS AND EXECUTION DIAGNOSTICS
The calibration analyses examine how demand rescaling changes class margins, temporal accumu-
lation and tracking, using validation data or ﬁxed external vote streams. The primary A/CUM/H2
rules and ﬁxed-J test comparison remain as deﬁned above. This revision reuses saved results from
those analyses.
21

## Page 22

Under review as a conference paper at ICLR 2027
A
CUM
H2
32
34
36
38
40
42
Test accuracy (%)
ridge 31.944%
DVS Gesture, fixed first-event features, three order seeds, J = 168,960
Figure 3: Both memory rules lie above A on the real event endpoint, while all three intervals cross
zero. The panels show per-seed test accuracy for the three integer rules with a mean line for each
method; the dashed line is the single ridge result of 31.944%. No interval error bars are drawn here,
and the statistical intervals are given in Table 19.
I.1
DEFINITION AND SIGNAL GEOMETRY
For a nonzero zero-sum row U, deﬁne D = max(k∥U∥∞, ∥U∥1/2) and z∗= kU/D; set z∗= 0
at U = 0. Then 1⊤z∗= 0, ∥z∗∥∞≤1 and ∥z∗∥1 ≤2k. With Q = 216, balanced largest-
remainder rounding produces integer q with zero sum, ∥q∥∞≤Q, ∥q∥1 ≤2kQ and coordinate
error |qj/Q −z∗
j | < 1/Q. The positive and negative sides share the same rounded total; remainder
ties use ascending coordinate index. S-CUM accumulates q; S-H2 additionally subtracts Q∆W
for actual committed updates. Both retain the original active-row gate and paired unit executor.
Consequently S-H2 tracks the transformed demand, not the original U.
The continuous map preserves each nonzero row’s direction. Class-speciﬁc factors αc = k/Dc
nevertheless change the proposed margin increment from (Uy −Uc)⊤x to (αyUy −αcUc)⊤x, which
can reverse its sign. On 12 saved Fashion-MNIST states (1536 sample occurrences and 13824
class-pair comparisons), 461 of 7108 positive increments turn negative and 662 of 6660 negative
increments turn positive; continuous-to-ﬁxed-point rounding causes zero further sign changes. The
diagnostic isolates sign reversals in proposed class margins.
Temporal accumulation also changes: for u = (1, 1, −1, −1) and k = 1, the demands 100u, −u, −u
sum to 98u while their continuous calibrations sum to −u/2. On an external Fashion-MNIST se-
quence generated by A from zero over 32 batches, the cumulative raw-versus-calibrated cosine is
0.5401 after subtracting the vector common to all class rows. The class-common component can-
cels in score differences. This ﬁxed sequence isolates a mechanism that the closed-loop experiment
examines separately.
I.2
TRACKING VERSUS CLASSIFICATION
Let S = P q/Q include demands incorporated so far and E = S −W. For a ﬁxed comparison
class c,
(Wy −Wc)⊤x = (Sy −Sc)⊤x −(Ey −Ec)⊤x.
This identity exactly decomposes the state along each training trajectory. The resulting target S
depends on that trajectory. On four saved Fashion-MNIST endpoint states, S has 0.136–0.373 pp
higher validation accuracy than W, while the worst conﬁguration’s S remains 2.254 pp below its H2
reference. These ﬁxed-state results quantify the tracking target alongside the closed-loop outcomes.
For constant calibrated demand z = (1, 1, −1, −1)/2, k = 1, zero initialization, stable index ties
and unblocked execution, S-CUM repeatedly selects endpoints 0 and 3 and has tracking error ∥nz −
Wn∥2 = n. S-H2 alternates endpoint sets (0, 3) and (1, 2), with error 1 at odd steps and 0 at even
22

## Page 23

Under review as a conference paper at ICLR 2027
steps. The tie example exposes their different tracking dynamics; Table 20 gives the ﬁxed-stream
measurement. The closed-loop conﬁrmation compares H2, S-CUM and S-H2 at seeds 17/29/43 and
Table 20: Calibrated tracking on ﬁxed external 32-batch vote streams, measured in weight units.
Each rule commits 40832 pairs per task (J = 81664); the ratio compares terminal errors.
Task
S-CUM error
S-H2 error
Ratio
MNIST
1258.4117
28.1693
44.67
Fashion-MNIST
1183.2089
25.5644
46.28
J = 3187200 on two image tasks: 18 runs and 54 validation checkpoints. Seeds vary both split
and order. Table 21 reports every task and arm. On Fashion-MNIST, S-H2 minus H2 is negative on
all three seeds (mean −2.2429 pp), as is S-H2 minus S-CUM (mean −2.5819 pp). Both predeﬁned
improvement gates fail, stopping further resources for this extension. The conﬁrmation remains
separate from the positive development runs.
Table 21: Separate closed-loop calibration conﬁrmation: three-seed mean validation accuracy (%)
at ﬁxed J = 3187200; Table 20 reports the external-stream tracking trajectories.
Task
H2
S-CUM
S-H2
MNIST
87.3333
86.7966
86.1073
Fashion-MNIST
78.6328
78.9718
76.3898
I.3
DEMAND SCALE AND FIXED QUOTA
A ﬁxed shared-scale diagnostic uses the ﬁrst eight batches to select Dref and the remaining 24 with
Dt = max(Dref, maxc Dtc). Every sufﬁx batch stays within that reference. The continuous demand
therefore preserves cumulative direction by construction, and its rounded class-centred cosine is
0.9999999965. Mean demand L1 is 11.5103% of row capacity, while the ﬁxed-k executor spends
J = 61440, 8.69 times the observed cumulative L1 path length.
For one legal pair with residual-coordinate gap g, the exact change of integer residual squared norm
is 2Q(Q −g). Under the ﬁxed shared-scale stream, 49.87% of pairs leave this norm unchanged
or higher, and 88.97% of unit actions reverse the preceding action at the same coordinate. In 240
matched row states, switching from residual-ranked to current-demand-ranked coordinates raises
mean demand projection per pair from 0.0074 to 0.1144 while changing mean tracking gain per pair
from +5.696×109 to −7.160×109. The result exposes a trade-off between local demand alignment
and target tracking.
A separately trained adaptive-quota rule on the row-normalized S-H2 base retains pairs with gap
g > Q. Its six-run, three-seed conﬁrmation misses the Fashion-MNIST improvement gate (mean
adaptive-minus-ﬁxed validation difference −2.1525 pp at equal J; MNIST +1.1017 pp). The result
shows how a locally favourable tracking criterion can lose classiﬁcation accuracy after closed-loop
training.
I.4
A SUFFICIENT CONDITION FOR UNCHANGED ENDPOINT SETS
For shared external demands, zero initialization and a complete active-row step, let Ct = P
s≤t Us
and W = W H2
t−1. H2 selects from Ct −W. Set ϵ = ∥W∥∞and sort Ct in descending order. If
min{C(k) −C(k+1), C(d−k) −C(d−k+1)} > 2ϵ,
then subtracting W preserves both endpoint sets: each selected-versus-unselected coordinate gap
decreases by at most 2ϵ. Complete unblocked commits therefore have identical net actions. Pair-
ing order can still differ, and blocked or preﬁx-truncated commits follow the executor’s order. At
tied selection boundaries, direct inspection resolves whether subtraction changes the action. This
sufﬁcient condition characterises one precise regime of action agreement.
23

## Page 24

Under review as a conference paper at ICLR 2027
I.5
EVIDENCE PROVENANCE AND LIMITATIONS
The source records are the saved calibration-geometry v2 analysis, frozen-sequence replay, de-
mand/execution analysis, three-seed conﬁrmation, ﬁxed-shared-scale and execution-quota analyses,
corrected same-state replay, and adaptive-quota stage-one summary. Their hashes accompany the
revision supplement. The identities, counterexamples and observations above provide the arguments
used for the calibration results.
24

## Page 25

Under review as a conference paper at ICLR 2027
J
EXTERNAL WRITE-MATCHED BASELINES AND UNPAIRED ABLATION
We position TC-CRP against neuromorphic and spiking update rules from the literature under iden-
tical cumulative write accounting, and isolate row conservation via an unpaired ±1 ablation.
J.1
MANHATTAN AND THRESHOLD ADAPTATIONS ON FASHION-MNIST AND N-MNIST
All eight arms on Fashion-MNIST (53,000 train, 6,000 internal validation, 10,000 test; split seed
61111) and N-MNIST (54,000 / 6,000 / 10,000) share integer latency inputs, a single linear score
layer, zero initialisation, Bw = 109, batch size 128, k = 128, class-discriminative votes V , centred
demand U = dV −(1⊤V )1, the V̸ = 0 active-row gate, and order seeds 101/211/307/401/503 (up
to 8 epochs). Ofﬁcial test sets were previously used across earlier stages of this project.
Manhattan-pair adapts sign-based ﬁxed-step updates (Prezioso et al., 2015) to sign(U) with
equal-length paired ±1 writes (at most k pairs per active row, PCG64 coordinate permutation
for tie-breaking), whereas Manhattan-single applies up to 2k independent ±1 steps per
active row without row conservation.
Threshold-pair and Threshold-single adapt
mixed-precision residual accumulation (Nandakumar et al., 2020) by accumulating raw int64
U, triggering updates when |residual| ≥hS, and subtracting ±S per committed ±1 write;
the scale and hysteresis (S, h) ∈{210, 214, 218, 222, 226} × {1, 2} are selected on validation
seeds 17 and 29 by mean accuracy over J ∈{0.1, 0.25, 0.5, 0.75, 1.0} × 106 (augmented with
{224, 225, 227, 228} for N-MNIST Threshold-single). Selected conﬁgurations are (S, h) =
(16,384, 1) for Threshold-pair and (4,194,304, 1) for Threshold-single on Fashion-
MNIST, and (4,194,304, 2) and (67,108,864, 2) on N-MNIST. Unpaired-topabs ranks non-
zero Ucj by |Ucj| (ascending index ties) and commits up to 2k independent sign(Ucj) steps per
active row, checked individually against Bw without replacement.
Table 22: Write-matched test accuracy and sample exposures at J = 750,000 unit writes (ﬁve-seed
mean ± sample SD, %). Equal J permits different sample exposures.
Fashion-MNIST
N-MNIST
Rule
Test (%)
Exposures
Test (%)
Exposures
TC-CRP A (paired)
72.75 ± 2.16
38,272
78.33 ± 1.91
38,195
TC-CRP CUM (paired)
77.66 ± 1.16
39,091
82.17 ± 1.68
38,989
TC-CRP H2 (paired)
78.75 ± 0.62
39,142
83.04 ± 0.71
38,886
Manhattan-pair
72.64 ± 3.79
38,579
71.08 ± 1.48
37,914
Manhattan-single
67.20 ± 1.76
37,837
67.19 ± 4.68
37,990
Threshold-pair (tuned)
77.02 ± 0.63
39,066
85.92 ± 1.26
108,035
Threshold-single (tuned)
76.13 ± 6.31
280,821
66.29 ± 20.58
113,616
Unpaired-topabs
38.97 ± 6.89
37,555
17.30 ± 4.25
37,504
At J = 750,000 (Table 22), A exceeds Manhattan-pair by +7.26 pp on N-MNIST (de-
scriptive 95% paired t interval [+4.41, +10.11]) and is comparable on Fashion-MNIST (+0.11
pp, [−5.81, +6.03]).
H2 exceeds tuned Threshold-pair on Fashion-MNIST by +1.73 pp
([+0.79, +2.66], positive in all ﬁve seeds) and trails it on N-MNIST by −2.88 pp ([−4.98, −0.77]),
where Threshold-pair traverses 108,035 mean exposures versus 38,886 for H2. In an exact in-
sertion checkpoint at J = 300,000 under the same wide-bound protocol (matching all 100 archived
250,000- and 500,000-write weights, ledgers, exposures, and test counts, with all 50 validation
and 50 test endpoints veriﬁed by independent int64 evaluation), N-MNIST ﬁve-seed test means
are H2 78.89 ± 1.99% (15,437 exposures) versus Threshold-pair 78.72 ± 2.67% (33,331
exposures; paired 95% interval [−3.05, +3.38] pp, 53.7% fewer sample presentations for H2),
alongside CUM 79.75 ± 0.98% (15,437), A 68.25 ± 1.32% (15,181), and Threshold-single
39.28 ± 13.82% (33,843); on Fashion-MNIST at J = 300,000, H2 reaches 76.58 ± 0.41% (15,488)
versus Threshold-pair 75.85 ± 2.58% (15,462; [−2.33, +3.78] pp), CUM 77.35 ± 1.97%, A
67.14 ± 3.62%, and Threshold-single 78.25 ± 2.31% (94,139 exposures). At J = 3,000,000
on Fashion-MNIST and N-MNIST (5/5 seeds reached except threshold arms, which stop be-
fore 3,000,000 on N-MNIST, where Threshold-pair reaches 86.33% at J = 2,000,000),
test means on Fashion-MNIST / N-MNIST are: A 76.38% / 79.69%, CUM 78.59% / 84.82%,
25

## Page 26

Under review as a conference paper at ICLR 2027
H2 78.70% / 84.93%, Manhattan-pair 76.47% / 77.75%, Manhattan-single 75.18% /
76.76%, Unpaired-topabs 59.61% / 17.01%, and Threshold-pair 78.25% on Fashion-
MNIST. In the wide-bound N-MNIST J = 2,000,000 comparison (Bw = 109, ﬁve seeds),
Threshold-pair (S = 4,194,304, h = 2) reaches 86.33 ± 1.28% over 392,720 exposures
(ending at J = 2,137,946–2,172,412) versus H2 85.25 ± 0.58% (105,712), CUM 83.87 ± 0.62%
(106,045), and A 80.13±1.41% (102,870). Because these adaptations share our linear architecture,
votes, bounds, and write accounting, they represent algorithmic comparisons rather than tests of
original hardware systems.
J.2
TIGHT PARAMETER BOUNDS (Bw = 4) AND RESIDUAL-ACCOUNTING VERIFICATION
Under severe conductance clamping (Bw = 4, J = 100,000, ﬁve seeds), feasible candidate ﬁl-
tering and exact integer residual accounting become critical. Fixed external-demand ledger checks
(419 preﬁx, subtraction, and ledger assertions pass) conﬁrm that explicit residual tracking in H2
keeps demand-residual ℓ1 error at 0 both at tight-bound completion (J = 26, versus 10 for CUM and
6 for proposal-subtraction) and at mid-batch budget truncation (J = 2, versus 2 and 6). Table 23
summarises the ﬁve-seed Bw = 4 test results (thresholds tuned at S = 4,194,304, h = 1 on Fashion-
MNIST and h = 2 for Threshold-pair on N-MNIST). H2 preserves zero row sums through-
out and stays statistically comparable to Threshold-pair (paired 95% t interval for H2 minus
Threshold-pair: +1.63 pp [−4.66, +7.92] on Fashion-MNIST and −0.06 pp [−0.35, +0.22]
on N-MNIST; H2 minus CUM: −1.14 pp [−2.60, +0.32] and −0.44 pp [−0.82, −0.07]). By con-
trast, Threshold-single breaks row balance on Fashion-MNIST (max abs. row sum 576) and
stalls early on original N-MNIST Bw = 4 (17.80 ± 4.52%, stopping at J = 11,898–15,033 under
S = 1,024, h = 1 vs. 39.13% for Threshold-pair at J = 10,000, and reaching 21.32% vs.
80.11% at J = 50,000 under an expanded S = 67,108,864, h = 1 grid).
Table 23: Severe bound blocking (Bw = 4, J = 100,000): ﬁve-seed test accuracy (%), exposures,
rejected pair fraction, and mean saturated coordinates.
Dataset
Rule
Test acc. (%)
Exposures
Rejected
Sat. coords
Fashion-MNIST
TC-CRP A
58.52 ± 2.75
6,912
26.4%
2,127.0
TC-CRP CUM
77.67 ± 0.75
158,690
96.7%
5,778.4
TC-CRP H2
76.53 ± 1.28
158,150
96.7%
5,806.8
Threshold-pair
74.90 ± 5.59
53,715
44.9%
411.2
Threshold-single
66.62 ± 6.69
24,064
62.7%
2,433.4
N-MNIST
TC-CRP A
52.45 ± 9.32
10,906
53.8%
4,116.4
TC-CRP CUM
84.44 ± 0.19
328,589
98.4%
10,793.6
TC-CRP H2
83.99 ± 0.35
320,758
98.3%
10,726.8
Threshold-pair
84.05 ± 0.31
62,909
91.6%
6,428.6
J.3
ROW CONSERVATION, WRITE COST, AND COMMON LATENCY SHIFTS
Device endurance and conductance bounds alone do not mandate zero row sums; rather, row
conservation gives exact linear-score invariance to a common additive shift of encoded latencies
(W ⊤
c (x + ∆1) = W ⊤
c x). A complete pair costs two unit writes, whereas an independent step costs
one. Removing pairing in Unpaired-topabs reduces accuracy at J = 750,000 by −33.77 pp
on Fashion-MNIST ([−43.27, −24.28]) and −61.04 pp on N-MNIST ([−67.56, −54.51]). Adding
a uniform ±128 shift to encoded test inputs at J = 750,000 (Table 24) leaves all predictions of A
invariant (0.00% ﬂips) while ﬂipping 25.08%–77.88% of Unpaired-topabs predictions. Mean-
while, Threshold-single reaches 76.13% on Fashion-MNIST and Unpaired-topabs
reaches 71.22% vs. A’s 70.84% on frozen non-negative CNN features at J = 500,000 (Appendix K),
showing that the effect of row conservation depends on representation and update rule.
Beyond uniform shifts, we re-encoded all 10,000 raw N-MNIST test streams under phys-
ical observation-window start offsets ∆t
∈
{−10, −5, −1, +1, +5, +10} ms using frozen
ﬁve-seed models from wide-bound J
= 750,000 (baselines:
Threshold-pair 85.916%,
Threshold-single 66.288%, and input-centered Threshold-single 62.466%; all 105 ac-
26

## Page 27

Under review as a conference paper at ICLR 2027
Table 24: Common encoded-input shift probe (±128 latency units without truncation) at J =
750,000, ﬁve-seed means.
Dataset
Rule
Baseline (%)
Shift −128 (ﬂip / acc.)
Shift +128 (ﬂip / acc.)
Fashion-MNIST
TC-CRP A
72.75
0.00%/72.75%
0.00%/72.75%
Fashion-MNIST
Unpaired-topabs
38.97
33.09%/43.39%
25.62%/31.24%
N-MNIST
TC-CRP A
78.33
0.00%/78.33%
0.00%/78.33%
N-MNIST
Unpaired-topabs
17.30
77.88%/61.19%
25.08%/14.56%
curacy, ﬂip, and tie counts veriﬁed). Negative shifts preserve all 42,036,067 events (≤314.89 ms),
whereas +10 ms excludes 235,287 earliest events and turns 35,808 active channels silent (1024).
Across all tested offsets, accuracy changes stay within 0.13 pp (Table 25); input centering lowers
un-centred Threshold-single ﬂip rates at +10 ms (0.852% vs. 1.116%) at the cost of a 3.82 pp
lower baseline.
Table 25: Physical observation-window offsets ∆t on raw N-MNIST test streams (frozen J =
750,000 models, ﬁve-seed means: ﬂip rate % / ∆acc. pp).
Offset ∆t
Threshold-pair
Threshold-single
Centered Threshold-single
−10 ms
0.122%/ + 0.048
0.624%/ −0.124
0.060%/ + 0.014
−5 ms
0.080%/ + 0.020
0.294%/ −0.040
0.034%/ + 0.004
−1 ms
0.006%/ −0.002
0.076%/0.000
0.006%/0.000
+1 ms
0.608%/ + 0.018
0.198%/ + 0.016
0.214%/ −0.012
+5 ms
1.276%/ + 0.018
0.572%/ + 0.064
0.516%/ −0.048
+10 ms
2.058%/ + 0.004
1.116%/ + 0.112
0.852%/ −0.020
J.4
BUDGETED INTEGER S4NN AT LOW-TO-MODERATE EXPLORATION BUDGETS
Table 26 compares TC-CRP against a unit-quantum integer adaptation of S4NN (Kheradpisheh &
Masquelier, 2020) (400 hidden units, T = 256, ﬁring threshold 100, γ = 3, learning rate 0.2,
regularisation 10−6, bound 109, accounting all integer weight changes from gradient, regularisa-
tion, and dead-neuron resets) across nine budgets anchored by a 1,000-write grid scan (121 audited
records) to 95% of historical single-run peak accuracy, with stability veriﬁed over the subsequent
+100,000 writes (101 checkpoints): MNIST CUM J = 109,000 (84.55% at 84.55% threshold,
101/101 passing), H2 131,000 (85.39% vs. 85.38%, 75/101), and A 277,000 (84.72% vs. 84.69%,
8/101); Fashion-MNIST CUM 180,000 (75.91% vs. 75.87%, 77/101), H2 241,000 (76.74% vs.
76.69%, 67/101), and A 717,000 (75.16% vs. 74.91%, 3/101); N-MNIST A 271,000 (74.47%
vs. 73.96%, 55/101), CUM 895,000 (83.24% vs. 83.23%, 47/101), and H2 1,043,000 (83.77% vs.
83.75%, 39/101). Experiments use ﬁve seeds (101/211/307/401/503) on previously used test sets;
N-MNIST inputs are compressed from 1024 to 256 temporal bins for S4NN compatibility. S4NN
uses 317,600 weights on images (928,800 on N-MNIST) versus TC-CRP’s 7,840 (23,120), and its
non-zero integer initialisation (Jinit = 879,414.6 on images, 2,407,323 on N-MNIST) is accounted
separately from training J. Both S4NN author scoring (permitting tied earliest spikes and fallback)
and strict earliest-spike scoring are reported. Although both layers of integer S4NN receive updates
in all ﬁve runs at MNIST J = 109,000 (28,422–29,699 hidden and 79,301–80,578 output unit
writes across 546–574 exposures, averaging 565.8), this budget averages only ≈0.34 unit writes
per weight across 317,600 parameters, yielding 65.59% author-scored accuracy and 3.97% strict ac-
curacy with 73.62% earliest-spike ties (Table 26). In a separate single-seed development run (seed
101, 5,900-sample internal validation split) up to J = 12,748,800, integer S4NN reaches 94.80%
strict validation accuracy on MNIST after 1,022 epochs (≈54.23M exposures), and 66.39% strict
validation accuracy on Fashion-MNIST in 24 epochs (≈1.22M exposures), showing that S4NN’s
MNIST shortfall in Table 26 reﬂects budget regime rather than asymptotic incapacity. EventProp
(Wunderlich & Pehle, 2021) remains untested under J.
27

## Page 28

Under review as a conference paper at ICLR 2027
Table 26: Budgeted integer S4NN adaptation vs. TC-CRP across nine pre-selected low-to-moderate
budgets (ﬁve-seed test means, %).
Dataset
Training J
A (%)
CUM (%)
H2 (%)
S4NN Author (%)
S4NN Strict (%)
MNIST
109,000
77.82
84.55
84.23
65.59
3.97
MNIST
131,000
79.51
85.45
85.39
47.61
6.07
MNIST
277,000
84.72
86.43
86.04
83.25
74.37
Fashion-MNIST
180,000
65.65
75.91
73.97
51.27
31.96
Fashion-MNIST
241,000
67.53
75.78
76.74
57.71
44.23
Fashion-MNIST
717,000
75.16
78.10
77.51
57.04
46.51
N-MNIST (256-bin)
271,000
74.47
80.15
79.35
65.47
48.28
N-MNIST (256-bin)
895,000
78.65
83.24
82.72
58.34
48.26
N-MNIST (256-bin)
1,043,000
80.55
82.54
83.77
60.81
48.06
28

## Page 29

Under review as a conference paper at ICLR 2027
K
TWO-LAYER PROTOTYPES AND FROZEN CIFAR10-DVS READOUTS
We evaluate a pure-linear two-layer decomposition alongside two preliminary 784 →128 →10
nonlinear prototypes and constrained readouts trained on frozen conventionally learned convolu-
tional features.
K.1
FIVE-SEED TWO-LAYER A EXTENSION
Across ﬁve seeds (211/307/401/503/607; 53,100/5,900/10,000 split), both layers use Bw = 127,
zero-sum integer rows, and complete ±1 pairs sharing one training ledger (Jtrain = 2,000,000,
hidden-ﬁrst commit, khid = 1, kout = 12, with Jinit = 101,632 charged separately).
The
hidden state is clip(round(W1x/256), 0, 1024), with mistake votes propagated via a straight-
through hidden gate (dot products use float64). Table 27 summarises the ﬁxed-endpoint test
results: on MNIST, two-layer A beats identically initialised frozen hidden weights by +10.84 pp
(99.1667% Bonferroni simultaneous interval [7.90, 13.77]; 5/5 seeds positive) and beats single-layer
zero-init A (+3.93 pp, [2.60, 5.26]); non-write-matched 20-epoch float64 Adam STE reaches
95.13 ± 0.36%. On Fashion-MNIST, two-layer A collapses to 37.51% versus 69.85% frozen be-
cause 52.54%–57.42% (3,100–3,388 of 5,900) validation inputs yield all-zero hidden activations
at Jtrain = 2,000,000. Mean layer writes are 1,103,291 hidden / 896,709 output on MNIST and
947,330 / 1,052,670 on Fashion-MNIST.
Table 27: Two-layer A (784 →128 →10) at Jtrain = 2,000,000: ﬁve-seed test accuracy (mean ±
sample SD, %).
Variant
Budget / Regime
MNIST (%)
Fashion-MNIST (%)
Two-layer A
Jtrain = 2M, Bw = 127
89.70 ± 0.44
37.51 ± 1.26
Frozen hidden + A
Jtrain = 2M, same init
78.86 ± 0.97
69.85 ± 1.29
Single-layer A
Jtrain = 2M, zero init, Bw = 127
85.77 ± 0.89
73.58 ± 2.07
Two-layer random pairing
Jtrain = 2M, Bw = 127
9.37 ± 1.36
13.24 ± 4.72
Float STE reference
20 epochs (not write-matched)
95.13 ± 0.36
85.53 ± 0.21
K.2
SINGLE-SEED PIECEWISE-LINEAR TWO-LAYER H2 VALIDATION
A separate H2 prototype (784 →128 →10, single seed 101, 5,900-sample internal validation split,
Bw = 109, Jinit = 100,352, khid = 5, kout = 64, alternating priority layer) replaces clipped ReLU
with a piecewise-linear hidden activation (slope +8 for z > 0, +1 for z < 0, and 1 at z = 0) and
maintains layer-speciﬁc H2 memories that subtract committed updates. As shown in Table 28, learn-
ing the hidden layer improves validation accuracy over the identically initialised frozen-hidden con-
trol on both MNIST and Fashion-MNIST at equal training writes (12.75M layer writes: 7,180,864
hidden / 5,567,936 output on MNIST; 6,644,992 / 6,103,808 on Fashion-MNIST). Both two-layer
prototypes remain preliminary single-hidden-layer probes using exact signal propagation rather than
full multilayer TTFS spiking dynamics.
Table 28: Single-seed two-layer H2 prototype (784 →128 →10): internal validation accuracy (%)
across matched training writes.
MNIST val. (%)
Fashion-MNIST val. (%)
Training J
Learned hidden
Frozen hidden
Learned hidden
Frozen hidden
3,187,200
90.73
83.02
75.31
75.20
6,374,400
91.98
83.90
78.05
73.36
12,748,800
93.76
83.44
77.88
76.00
Why nonlinear hidden activations are necessary. Under a pure linear two-layer decomposition
h = x + Ux, s = Wh (seed 101, 53,100/5,900 split, k = 128, Bw = 109, J = 12,748,800;
70,800 validation predictions veriﬁed in int64), the composite map W(I + U)x remains in the
29

## Page 30

Under review as a conference paper at ICLR 2027
linear hypothesis class while directing 98.60%–98.75% of budget writes to the 784-row hidden ma-
trix U, restricting output-row updates to 71/72/67 batches versus 5,361/5,554/5,547 on MNIST
(64/66/66 vs. 5,163/5,419/5,430 on Fashion-MNIST) across A/CUM/H2. Validation accuracy
consequently drops 5.69–12.27 pp below single-layer baselines (MNIST: A 76.69% vs. 86.86%,
CUM 78.69% vs. 87.78%, H2 78.59% vs. 88.36%; Fashion-MNIST: A 66.51% vs. 78.78%, CUM
74.49% vs. 80.19%, H2 69.78% vs. 78.34%), explaining why nonlinear hidden activations in Sec-
tions K.1 and K.2 are essential.
K.3
CONSTRAINED READOUTS ON FROZEN CIFAR10-DVS FEATURES
Following edge-learning workﬂows that pair pretrained representations with adaptable classiﬁers
(BrainChip Inc., 2026), we evaluate constrained linear readouts atop a frozen conventionally
trained 3,281,290-parameter residual CNN (EventResNetFrontend), trained for 40 epochs
with AdamW on 20-channel 64 × 64 log1p event-count volumes using the 9,000/1,000 ofﬁcial
split (8,100/900 internal train/val; test set previously used across the project). Training embeddings
are quantised using the 99.9th training percentile to [0, 1024] int32 (d = 2048). Front-end train-
ing lies outside the readout write budget J; this hybrid setting neither preserves integer/zero-sum
constraints in the front end nor demonstrates native chip compatibility or hardware energy savings.
Table 29 reports ﬁve-seed test means (up to 20 readout epochs, 1000 test clips) across eight
constrained readouts.
Both threshold arms select (S, h) = (262,144, 1) on validation seeds
17/29.
At the common reachable point J
=
250,000 (mean exposures:
A 14,986, H2
16,595, Manhattan-pair 12,810, Threshold-pair 30,670, Threshold-single 23,562,
Unpaired-topabs 14,218), A exceeds Manhattan-pair by +5.26 pp ([+3.01, +7.51]), H2
differs from Threshold-pair by −1.16 pp ([−2.50, +0.18]), and Unpaired-topabs trails
A by −1.20 pp ([−2.26, −0.14]) before reaching 71.22% vs. 70.84% at J = 500,000. Deterministic
ﬂoat L2 logistic regression (C = 0.1) on the same quantised features reaches 76.50%.
Table 29: Constrained readouts on frozen CIFAR10-DVS ResNet features: ﬁve-seed test accuracy
(%, mean ± SD) and reach counts (n/5); ﬂoat L2 linear reference is 76.50%.
Readout rule
J = 100,000
J = 250,000
J = 500,000
J = 700,000
TC-CRP A
67.10 ± 0.98 (5/5)
69.92 ± 0.29 (5/5)
70.84 ± 0.71 (5/5)
70.50 ± 0.54 (5/5)
TC-CRP CUM
67.86 ± 0.90 (5/5)
70.68 ± 1.35 (5/5)
— (0/5)
— (0/5)
TC-CRP H2
67.56 ± 0.66 (5/5)
70.78 ± 0.60 (5/5)
— (0/5)
— (0/5)
Manhattan-pair
63.36 ± 0.92 (5/5)
64.66 ± 1.52 (5/5)
66.46 ± 0.42 (5/5)
67.24 ± 0.95 (5/5)
Manhattan-single
53.28 ± 1.36 (5/5)
53.76 ± 1.18 (5/5)
53.38 ± 1.54 (5/5)
52.10 ± 1.64 (5/5)
Threshold-pair
68.60 ± 0.98 (5/5)
71.94 ± 0.70 (5/5)
— (0/5)
— (0/5)
Threshold-single
69.32 ± 0.96 (5/5)
71.94 ± 0.79 (5/5)
— (0/5)
— (0/5)
Unpaired-topabs
66.02 ± 2.66 (5/5)
68.72 ± 0.99 (5/5)
71.22 ± 0.48 (5/5)
72.70 (1/5)
30

## Page 31

Under review as a conference paper at ICLR 2027
L
PERSISTENT STORAGE, WRITEBACK LOCALITY, AND PLATFORM ENERGY
L.1
PERSISTENT ALGORITHMIC TENSORS AND ISOLATED TRAINING RUNTIME
Table 30 quantiﬁes the persistent algorithmic memory footprint and isolated equal-J training time
under the frozen core execution path (weights in CPU int32, histories in CPU int64, GPU
float64 scoring and int64 votes, 1 thread) on an Intel Core i7-13620H CPU with an NVIDIA
RTX 4050 Laptop GPU. Unlike Table 6 (which includes periodic validation and checkpoint over-
head), timings here exclude loading, warmup, evaluation, and saving. Across tasks, CUM and H2
store an 8Cd-byte training history (62,720 B = 61.25 KiB on image tasks with 31,360 B weights;
184,960 B on N-MNIST with 92,480 B weights), while A uses zero history bytes. Inference dis-
cards training histories (veriﬁed by exact prediction agreement with stripped checkpoints). On-
device training of CUM/H2 therefore requires auxiliary controller RAM and arithmetic support for
the history ledger.
Table 30: Persistent algorithmic tensors and isolated equal-J training wall-clock time (ﬁve-seed
mean ± sample SD).
Dataset (J)
Arm
Weights (B)
History (B)
Train time (s)
vs. A
Exposures
MNIST (12,748,800)
A
31,360
0
14.141 ± 0.354
+0.0%
685,507
CUM
31,360
62,720
15.398 ± 0.308
+8.9%
709,807
H2
31,360
62,720
15.662 ± 0.386
+10.8%
708,681
FMNIST (12,748,800)
A
31,360
0
14.507 ± 0.448
+0.0%
659,702
CUM
31,360
62,720
15.912 ± 0.516
+9.7%
692,527
H2
31,360
62,720
15.686 ± 0.144
+8.1%
693,014
N-MNIST (14,407,680)
A
92,480
0
20.090 ± 0.599
+0.0%
752,666
CUM
92,480
184,960
23.359 ± 0.043
+16.3%
835,910
H2
92,480
184,960
24.084 ± 0.150
+19.9%
832,960
L.2
WRITEBACK LOCALITY, COORDINATE CONCENTRATION, AND SHARED-TARGET
SAVINGS
Because equal unit-write counts J do not determine memory-system trafﬁc or spatial wear, we re-
played 50 training trajectories at J = 750,000 across Fashion-MNIST and N-MNIST (Table 31).
Relative to A, CUM and H2 suppress bidirectional reversals (1.34%–1.37% vs. 56.18% on Fashion-
MNIST; 0.41%–0.42% vs. 40.94% on N-MNIST) and lower int32 bit ﬂips per write (2.284 vs.
3.292 and 2.335–2.339 vs. 4.030). However, this temporal smoothing increases coordinate concen-
tration: on N-MNIST, top-1% coordinate share rises from 5.04% (A) to 7.59% (CUM) and 7.56%
(H2) with peak coordinate load growing from 205.4 to 292.2 / 291.6, and 32B-to-4B block write-
back ratios rise (2.508–2.517 vs. 2.210 on FMNIST; 3.893–3.921 vs. 3.112 on N-MNIST). Reduced
reversals therefore do not automatically imply uniform cell endurance.
At matched validation accuracy targets (75% on Fashion-MNIST and 80% on N-MNIST), H2
saves 87.5% of committed weight writes on Fashion-MNIST (250k vs. A’s 2,000k; 12,902 vs.
102,562 exposures, plus 1,040,272 int64 state writes) and 50% on N-MNIST (500k vs. 1,000k;
25,856 vs. 51,072 exposures, plus 5,170,240 int64 state writes). Under a parametric cost model
Emodel/ew = J + ρF + µM + λN (accounting committed writes J, bit ﬂips F, state writes M,
and exposures N), at (ρ, µ, λ) = (0, 0.1, 0) on the 80% N-MNIST target H2 totals 1,017,024 ver-
sus 1,000,000 for A (+1.7%), breaking even once λ > 0.675. Against budgeted integer S4NN on
Fashion-MNIST at J = 241,000 (ﬁve-seed means, decimal MB/GB), every rule records 0.964 MB
of 4B word writes, while 32B coalesced block writebacks are 2.112/2.366/2.359/6.515 MB across
A/CUM/H2/S4NN (64B blocks: 2.505/2.760/2.752/11.507 MB; S4NN-to-H2 32B ratios 2.72–2.87
across all three Fashion-MNIST budgets), dense state-element writes are 0/760,480/1,003,048 (≈
8.02 MB) versus 3,298,665,120 (≈26.39 GB) for S4NN, int32 bit ﬂips are 643,396 (H2) vs.
673,401 (S4NN), and S4NN incurs 879,415 initialisation writes (≈286,203 non-zero int32 loads)
versus 0 for TC-CRP.
31

## Page 32

Under review as a conference paper at ICLR 2027
Table 31: Replayed writeback locality and coordinate concentration at J = 750,000 (50 trajectories
across ﬁve seeds).
Dataset
Rule
Max load Top-1% share Reversals Flips / write 32B / 4B
Fashion-MNIST TC-CRP A
236.6
2.34%
56.18%
3.292
2.210
TC-CRP CUM
300.4
2.93%
1.34%
2.284
2.508
TC-CRP H2
303.2
2.93%
1.37%
2.284
2.517
Threshold-pair
298.4
2.80%
1.73%
2.311
2.494
Manhattan-pair
157.2
1.53%
55.36%
3.925
2.913
N-MNIST
TC-CRP A
205.4
5.04%
40.94%
4.030
3.112
TC-CRP CUM
292.2
7.59%
0.42%
2.335
3.921
TC-CRP H2
291.6
7.56%
0.41%
2.339
3.893
Threshold-pair
131.4
3.23%
34.35%
4.218
5.333
Manhattan-pair
68.2
1.70%
49.84%
5.026
5.455
L.3
HOST CPU AND DISCRETE GPU PLATFORM ENERGY MEASUREMENTS
To measure end-to-end energy on host CMOS hardware, Table 32 reports continuous 30s and 60s
execution-window measurements on the Intel Core i7-13620H CPU package plus NVIDIA RTX
4050 Laptop GPU for Fashion-MNIST seed 101 at J = 241,000 (12 windows: three 30s and three
60s windows per algorithm; 1,029 total runs, 36 endpoint checks passing). At 60s, TC-CRP H2
consumes 85.0% less combined CPU+GPU energy per run than budgeted integer S4NN (16.24 vs.
108.38 J/run). Because this workload runs host PyTorch/CUDA kernels with differing parameter
counts, state trafﬁc, and epoch schedules, these telemetry readings characterise host software execu-
tion rather than dedicated neuromorphic chip or resistive-memory device physics.
Table 32: Host CPU-package and discrete GPU continuous window energy on Fashion-MNIST
(seed 101, J = 241,000, J/run).
Rule
Window
CPU (J/run)
GPU (J/run)
Total (J/run, mean ± SD)
TC-CRP H2
30s
11.19
5.35
16.53 ± 0.50
60s
10.89
5.35
16.24 ± 0.59
Integer S4NN
30s
58.71
51.17
109.88 ± 1.82
60s
57.52
50.86
108.38 ± 0.39
32
