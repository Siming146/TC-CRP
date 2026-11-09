# TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers

English reading copy (24 pages). Formulas and tables lose their layout here; use the PDF for the authoritative version.

## Page 1

Under review as a conference paper at ICLR 2027
TC-CRP:
Budgeted
Integer
Learning
through Zero-Sum Weight Transfers
Anonymous authors
Paper under double-blind review
Abstract
Biological synapses have bounded capacity and a minimal discrete unit,
which motivates learning rules whose updates are a ﬁnite number of discrete
writes rather than unrestricted displacements. Under an execution model
that admits only integer within-row transfers with a conserved algebraic
sum, bounded coordinates and a cumulative write budget, specifying how
parameters should change is not yet an executable action: rounding, trun-
cation and terminal weight bounding each control a diﬀerent quantity, and
none accounts for the writes already committed. To ﬁx these issues, we in-
troduce TC-CRP, which turns task learning signals into budget-constrained,
zero-sum weight transfers: class-discriminative votes decide which coordi-
nates are worth modifying, and an executor realises that order as paired ±1
unit transfers under the remaining budget. Complete-pair commits preserve
integer weights, exact row-sum conservation, the coordinate bound and the
budget. Because the budget is spent batch by batch and coordinates are
bounded, a batch cannot always execute what it proposes: a candidate
may already sit at the bound, and the remaining budget may admit only
an incomplete pair. Away from these two situations the ranked choice max-
imises alignment with the learning signal over the feasible unit-action set,
which provides a principled basis for budget allocation; and it is precisely
these situations that turn a single choice into a sequence of cross-batch deci-
sions, which is where memory enters. We therefore examine two cross-batch
memory mechanisms, historical signal accumulation and residual-demand
tracking, which change the order in which actions are chosen rather than
which actions are legal. These results clarify how feasible update selection
and historical memory interact under constrained parameter modiﬁcation.
1
Introduction
A learning rule usually speciﬁes how parameters should change as a real-valued vector.
Under the execution model studied here that speciﬁcation is not yet an action: every com-
mitted change must be an integer within-row transfer that adds one to one coordinate and
subtracts one from another, coordinates are bounded, and the whole run admits only a
ﬁnite number of such writes. The parameter state and the execution history are therefore
diﬀerent objects. A coordinate incremented and later decremented returns to its previous
value while both writes remain spent, so a short displacement in parameter space does not
imply a small cost. Three natural shortcuts each control a diﬀerent quantity and none of
them enforces the required combination: per-coordinate rounding ignores the balance be-
tween the two endpoints, independent truncation can violate the row sum, and bounding
the terminal weight magnitude says nothing about how many writes have been committed.
Learning must therefore answer two connected questions: where the current batch signal
asks for a change, and which changes can actually be committed as legal unit actions within
the remaining budget.
Consider a concrete step. Let one class row have six coordinates, let the executor commit
two pairs per batch, and suppose the current signal orders the coordinates by priority as
1, 2, 3, 4, 5, 6, with coordinate 1 highest. A conventional update would move coordinate 1 by
a real-valued amount, which the execution model forbids. The executor instead proposes the
1

## Page 2

Under review as a conference paper at ICLR 2027
pairs (1, 5) and (2, 6): each adds one to one endpoint and subtracts one from the other, so the
row sum is unchanged and the cost is four unit writes. If coordinate 5 has already reached
its lower bound, the ﬁrst pair is illegal; the executor drops it, keeps (2, 6), and no longer
acts on its highest-priority coordinate. The example ﬁxes both what the model delivers
and what it costs. The committed action is guaranteed to be optimal for the current signal
when no pair is dropped at the bound and the batch is not cut by the budget preﬁx; when
either condition fails that guarantee no longer holds. Because J counts writes rather than
distance, a row can also return to a previous state after spending writes in both directions.
Restricted and regulated plasticity motivates the study of learning rules whose updates
are limited to a ﬁnite number of discrete writes; synaptic scaling experiments show that
neuronal input strength changes systematically with activity conditions (Turrigiano et al.,
1998). That observation motivates the execution model rather than ﬁxing it, and it does
not imply equally spaced integer weights or the conservation of a signed algebraic row sum.
We therefore treat these conditions as an explicit mathematical model, in which parameters
are integers, a unit transfer inside a row preserves the algebraic sum, and the number of
historical writes deﬁnes the cost, and we study what follows from the model without equating
it with non-negative synaptic capacity or receptor dynamics.
Cost is deﬁned by committed writes rather than by displacement. We constrain training
by the cumulative number of unit modiﬁcations J instead of a terminal weight diﬀerence,
which also gives “equal budget” a precise meaning: compared methods consume the same
number of unit writes, though they need not read the same number of training samples or
spend the same computation time. Under this deﬁnition a method can end far from its
starting point after few writes, or close to it after many.
TC-CRP separates the class-discriminative signal from the executor. For samples on which
the true class does not beat the strongest competing class, the signal adds the feature vector
to the true class and subtracts it from the competing class; the executor then selects high-
and low-priority coordinates in each active row and commits pairs of +1/−1 modiﬁcations.
The ranking gives a local and exact basis: if all candidates are executable and no budget
preﬁx truncates the run, the selected endpoints maximise a linear alignment objective over
the prescribed unit-action set. This property explains how a single action follows the ranking
signal. It does not turn training into a global optimiser of the classiﬁcation loss.
A second question arises from the budget rather than from the signal: a batch demand
cannot necessarily be executed in full, which raises the question of whether historical priority
should be carried across batches.
We consider two optional memory variants, one that
accumulates the centred demand and one that additionally subtracts the writes already
committed (Section 3.3); their predictive eﬀect is evaluated separately (Section 5), and an
algebraic identity relating the two does not by itself establish that either is better.
Our contributions follow this order. First, we formalise learning under an execution model
whose updates are historical, discrete and zero-sum, which makes the parameter state and
the execution history distinct objects and deﬁnes the feasible unit-action set (Section 3).
Second, we give a deterministic signal-to-action executor whose complete commits preserve
integer feasibility, exact row-sum conservation and the budget, and we show that its ranked
selection solves a conditional per-row alignment problem in the unobstructed regime and
fails in two identiﬁable execution conditions (Section 4). Third, we report ﬁndings that the
framework keeps separable: at equal write budgets coordinate ranking matters, since the
ranked policy substantially outperforms the speciﬁed random coordinate policy; the addi-
tional accuracy beneﬁt of executed-action subtraction is not established; and the calibrated
diagnostics show that better tracking of a constructed target does not by itself yield a better
closed-loop classiﬁer (Section 5).
2
Related Work
Class-discriminative updates. Multiclass online learning has long adjusted parameters
between the true class and a competing class. The max-score update of Crammer and Singer
adds x to the true class and subtracts x from the highest-scoring wrong class (Crammer &
2

## Page 3

Under review as a conference paper at ICLR 2027
Singer, 2003). Our supervised vote is related to that direction; the diﬀerence is that weights
are frozen inside a batch, votes are aggregated, and the result then passes through a row-
wise zero-sum integer unit executor. A shared direction does not make the whole algorithm
equivalent, and the theoretical results for online per-example updates do not transfer directly
to batch aggregation, a ﬁxed quota, and a history of budget truncation.
Discrete updates and error feedback. signSGD compresses communication by trans-
mitting gradient signs (Bernstein et al., 2018), but a sign representation does not require
equal numbers of increments and decrements in a row, and it is not the same as modify-
ing few coordinates. NITRO-D already combines local error signals with IntegerSGD for
integer CNNs (Pirillo et al., 2025), so integer training is not an empty area. We focus on
action selection when an integer unit step, an algebraic row sum, and a bounded number of
historical writes hold simultaneously, and we therefore do not claim that existing learning
rules generally fail on integers or constraints.
Error feedback stores compression error for later updates (Karimireddy et al., 2019); spar-
siﬁed SGD with memory explicitly accumulates and subtracts transmitted updates (Stich
et al., 2018). Safe-EF addresses non-smooth constrained optimisation (Islamov et al., 2025),
and dual averaging has been combined with EControl for composite objectives (Gao et al.,
2025). Error diﬀusion also compensates requested-versus-implemented setpoints in discrete-
time control (Bernstein et al., 2016), while residual learning has been studied for pulse-
updated resistive devices and limited response granularity (Wu et al., 2026). These prece-
dents rule out novelty claims for accumulation and subtraction alone. We examine their
behavior with paired zero-sum unit actions, a V ̸= 0 gate, bound-induced dropping, and a
run-wide budget preﬁx. Their convergence guarantees are not inherited by this executor;
CUM separates accumulation from execution subtraction.
Temporal coding and event learning. Event-driven networks can be trained in several
supervised ways. EventProp, for example, computes exact gradients with the adjoint method
and jump conditions rather than a surrogate gradient (Wunderlich & Pehle, 2021). We do
not train continuous-time output neuron dynamics; we form integer inputs from ﬁrst-spike
or ﬁrst-event latencies and decide with a single linear score layer. This lets input timing and
restricted weight learning be studied separately, and it limits our interpretation of complex
temporal tasks. The real event experiment uses DVS Gesture (Amir et al., 2017) but keeps
only the ﬁrst event within the ﬁrst second of each pooled channel; it is not an evaluation of
temporal processing over the full event stream.
Integer training in spiking networks. I-LIF uses integer-valued training activations and
spike-driven inference (Luo et al., 2024); full-integer online training also addresses convolu-
tional and recurrent SNNs (Gomez & Tang, 2025). Integer representation and our historical
unit-modiﬁcation budget constrain diﬀerent quantities: a low-precision update need not be
a paired unit write. NeuroTrain surveys training signals and locality in SNNs (Caviglia
et al., 2026). In our rule, writes are conﬁned to a row, but vote formation uses labels and
competing-class scores and selection sorts the row; we do not claim fully local synaptic
learning.
Scope of the cost claim. The budget J counts committed unit writes. It is not time,
not energy and not a hardware measurement: recent re-evaluations show that rate-coded
SNN inference only beats an equivalent quantised network inside speciﬁc spike-rate and
time-window regimes once data movement is accounted for (Yan et al., 2026). We therefore
make no energy claim, and we report recorded wall-clock time separately from J.
Taken together, this work borrows three elements: the class-discriminative direction, the
idea of carrying an accumulated signal across updates, and the practice of reporting a mod-
iﬁcation count separately from wall-clock time. What the combination yields is not a single
stronger rule but three separable observations. Ranked selection over feasible unit actions
has an exact optimality characterisation together with two execution conditions that break
it. Execution subtraction changes trajectories under shared votes, but its additional clas-
siﬁcation beneﬁt is not consistently established. Row-wise calibration before accumulation
can reverse the cumulative direction, so improved tracking of the resulting target does not
establish better classiﬁcation.
3

## Page 4

Under review as a conference paper at ICLR 2027
Figure 1: The TC-CRP execution pipeline turns a batch of discriminative votes into legal
unit updates. Each batch forms a centred demand U, ranks coordinates by the priority vector
g, and proposes k pairs that add one to one coordinate and subtract one from another; a
pair is committed only when neither endpoint leaves the bound and the remaining budget
admits a complete pair, so bound dropping (1) and budget-preﬁx truncation (2) are the
two execution conditions under which the ranked choice is no longer optimal. The dashed
feedback edge shows that committed updates change the next batch’s votes, and the grey
block marks the optional memory variants, which carry priority across batches but are not
part of the default rule A.
3
Problem Setup and TC-CRP
Figure 1 summarises the pipeline; the subsections below deﬁne each step.
3.1
Parameters, decision rule, and cost
Let a sample be (xi, yi) with xi ∈Zd and yi ∈{1, . . . , C}. The model has no hidden layer,
W ∈ZC×d starts from W0 = 0, every row satisﬁes 1⊤Wc = 0, and |Wcj| ≤Bw. Prediction
takes the unique maximum of W ⊤
c xi, and a tie for the maximum is always counted as an
error. TTFS here denotes input encoding, not output spike racing.
Each action adds one to one coordinate and subtracts one from another coordinate in the
same row. Training cost is J = 2Npair, where Npair is the number of complete pairs commit-
ted in the history, and the even total budget is B. This counts every weight unit modiﬁcation,
including writes that a later reverse modiﬁcation cancels. A zero row sum also does not
preserve the weight L1 norm: (0, 0) →(1, −1) keeps the row sum and increases L1. The
algebraic row sum, the terminal weight magnitude, and the cumulative modiﬁcation budget
are therefore three diﬀerent constraints.
3.2
Compact core definition
Fix 1 ≤k ≤⌊d/2⌋and Bw ≥1, with all memories initialised to zero. Inside batch t with
index set It the pre-batch weights are frozen:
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
4

## Page 5

Under review as a conference paper at ICLR 2027
Ties between competing classes take the smallest class index. A sets gt = Vt and stores no
memory; CUM and H2 set f
Mt = Mt−1 + Ut and gt = f
Mt. Only rows with Vt,c ̸= 0 act:
the coordinates are sorted by g in descending order, with equal values ordered by ascending
index, to give πc, and the rule proposes
(pcℓ, ncℓ) = (πc,ℓ, πc,d−k+ℓ),
δcℓ= epcℓ−encℓ,
ℓ= 1, . . . , k.
(3)
If either endpoint would leave the bound after its unit step, the whole pair is dropped and
no replacement is drawn. The surviving pairs are ordered by class index and then by ℓ, and
only a preﬁx of complete pairs satisfying J + 2 ≤B is committed. Writing ∆Wt for the sum
of the committed actions and nt for the number of committed pairs,
Wt = Wt−1 + ∆Wt,
Jt = Jt−1 + 2nt,
Mt = f
Mt −1[H2] ∆Wt
(CUM, H2).
(4)
The demand U of a batch is incorporated exactly once. If the run is saved or reaches an
intermediate budget point inside a batch, the original pair list and the commit cursor are
retained; resumption continues the commit without recomputing V or adding U again, and
H2 subtracts only what was actually committed. Equation (4) describes a complete batch;
a partially committed state uses the same f
Mt of that batch together with the modiﬁcations
committed so far.
3.3
The three rules and execution semantics
A is the memoryless default rule of the framework. Its ranking may use either V or U,
because (2) only rescales a row by a positive factor and shifts it by a constant, which leaves
the coordinate order unchanged. CUM and H2 rank by their own historical memory, and
the subtraction in H2 can change the relative priority of the next batch and, through W,
the future votes. The two rules may therefore commit diﬀerent actions and, in free training,
receive diﬀerent subsequent signals.
“Demand” here refers speciﬁcally to the integer centred signal of (2). It is not calibrated as
a physical amount of writing that one batch can complete. The factor d does not aﬀect the
ranking of A, but it ﬁxes the relative scale between signal accumulation and unit subtraction
in H2, and changing it changes the memory rule. We keep this original deﬁnition, and we
do not infer from the word “residual” that the demand has been correctly calibrated, nor do
we read the magnitude of accumulated demand as the number of batches still required.
The gate and the pairing order are part of the algorithm. A row with V = 0 does not act
even when it holds non-zero memory; a non-zero constant V can produce U = 0 and still
selects pairs by the tie rule. The negative endpoints in (3) come from the original order of
the last k entries of the same descending list, not from a reversal of the lowest values. Under
complete execution the endpoint set determines the linear objective, but under pair dropping
or preﬁx commits the pairing order changes the actual action. The ﬁxed class order also
means that a limited remaining budget is not re-allocated globally across classes. Keeping
these rules is what makes the formulas, the experiments and the resumable implementation
agree.
4
Theoretical Properties
The properties below treat safe arithmetic and complete pairs as the state-commit boundary;
proofs are in Appendix A.
Proposition 1 (feasibility). Starting from zero, after any committed complete pair the
weights remain integers, every row sum stays zero, and the bound holds. Inside a batch
each coordinate of a row is modiﬁed at most once, and each row commits at most k pairs;
throughout the run J ≤B. The statement allows in-batch budget truncation and does not
guarantee that the budget is reached within a ﬁnite number of epochs.
The reason is that each pair has one +1 and one −1, the two ends of the sorted list do
not overlap, the bound check precedes the commit, and the budget increases in whole pairs.
A machine implementation still has to protect ﬁnite integer ranges. The current weights
5

## Page 6

Under review as a conference paper at ICLR 2027
use int32 and the memories and centred demands use int64; scoring uses ﬂoat64 and runs
within the range where integer dot products are exactly representable. We therefore prove
integrality and conservation of the update state, not that the entire execution stack uses
integer hardware.
Proposition 2 (conditional per-row linear optimality). For a row that satisﬁes the
V ̸= 0 gate, if no candidate is blocked by the bound and the run is not truncated by the
budget preﬁx, its action Pk(g) satisﬁes
Pk(g) ∈arg
max
δ∈{−1,0,1}d, 1⊤δ=0, ∥δ∥1≤2k g⊤δ.
(5)
Moving a positive endpoint to a larger g and a negative endpoint to a smaller g does not
decrease the objective, and since k ≤d/2 ﬁlling up to k pairs does not decrease it either.
The statement holds for the current-batch signal of A and for the respective memory signals
of CUM and H2. On the action set with exactly k pairs every action has squared norm 2k,
so maximising the inner product is equivalent to minimising the Euclidean distance to g;
when fewer than k pairs are allowed the norm is no longer constant and the same inference
does not hold.
Bound-induced dropping and budget preﬁxes preserve Proposition 1 but not the optimality
of (5) over the remaining feasible set. Appendix A gives a counterexample with gain 8 and
a feasible alternative with gain 9. The per-row property also does not cover a global budget
allocation across classes, nor a decrease of the prediction loss, convergence, or generalisation.
It justiﬁes an unobstructed unit selection without presenting the ranking heuristic as a
solution to the whole training problem.
Proposition 3 (memory identity). Let D be the sum of the U of all batches that have
started, including the current batch whose signal has been incorporated but whose pairs are
not fully committed. On each trajectory,
MCUM = D,
MH2 = D −(W −W0).
(6)
The identity follows by induction: starting a batch adds the same U to D and to the memory,
and every committed action adds δ to W and subtracts δ only from the H2 memory. In free
training the two methods usually have diﬀerent D, so one cannot write MCUM −MH2 = W
across trajectories. The identity states the ledger meaning of subtraction and cannot by
itself determine its accuracy eﬀect.
5
Experiments
5.1
Comparison questions and common setup
The experiments follow the order in which the framework raises its questions. Do the runs
stay legal, and do they fall inside the conditions that the optimality statement requires
(Section 5.2)?
Does the ranking step matter at all, compared with a speciﬁed random
coordinate policy at equal write budget (Section 5.3)? What does execution subtraction
change mechanically, when the vote input is held ﬁxed (Section 5.4)? Does memory change
classiﬁcation under an equal write budget, and where do the implemented same-feature
references stand (Appendix C and Appendix F)? A real-event representation is added as
a minimal supplement, and the calibrated variants are analysed as a separate diagnostic.
These protocols answer diﬀerent questions and cannot be merged into a single ranking.
A/CUM/H2 all start from zero weights, and the memory rules start from zero memory;
batch size is 128, k = 128, the margin threshold is 1, Bw = 109, and tied predictions count
as errors. The image tasks use d = 784 and C = 10; the event task uses d = 2048 and C = 11.
We freeze the encoding, the executor and the decision rule, and vary only the ranking signal:
the current-batch vote of A, the accumulated memory of CUM, and the execution-subtracted
memory of H2. Accuracy is reported in percent, diﬀerences in percentage points (pp), and
± denotes the sample standard deviation across seeds. Original ﬁles and code entries are
listed in Appendix D, and per-seed primary values are in Appendix C.
MNIST (LeCun et al., 1998) and Fashion-MNIST (Xiao et al., 2017) both use integer TTFS
inputs.
The inherited cache provides a pool of 59000 samples; each seed then splits it
6

## Page 7

Under review as a conference paper at ICLR 2027
into 53100 training and 5900 validation samples, with a test set of 10000. The ﬁve seeds
are 101, 211, 307, 401 and 503, and they change both the split and the training order,
while initialisation stays at zero. Within a seed the three methods share the split and the
order-generation rule.
The pre-speciﬁed validation points are J = 3187200, 6374400 and 12748800; the primary
result uses only the ﬁxed test endpoint at the largest J, and no checkpoint is selected by
validation value. All 30 training cells reached that endpoint, and each cell was tested once
after all training had ﬁnished. The test set has been used in earlier work of this project,
so these are comparisons under a ﬁxed protocol rather than a ﬁrst blind evaluation on an
untouched test set.
An equal J equalises only the number of weight unit modiﬁcations. Diﬀerent rules have
diﬀerent active rows and legal pairs per batch, so by the same endpoint they have traversed
diﬀerent numbers of samples (Appendix C); equal modiﬁcation counts are therefore not
equal data exposure or equal computation.
5.2
Budget validity and capacity audit
Because the bound is part of the model, we also audited the saved weights of all 99 endpoints
(90 image validation checkpoints from three arms, ﬁve seeds and three budget points, plus 9
event endpoints). The conﬁgured bound is Bw = 109. The largest absolute weight anywhere
is 5467 on the image tasks and 61 on the event task, which is 5.5 × 10−6 and 6.1 × 10−8 of
the bound respectively; no coordinate reaches the bound in any saved state, and every row
sum is exactly zero.
A run-wide argument complements the snapshots: each started batch changes any coordi-
nate by at most one unit, and the maximum recorded batch counts are 5554 for images
and 66 for events, so the bound cannot bind in these runs provided resumption does not
recommit a batch (covered by the core’s synthetic checks). These are therefore wide-bound
experiments, and the smaller-bound study in Appendix E.3 evaluates binding constraints.
The same audit re-ran the existing 90 validation points from saved predictions and labels
instead of re-evaluating models. Appendix C reports the resulting curve. Its descriptive
pattern is that the memory rules keep a positive mean advantage over A at all three points
while the advantage shrinks, and that the H2-versus-CUM ordering reverses between the
two tasks at the largest point (−0.410, −0.146 and +0.512 pp on MNIST against +1.315,
+0.397 and −1.169 pp on Fashion-MNIST). These three points carry no signiﬁcance stars
and do not change the primary endpoint or its test.
Additional experiments in Appendix E delimit these ﬁndings. Five fresh seeds give CUM−A
diﬀerences of +0.532 and +2.342 pp with descriptive 95% intervals excluding zero; these
do not replace the original simultaneous intervals. On CIFAR-10, mean accuracy is 17.38%
for A versus 16.15% for CUM and 16.53% for H2.
Smaller bounds preserve feasibility
without supporting the preregistered expectation of greater beneﬁt from subtraction. The
temperature study uses cumulative memory, not A, and the higher H1 reference is unpaired;
neither identiﬁes a causal cost of A’s constraints.
5.3
Random-pairing control
RAND changes A’s coordinate selection while retaining its vote-generation rule, V ̸= 0 gate,
bound checks and budget accounting. Its numerical votes need not equal A’s because its
weights evolve diﬀerently.
In each active row, in ascending class order, RAND draws a
uniform permutation ρ from a dedicated CPU generator seeded by 1000003 + run seed and
proposes (ρℓ, ρd−k+ℓ), ℓ= 1, . . . , k. Blocked pairs are dropped without replacement and
only complete pairs in the remaining budget preﬁx are committed. RAND has no memory;
vote magnitudes do not inﬂuence selection.
RAND is a deliberately weak negative control: it destroys directional information rather
than providing a strong competitor. It therefore tests whether the ranking step matters, and
it cannot test the value of residual subtraction or establish superiority over a strong baseline.
7

## Page 8

Under review as a conference paper at ICLR 2027
Table 1: Random-pairing control at the ﬁxed endpoint J = 12,748,800. RAND uses ﬁve
seeds and the frozen A endpoints serve as the reference arm; diﬀerences are 100×(A−RAND)
in percentage points, and SD is the sample standard deviation across the ﬁve seeds. Each
task family uses a 97.5% two-sided paired t interval with four degrees of freedom, so the two
comparisons cover at least 95% jointly under the paired t model.
Task
RAND (%)
A (%)
Mean diﬀ. (pp)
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
Table 2: Mechanical comparison under a shared exogenous V . “Diﬀerent steps” means that
the weights or the pair list diﬀer at that step; it does not mean that all components of the
31 states diﬀer.
Task
Batches
First step
Diﬀering steps
Terminal L1 diﬀerence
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
Because RAND changes its own weights and therefore its future votes, the comparison is
between two complete policies rather than a single-step causal estimate. Table 1 shows that
A outperforms this speciﬁed random policy on both tasks at equal J. Both simultaneous
lower bounds exceed zero and the pre-set 0.5 pp interpretation threshold. The comparison
establishes neither universal necessity of ranking nor superiority over strong competitors,
and does not test residual subtraction.
All RAND cells committed the full quota and traversed 637200 samples in 4980 vote batches
(12 epochs), fewer than A’s mean traversals of 685507.2 and 659702.4 on the two tasks. The
arms match modiﬁcation budget, not sample exposure. Some individual RAND accura-
cies are below 10%; these values alone do not identify their cause. This add-on protocol
was designed after A’s results were known and does not replace the six primary memory
contrasts.
5.4
Shared votes: the mechanical effect of subtraction
To remove the confound that diﬀerent weights produce diﬀerent input votes, we reuse a 32-
batch vote sequence generated by A with seed 2026 and feed exactly the same exogenous V
to CUM and H2. Each task uses one sequence with 128 samples per batch; this comparison
concerns actions and parameters only, and no new model accuracy is evaluated. Table 2
reports the mechanical comparison. Identical inputs and identical total pair counts still
produce diﬀerent terminal states, so subtraction is not mechanically inert on these sequences.
This supports comparing CUM and H2 as diﬀerent execution policies, but it does not identify
the causal source of accuracy diﬀerences in free training. In particular, the replay cannot
show that subtraction denoises, compensates a bias, or improves long-run classiﬁcation.
Both methods commit 40832 pairs, that is J = 81664, on each task.
5.5
Memory under an equal write budget
At the ﬁxed endpoint J = 12,748,800 the memory rules have higher means than the mem-
oryless rule A on both image tasks: CUM−A is +0.342 pp on MNIST and +3.066 pp on
Fashion-MNIST, and H2−A is +0.764 and +1.870 pp. None of the four simultaneous in-
tervals excludes zero, and H2−CUM changes sign across the two tasks (+0.422 and −1.196
pp). Appendix C gives the full panel (Table 4) and the per-seed diﬀerences (Figure 2). The
primary simultaneous analysis therefore does not conﬁrm an improvement over A; the ﬁve
fresh seeds in Appendix E.4 give descriptive CUM−A intervals that exclude zero, and these
do not replace the primary analysis.
8

## Page 9

Under review as a conference paper at ICLR 2027
5.6
Real events: a minimal supplement on DVS128 Gesture
The full supplement is reported in Appendix G. On DVS128 Gesture at the ﬁxed endpoint
J = 168,960 the three-seed means are 36.458 ± 2.842% for A, 40.394 ± 1.446% for CUM and
41.435 ± 1.912% for H2, and a single real-valued row-zero-sum ridge ﬁt reaches 31.944%.
All three descriptive 95% paired intervals cross zero, so this small sample supports neither
a signiﬁcant improvement nor an equivalence verdict, and it does not change the conclusion
drawn from the image tasks.
5.7
Same-feature nearest neighbours: a separate best-validation panel
To avoid comparing only inside the framework, we report an existing same-feature ﬁve-
method panel. It covers two tasks and three seeds (2026, 1, 2); all methods use the same
features, the same split within a seed, the unique-maximum decision rule and a single layer
with 7840 parameters. The metric is the best validation accuracy within 20 epochs, with
20 validation evaluations and zero test evaluations per cell. This panel diﬀers from the
ﬁxed-J comparison reported in Appendix C and does not match the number of historical
modiﬁcations.
The three-seed means are listed in Appendix F. The zero-sum ﬂoating-point linear refer-
ence reaches 90.22 on MNIST and 82.80 on Fashion-MNIST, and the multiclass perceptron
reaches 90.45 and 84.26.
Both exceed the three unit-pairing rules (A 87.98 and 78.69,
CUM 88.61 and 81.16, H2 88.66 and 81.35). These references position the present method
rather than compete with it on equal terms. The former carries the historical code name
float_linear_free but centres the weight rows; the latter cannot be called non-integer
merely because its dtype is ﬂoating point. Neither shares the unit-pairing execution or the
historical modiﬁcation bound, so the diﬀerences mix update magnitude, execution choice
and cost, and they cannot be attributed to a single constraint. This panel does not sup-
port a general accuracy advantage of TC-CRP, and it is not a theoretical upper bound on
its achievable accuracy. The calibrated variants, which separate target construction from
tracking and classiﬁcation, are analysed in Appendix H.
6
Discussion and Conclusion
TC-CRP separates signal formation, unit execution and historical memory. Complete-pair
commits preserve feasibility, the conditional ranking property explains unobstructed row
selection, and the memory identity records accumulated signal minus executed actions.
None guarantees loss descent, budget reachability or a target accuracy.
The experiments distinguish execution eﬀects from task beneﬁt. Subtraction changes shared-
vote trajectories; cumulative-memory gains depend on task and protocol, and H2 has no
consistently established additional accuracy beneﬁt.
Calibrated extensions further show
why target geometry and tracking should be checked separately from classiﬁcation. The
independent negative conﬁrmation remains part of this evidence rather than being replaced
by its positive development results.
The scope of these results is narrower than the mechanism. Two boundaries follow from
the model itself: a signed row sum is not conservation of a non-negative biological resource,
and the budget counts committed writes rather than a physical measurement. Two more
follow from what we chose to study: binding bounds preserve feasibility without establishing
an advantage under saturation, and every task uses a ﬁxed ﬁrst-time representation with a
linear readout, so the event supplement over three order seeds and six test subjects does not
establish general performance on full event dynamics. The calibration diagnostics reuse short
external vote streams and cannot identify the complete cause of closed-loop degradation.
The supported conclusion is that legal unit updates, historical priorities and predictive out-
comes can be studied separately within one explicitly constrained framework. The observed
improvements and failures delimit the tested mechanisms; they do not establish a generally
superior learning algorithm.
9

## Page 10

Under review as a conference paper at ICLR 2027
References
Arnon Amir, Brian Taba, David Berg, Timothy Melano, Jeﬀrey McKinstry, Carmelo Di
Nolfo, Tapan Nayak, Alexander Andreopoulos, Guillaume Garreau, Marcela Mendoza,
JeﬀKusnitz, Michael Debole, Steve Esser, Tobi Delbruck, Myron Flickner, and Dhar-
mendra Modha. A low power, fully event-based gesture recognition system. In IEEE
Conference on Computer Vision and Pattern Recognition, pp. 7243–7252, 2017. URL
https://openaccess.thecvf.com/content_cvpr_2017/html/Amir_A_Low_Power_CVP
R_2017_paper.html.
Andrey Bernstein, Niek J. Bouman, and Jean-Yves Le Boudec. Real-time minimization
of average error in the presence of uncertainty and convexiﬁcation of feasible sets, 2016.
URL https://arxiv.org/abs/1612.07287. arXiv:1612.07287.
Jeremy Bernstein, Yu-Xiang Wang, Kamyar Azizzadenesheli, and Animashree Anandkumar.
signSGD: Compressed optimisation for non-convex problems. In International Conference
on Machine Learning, volume 80 of PMLR, pp. 560–569, 2018. URL https://proceedi
ngs.mlr.press/v80/bernstein18a.html.
Alessio Caviglia, Filippo Marostica, Roberta Bardini, Alessandro Savino, and Stefano Di
Carlo. NeuroTrain: Surveying local learning rules for spiking neural networks with an
open benchmarking framework, 2026.
URL https://arxiv.org/abs/2605.15058.
arXiv:2605.15058.
Koby Crammer and Yoram Singer.
Ultraconservative online algorithms for multiclass
problems.
Journal of Machine Learning Research, 3:951–991, 2003.
URL https:
//jmlr.org/papers/volume3/crammer03a/crammer03a.pdf.
Yuan Gao, Anton Rodomanov, Jeremy Rack, and Sebastian Stich. Composite optimization
with error feedback: the dual averaging approach, 2025. URL https://arxiv.org/abs/
2510.03507. arXiv:2510.03507.
Ismael Gomez and Guangzhi Tang. Full integer arithmetic online training for spiking neural
networks. In International Conference on Artiﬁcial Neural Networks, 2025. URL https:
//arxiv.org/abs/2509.06636. arXiv:2509.06636.
Rustem Islamov, Yarden As, and Ilyas Fatkhullin. Safe-EF: Error feedback for non-smooth
constrained optimization. In International Conference on Machine Learning, volume 267
of PMLR, pp. 26542–26585, 2025. URL https://proceedings.mlr.press/v267/islam
ov25a.html.
Sai Praneeth Karimireddy, Quentin Rebjock, Sebastian Stich, and Martin Jaggi.
Er-
ror feedback ﬁxes SignSGD and other gradient compression schemes. In International
Conference on Machine Learning, volume 97 of PMLR, pp. 3252–3261, 2019.
URL
https://proceedings.mlr.press/v97/karimireddy19a.html.
Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haﬀner. Gradient-based learning
applied to document recognition. Proceedings of the IEEE, 86(11):2278–2324, 1998. URL
https://bottou.org/papers/lecun-98h.
Xinhao Luo, Man Yao, Yuhong Chou, Bo Xu, and Guoqi Li. Integer-valued training and
spike-driven inference spiking neural network for high-performance and energy-eﬃcient
object detection.
In European Conference on Computer Vision, 2024.
URL https:
//arxiv.org/abs/2407.20708. arXiv:2407.20708.
Alberto Pirillo, Luca Colombo, and Manuel Roveri. NITRO-D: Native integer-only training
of deep convolutional neural networks. In European Conference on Artiﬁcial Intelligence,
2025. doi: 10.3233/FAIA250855. URL https://arxiv.org/abs/2407.11698v3. Author
version: arXiv:2407.11698v3.
Sebastian U. Stich, Jean-Baptiste Cordonnier, and Martin Jaggi.
Sparsiﬁed SGD with
memory. In Advances in Neural Information Processing Systems, 2018. URL https:
//arxiv.org/abs/1809.07599.
10

## Page 11

Under review as a conference paper at ICLR 2027
Gina G. Turrigiano, Kenneth R. Leslie, Niraj S. Desai, Lana C. Rutherford, and Sacha B.
Nelson. Activity-dependent scaling of quantal amplitude in neocortical neurons. Nature,
391:892–896, 1998. doi: 10.1038/36103.
Zhaoxian Wu, Quan Xiao, Tayfun Gokmen, Omobayode Fagbohungbe, and Tianyi
Chen.
Analog in-memory training on general non-ideal resistive elements:
The im-
pact of response functions, 2026.
URL https://arxiv.org/abs/2502.06309v5.
arXiv:2502.06309v5; ﬁrst posted 2025.
Timo C. Wunderlich and Christian Pehle. Event-based backpropagation can compute exact
gradients for spiking neural networks. Scientiﬁc Reports, 2021. doi: 10.1038/s41598-021
-91786-z. URL https://arxiv.org/abs/2009.08378v3.
Han Xiao, Kashif Rasul, and Roland Vollgraf. Fashion-MNIST: a novel image dataset for
benchmarking machine learning algorithms, 2017. URL https://arxiv.org/abs/1708
.07747. arXiv:1708.07747.
Zhanglu Yan, Zhenyu Bai, Kaiwen Tang, and Weng-Fai Wong. Reconsidering the energy
eﬃciency of spiking neural networks inference from analytical perspectives, 2026. URL
https://arxiv.org/abs/2409.08290v6. arXiv:2409.08290v6.
AI usage statement
Generative AI tools and coding agents assisted implementation, experimental design, litera-
ture retrieval, mathematical analysis, record checking, interpretation, drafting, translation,
typesetting and ﬁgure-generation code. They also executed authorized experiment scripts
and helped recompute statistics from saved outputs. Reported empirical measurements de-
rive from recorded program outputs and datasets; historical raw measurements were not
edited during this manuscript revision. AI assistance is not independent scientiﬁc valida-
tion. The authors are responsible for reviewing the code, evidence, claims and citations and
for the submitted content; no AI tool is credited as an author.
Reproducibility statement
The algorithm is fully deﬁned by (1)–(4) together with the gate, the dropping rule, the
commit order and the resumption rule; Appendices A–B give the proofs, counterexamples,
encodings, splits and arithmetic conditions.
Fixed protocols, source snapshots, per-cell
records, checkpoint hashes and the audit entries are listed in Appendix D. Synthetic CPU
checks cover the invariants, the bound dropping, the budget preﬁx, the resumption seman-
tics and the arithmetic guards. The primary image comparison uses ﬁve seeds with a shared
split per seed, a single ﬁxed test endpoint and one test evaluation per cell; the event sup-
plement and the nearest-neighbour panel follow their own frozen protocols and are reported
separately.
The accompanying release supplies route-B source, synthetic checks, summary records and
calibration evidence. It supports three speciﬁc claims about the artefact: the algorithm is
speciﬁed by the paper together with the released core, every reported number is traceable to
a per-cell record and a checkpoint hash, and the synthetic CPU checks run without special
inputs. It excludes datasets, checkpoints and saved predictions, so an external reader can-
not reproduce the published accuracies from data preparation onwards, and its README
discloses a portable-loader hash mismatch with the historical training gate.
Ethics statement
This work studies constrained learning on public benchmark datasets (MNIST, Fashion-
MNIST, CIFAR-10 and DVS128 Gesture). No new human-participant data were collected
and no model was deployed. DVS128 Gesture contains recordings of human gestures; its
use here is limited to the published benchmark protocol. The principal interpretive risk
11

## Page 12

Under review as a conference paper at ICLR 2027
is over-generalizing small or protocol-dependent diﬀerences. The budget J is algorithmic
accounting, not a measurement of energy, latency or hardware cost.
A
Proofs and Counterexamples
A.1
Feasibility
The initial state satisﬁes integrality, the zero row sum and the bound. For any legal pair
(p, n) with p ̸= n, the action ep −en is integer and its components sum to zero. Both
new values are checked to be inside the bound before the commit, so the bound still holds
afterwards; induction over committed pairs gives the parameter invariants. Since the ﬁrst
k and the last k positions do not overlap when 2k ≤d, and each endpoint appears once in
the list, each coordinate of a row takes part in at most one pair per batch. Dropping pairs
or committing a preﬁx does not break this property. Every pair adds 2 to J, and a pair
is committed only when J + 2 ≤B, so the budget invariant holds. Resumption continues
along the same list cursor and cannot repeat a committed pair or incorporate U again.
The state here is the API state after a complete pair commit. The proof does not address
the transient hardware state between two physical writes and does not assume that they
are atomic on arbitrary storage. If few rows are active, no legal action exists, or the epoch
limit is reached, J can be strictly smaller than the budget; this does not violate the upper
bound.
A.2
Ranking optimality and the Euclidean reading
Any feasible δ has the same number m of +1 and −1 entries with m ≤k. For a given m,
exchanging endpoints lets the positive endpoints take the m largest entries and the negative
endpoints the m smallest, which yields
F(m) =
m
X
ℓ=1
gπℓ−
d
X
ℓ=d−m+1
gπℓ.
When m < k ≤d/2, F(m + 1) −F(m) = gπm+1 −gπd−m ≥0. The maximum is therefore
attained at m = k, and the complete endpoint set of (3) realises it. The stable tie rule selects
one of the solutions. If exactly k pairs are executed, ∥δ∥2
2 = 2k, so minimising ∥g −δ∥2
2 is
equivalent to maximising the inner product. With at most k pairs that norm is not constant;
for example, a non-zero constant V gives g = U = 0, where the zero action is the nearest
point while k forced pairs still attain the linear objective. The two readings must not be
conﬂated.
A.3
Two execution conditions that break optimality
Use one-based indices and let g = (10, 9, 8, 3, 2, 1), d = 6 and k = 2. The frozen pairs are
(1, 5) and (2, 6), and each has linear gain 8.
Bound-induced dropping. Let Bw = 1 and W = (0, 0, 1, 0, −1, 0), whose row sum is
zero. The negative endpoint of pair (1, 5) would leave the bound, so it is dropped and only
(2, 6) with gain 8 remains. Pair (1, 6) is legal with gain 9. Over the action set that allows
at most two pairs and respects this bound, the frozen dropping result is not optimal.
Budget preﬁx. If the bound blocks nothing but only one pair of budget remains in the
whole run, the executor keeps the ﬁrst pair (1, 5) with gain 8, whereas (1, 6) would give 9.
A preﬁx of the original list is therefore not the same as re-solving for the reduced quota.
These counterexamples do not weaken the integrality, row-sum and budget guarantees; they
delimit the linear optimality statement.
A.4
Memory identity
When a batch starts, D and the CUM/H2 memory receive the same U of that trajectory
while W is unchanged. Each committed action δ adds δ to W, and only the H2 memory
12

## Page 13

Under review as a conference paper at ICLR 2027
subtracts δ. By induction from D = M = W = W0 = 0, every complete commit state
satisﬁes (6). Saving and pausing do not change these quantities, and resumption does not
add U again, so partially committed states also satisfy it. In two free runs, D is determined
by diﬀerent votes produced by diﬀerent weights, so the identity can only be used trajectory
by trajectory.
B
Encoding, Data and Implementation Details
B.1
Image features and splits
Image greyscale values are integers v ∈{0, . . . , 255} with T = 1024 and 256 quantisation
levels, and brighter pixels ﬁre earlier. For v > 0, let the segment index be h = 255 −v and
take the midpoint of the integer interval [4h, 4h+3] rounded down, that is x = 4(255−v)+1;
v = 0 produces no spike and uses the silent sentinel 1024. Each image is ﬂattened to 784
int32 dimensions without a hidden layer, dataset mean or per-line centring. This is the ﬁxed
quantized_latency_first encoding, not a per-pixel spike count or event count.
The inherited cache excludes the 1000 samples that a historical loader with seed 1701 held
out from the original training set, which gives a pool of 59000 samples. A new seed uses the
ﬁrst 5900 indices of a CPU randperm for validation and the remaining 53100 for training;
another generator with the same seed produces a fresh training permutation each epoch.
The three methods share the split and the order rule within a seed but stop where each
reaches its own J, so the actual preﬁx length diﬀers. Twenty epochs are a training cap rather
than a ﬁxed number of epochs for every method. The 90 validation checkpoints record a
budget curve only and were not used to select the test endpoint.
B.2
Event features and ridge
The training archive contains 98 raw recordings and the test archive 24, and all labelled
rows of the 122 recordings were converted into 1176 training and 288 test segments. Subject
identiﬁers 1–23 are used for training and 24–29 for testing; class 11 (other) is retained, and
so are the duplicated labelled segments of class 8. The test set contains 48 segments of class
8 and 24 of each of the other ten classes, and no segment was removed or rebalanced.
For an annotation start t0 we consider only events in the window [t0, min(tend, t0 + 106))
microseconds. A coordinate (u, v, p) maps to (⌊u/4⌋, ⌊v/4⌋, p). For each channel we take the
smallest actual timestamp tmin and encode ⌊1024(tmin −t0)/106⌋; a channel without events
is set to 1024. Taking the smallest timestamp rather than the ﬁle order avoids the eﬀect of
local timestamp inversions on the ﬁrst-event deﬁnition. Polarity is a separate channel, and
event counts or later event times are not added to the features.
For the ridge reference, training features are Φi = (xi −¯xi1)/1024, the target Y is one-
hot, and the solution is α = (ΦΦ⊤+ I)−1Y with W = (Φ⊤α)⊤, after which every row is
centred. The value λ = 1 is ﬁxed, the bias is zero, and no validation tuning is performed;
with raw inputs at prediction time, a global positive factor and a zero row sum leave the
argmax unchanged. Its row-sum check uses a ﬂoating-point tolerance rather than exact
integer conservation.
B.3
Arithmetic, checkpoints and resource accounting
The reference core refuses to execute when an int64 demand or memory accumulation cannot
be certiﬁed safe, which prevents silent overﬂow.
A suﬃcient condition for exact ﬂoat64
dot products is that the inputs and weights are exactly representable integers and that
d max |x| max |W| ≤253.
With max |x| = 1024 and Bw = 109, the upper bounds are
8.02816 × 1014 for the images and 2.097152 × 1015 for the events, both below 253. This is a
conditional certiﬁcation for the present arithmetic conﬁguration and does not generalise to
arbitrary d, Bw or run length.
Saved state includes W, memory, J, the pending pairs and cursor, the data permutation
and the random number state. If a budget point falls inside a batch, samples_seen already
13

## Page 14

Under review as a conference paper at ICLR 2027
Table 3: Image test accuracy at the ﬁxed endpoint J = 12,748,800, mean ± sample SD over
ﬁve seeds (%), which is the sample standard deviation across seeds rather than a standard
error.
Method
MNIST
Fashion-MNIST
A
88.112 ± 0.474
76.232 ± 1.590
CUM
88.454 ± 0.379
79.298 ± 0.440
H2
88.876 ± 0.546
78.102 ± 0.954
counts every sample that formed the votes of that batch even when part of the actions are
not yet committed. Resumption ﬁrst consumes the pending actions and does not reread
that batch. Source snapshots, protocols and checkpoint hashes make the algorithm identity
of each reported number traceable.
Run records come from a single NVIDIA GeForce RTX 4050 Laptop GPU with a CPU
pairing core, in WSL with Python 3.8.5 and PyTorch 2.4.1+cu121. The complete image
training, validation and test window was 729.155 s; the event v1 stopping window was 2.892
s and the v2 window 5.989 s; the random-pairing control used one window of 198.949 s.
These windows include diﬀerent preparation and saving boundaries, and the event windows
include exact reuse, so they cannot be combined into cross-task or cross-entry speed ratios.
No hardware energy was measured.
B.4
Update rules of the same-feature neighbours
The ﬂoating-point linear reference parameterises a zero row sum as Wc = Pc −mean(Pc)1
with P starting at zero, uses SGD with learning rate 0.001, and minimises a batch-mean
multiclass hinge max(0, 1 + maxc̸=y sc −sy).
The multiclass perceptron reference starts
from zero W, forms the same class-discriminative votes, and applies Wc ←Wc + Vc directly
on active rows without the unit-pairing or row-centring executor. Both use batch size 128
and the best validation within 20 epochs, and no additional tuning was performed for this
manuscript. They keep the comparable input, architecture and decision rule while relaxing
diﬀerent execution restrictions, so we use them for positioning rather than for a single-factor
ablation.
C
Raw Values, Statistics and Cost
Table 5 lists the per-seed image endpoints, Table 6 the image cost ﬁelds, Table 7 the per-seed
event values, Table 8 the per-seed nearest-neighbour validation values, Table 9 the capacity
audit, Table 10 the existing validation curve and Table 11 the per-seed random-pairing
results.
C.1
Memory variants in the fixed-budget comparison
Table 3 reports the ﬁxed-endpoint test accuracies. The memory rules have a higher mean
than A on both tasks.
CUM−A is positive in all ten task–seed pairs, and the average
diﬀerence is larger on Fashion-MNIST. Directional agreement across seeds or a higher mean
does not replace the pre-speciﬁed joint uncertainty analysis.
Figure 2 shows all six contrasts
in full. All four simultaneous intervals for the memory-versus-A contrasts contain zero, so
the primary test does not conﬁrm a signiﬁcant improvement. H2−CUM is +0.422 pp on
MNIST and −1.196 pp on Fashion-MNIST, which is also inconsistent in direction. Both
intervals extend above +0.5 pp and neither lies inside [−0.5, +0.5] pp, so the results neither
exclude an extra beneﬁt of that size nor demonstrate equivalence. We therefore keep the
independent accuracy eﬀect of execution subtraction as an open question.
14

## Page 15

Under review as a conference paper at ICLR 2027
Table 4: All six pre-speciﬁed paired diﬀerences, in percentage points. Each entry uses a
99.1667% paired t interval with a Bonferroni correction over six contrasts; under the paired
t model the family covers at least 95%.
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
Figure 2: The four memory-versus-A simultaneous intervals all contain zero, and H2−CUM
points in opposite directions on the two tasks. Grey dots are per-seed diﬀerences, blue dots
with error bars are the means and the Bonferroni simultaneous intervals of Table 4, the solid
line is zero, and the dashed line is the pre-set +0.5 pp reference for a feedback beneﬁt. The
dashed line is not a signiﬁcance boundary; all six contrasts are shown in full.
C.2
Per-seed image endpoints
Every cell has denominator 10000 and no tied maximum on the test set. With the paired
diﬀerence ds computed per task and seed, the six primary intervals are
¯d ± t4, 1−0.05/(2×6)
sd
√
5.
This is the pre-speciﬁed paired t interval; the small number of seeds, the historical use of
the test set and the across-seed change of the split limit its interpretation and it is not a
distribution-free guarantee. All six contrasts are reported in full, and no uncorrected interval
replaces the primary decision.
C.3
Image cost fields
The recorded time starts after the cell state is initialised or restored and accumulates until
the save, so it contains training, any validation already performed, earlier checks and saving
overhead, and excludes feature preparation and the later centralised test. It is not pure
kernel time. All three image methods ﬁnish at J = 12748800, and the per-seed cost ﬁelds
remain in each cell’s result.json.
C.4
Per-seed event values and execution volume
Each row has denominator 288, and the single ridge ﬁt is 92/288. The three intervals use
¯d±t2,0.975sd/
√
3 and describe variation across order seeds only, with no inference about the
six test subjects. All three arms end at J = 168960.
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
Table 6: Image cost ﬁelds, ﬁve-seed means. Sample traversals may repeat samples, and vote
batches are vote_calls rather than weight writes.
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
C.5
Per-seed best validation values of the same-feature references
All entries are best validation percentages without test values, and this three-seed set is
not pooled with the ﬁve-seed set of Appendix C.2 for diﬀerences or intervals. The reference
comparison keeps its original 20-epoch protocol without a new parameter search.
C.6
Capacity audit of the saved endpoints
Every state has exactly zero row sums. The per-batch unit-step bound and the recorded
batch counts certify that Bw = 109 is inactive in these original runs. The separate smaller-
bound experiments are reported in Appendix E.3.
C.7
Existing validation budget curve
All 90 points were recomputed from the saved prediction tensors and their labels and agreed
with the recorded values. The CUM−A mean is +1.495, +1.451 and +0.451 pp on MNIST
and +3.580, +2.892 and +2.515 pp on Fashion-MNIST, while H2−CUM is −0.410, −0.146
and +0.512 pp on MNIST against +1.315, +0.397 and −1.169 pp on Fashion-MNIST. These
are descriptive readings of an existing curve with no retrospective signiﬁcance test, and they
do not reselect the primary endpoint.
C.8
Random-pairing control per seed
D
Traceable Reproduction Entries
Algorithm: core deﬁnition and proofs, reference implementation and pairing implemen-
tation are archived with the project records under docs/budget_tracking_v1/ and
snn_cuda/snn_cuda/. Images: the ﬁxed protocol and the per-cell records of the equal-
J comparison.
Events: the revised protocol, the per-cell records of the v2 run and the
stopping record of the original budget. Mechanism: the shared-vote summary. Neighbours:
the per-cell records of the same-feature panel. The random-pairing control adds a frozen
protocol, an approval record, a ledger, per-cell results, a summary and an independent ar-
16

## Page 17

Under review as a conference paper at ICLR 2027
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
tifact audit. The audit veriﬁed ten training cells, thirty validation records, ten test records
and ten reference endpoints against saved prediction tensors and hashes, and reported no
problems.
E
Route-B Confirmation Experiments
This appendix reports follow-up experiments added after the ﬁrst draft.
Complete-pair
commitment and budget accounting are shared, but selectors and memory diﬀer as speciﬁed
below.
The ﬁnal ledgers contain 144 completed training cells and windows summing to
2882 seconds on one RTX 4050. These are not totals over every attempt: E5 has at least
eight earlier attempts, including a recorded 31.179-second ﬁrst window; the second early
window is not recoverable from the retained summary. Thus the records establish at least
152 attempts, not a complete total GPU window.
Earlier E5 protocol/ledger ﬁles were
replaced when the endpoint changed; the retained adjustment records disclose this history
(Appendix E.6).
E.1
Temperature selection with cumulative memory
The implemented TAU rule accumulates U without subtracting executed actions, so its
signal is cumulative demand.
It draws positive endpoints by Gumbel-top-k on logits
g/(τ max |g| + 10−12) and negative endpoints from the remaining coordinates using negated
logits. It is not a one-factor interpolation from memoryless A to RAND. For a ﬁxed signal
without relevant ties, small temperature approaches the ranked endpoint sets; ties, pairing
order, blocked pairs and budget preﬁxes preclude a general trajectory-equivalence claim.
Settings: two image tasks, seeds 101/211/307, J = 12,748,800, Bw = 109; 30 cells reach
the budget.
Within TAU, mean MNIST accuracy changes from 88.03% at τ = 0.01 to
86.53% at τ = 10 and 38.31% at τ = 100; Fashion-MNIST changes from 79.21% to 77.68%
and 44.73%. These are descriptive responses of this cumulative-memory selector. Proxim-
ity of the small-temperature mean to A’s historical mean does not verify method identity;
temperature ratios are not measured ratios of selection randomness.
17

## Page 18

Under review as a conference paper at ICLR 2027
Table 9: Capacity audit over all saved endpoints. “At bound” counts coordinates whose
absolute value equals Bw = 109, and “max batches” is the largest number of started batches
recorded at any endpoint of that task.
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
Table 10: Existing validation curve, recomputed from saved predictions and labels without
new model evaluations. Five-seed mean ± sample SD (%), at the three ﬁxed budget points.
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
E.2
A harder task reverses the memory ranking
CIFAR-10 is converted with the same encoder as the image tasks: RGB, Rec.601 grey scale,
256 levels and a ﬁrst-spike latency per pixel, giving d = 1024. The 50,000 training images
form the pool; each seed holds out 5,000 for validation and trains on the rest; the test set
is 10,000. Seeds 101/211/307; J ∈{3.19, 6.37, 12.75} million with the largest point as the
test endpoint; 12 cells, all reaching the budget. A exceeds the speciﬁed RAND control by
about 6.6 pp in mean accuracy, while A exceeds CUM and H2 by about 1.2 and 0.9 pp.
This reverses the mean memory ranking observed on the two simpler image tasks. Absolute
accuracy is low; this experiment does not isolate whether representation, classiﬁer capacity
or learning dynamics account for that level.
E.3
When the weight bound actually binds
Here J = 320,000 and Bw ∈{16, 64, 256}; three arms, two tasks and three seeds give 54
completed cells. Table 14 reports all 18 task–bound–method conﬁgurations. Accuracy and
drop fractions summarize the three seeds; max |W| is the maximum across them. All 54 cells
reach the budget with zero row sums. Binding occurs at 16 and in some conﬁgurations at
64; none occurs at 256. H2−CUM means at bounds 16/64/256 are −0.047/−0.963/+0.760
pp on MNIST and −1.133/ + 0.467/ + 0.043 pp on Fashion-MNIST. The preregistered
expectation of greater beneﬁt from subtraction under binding bounds is not supported. At
MNIST bound 64, all three diﬀerences are negative (−0.99, −1.00, −0.90 pp); it would be
inaccurate to describe every conﬁguration as showing an unresolved sign. No retrospective
test replaces the registered comparison.
E.4
Five fresh seeds
Seeds 607/709/811/907/1009 were not used in any earlier protocol.
Settings match the
equal-J comparison; 30 cells, all reaching J = 12,748,800; Bw = 109.
The descriptive
CUM−A intervals exclude zero on both tasks; the original multiplicity-adjusted intervals
remain the primary results. The new H2−CUM intervals include zero, as do those from the
original image comparison and the event supplement. These repeated comparisons are not
three independent new datasets and do not establish equivalence.
18

## Page 19

Under review as a conference paper at ICLR 2027
Table 11: Per-seed random-pairing control results at the ﬁxed endpoint J = 12,748,800.
Task
Seed
A (%)
RAND (%)
Diﬀerence (pp)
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
Table 12: Cumulative-memory TAU: test accuracy (%), three-seed mean ± sample SD. All
ﬁve columns are temperatures; no A endpoint is included.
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
E.5
Less restricted H1: an unpaired reference
The historical H1 arm relaxes the unit-amplitude and support limits; it uses diﬀerent seeds
and a diﬀerent protocol, so the comparison is a capability reference rather than a paired
test. Its artifacts are read only. H1 retains integer weights and zero row sums while relaxing
the unit-amplitude and support restrictions. Its higher accuracy locates the current rules
relative to a nearby alternative. Diﬀerences of about 2.9 and 6.6 pp cannot be attributed
to a single restriction, treated as its causal price, or used as an upper bound.
E.6
Reachability ceiling of the budget axis
E5 initially requested J = 25,497,600. With 53100 samples, batch size 128, 20 epochs and
at most 1280 pairs per batch, its theoretical ceiling is 20⌈53100/128⌉2560 = 21,248,000.
The ﬁrst A cell stopped at 19,675,904; that realized value is not a universal ceiling.
A
second attempt targeted 19,123,200: six A cells completed and one CUM cell stopped at
18,964,736. The ﬁnal endpoint was reduced to 16,000,000, where all 18 cells completed.
These reachability-informed revisions make the ﬁnal curve descriptive, not conﬁrmation
of the original endpoint. The ﬁnal means keep a positive memory-minus-A diﬀerence at
the four recorded budgets; the decreases from 12.75 to 16.00 million are 0.25/0.80 pp for
CUM/H2 on MNIST and 0.86/0.58 pp on Fashion-MNIST. Three seeds and four budget
points do not establish saturation.
This scientiﬁc revision performs no new training or model evaluation. Final-run counts and
windows above must be read alongside the retained early-attempt summaries rather than
as complete historical resource totals.
F
Same-feature best-validation panel
The panel uses the same features, the same split within a seed, the unique-maximum decision
rule and a single layer with 7840 parameters for all ﬁve methods, over seeds 2026, 1 and 2.
The metric is the best validation accuracy within 20 epochs, with 20 validation evaluations
and zero test evaluations per cell.
19

## Page 20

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
Table 14: Weight-bound grid, all conﬁgurations. Drop is the fraction of proposed pairs
removed at the bound. Bw = 256 produces no dropping.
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
G
Real-event supplement: DVS128 Gesture
DVS128 Gesture (Amir et al., 2017) uses the oﬃcial subject-disjoint split: 1176 labelled
segments from 23 training subjects and 288 segments from 6 test subjects. For each segment
we keep only events within one second of the start and not beyond the annotated end; the
128 × 128 space is pooled to 32 × 32 with both polarities, and the integer latency of the ﬁrst
event in each channel forms a 2048-dimensional input. The representation comes from real
events but does not retain later spikes of the same channel.
The budget was revised once, transparently. With the original endpoint J = 337920, A
with seed 101 reached the endpoint while CUM with seed 101 reached only J = 302080
after 20 epochs and the queue stopped at that gate; no event validation or test accuracy
was evaluated at that time. Based on training reachability the endpoint was then set to
J = 168960, the two corresponding saved states were reused exactly, and the remaining
seven cells were trained. The three seeds 101, 211 and 307 change only the training order,
with no validation-based selection. One ridge ﬁt with ﬁxed λ = 1 was added, and ten test
evaluations were run after all models were frozen. The revision and the reuse mean that this
set of results is a descriptive supplement rather than a conﬁrmation of the original budget
protocol.
Table 18 reports the endpoint accuracies and Figure 3 the per-seed values. Both
memory rules have a higher mean than A, and the three per-seed H2−CUM diﬀerences are
all positive with an average of +1.042 pp. All three intervals cross zero, so this small sample
supports neither a signiﬁcant improvement nor an equivalence verdict.
The observation
supplements the runnability and mechanism comparison on a real event input, and it does
not change the conclusion that the extra beneﬁt remains uncertain on the image tasks.
The ridge reference uses the same input representation; features are centred ﬁrst and every
weight row is centred after the ﬁt, so it is a real-valued row-zero-sum reference in the ﬂoating-
point sense. It has no integer unit modiﬁcations and no matched historical write cost, and
it uses a single ﬁxed λ = 1 ﬁt without tuning, so its 92/288 result does not represent the
best linear model for this representation. The overall accuracy also indicates that this ﬁrst-
20

## Page 21

Under review as a conference paper at ICLR 2027
Table 15: Fresh seeds: paired test-accuracy diﬀerences (pp) with descriptive 95% paired t
intervals. These intervals are not the pre-registered Bonferroni family.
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
Table 16: Historical H1 reference and ﬁxed-budget A (mean ± sample SD). Seeds, epoch
protocols and execution restrictions diﬀer; this is not a paired estimate of constraint cost.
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
event linear system does not yet demonstrate an advantage on complex gesture temporal
modelling.
H
Calibrated Extensions and Execution Diagnostics
These historical analyses concern named extensions, not a redeﬁnition of A/CUM/H2. They
use validation or ﬁxed external vote streams and are kept separate from the primary ﬁxed-J
test comparison. This manuscript revision reuses their saved results without new training,
vote generation or model evaluation.
H.1
Definition and signal geometry
For a nonzero zero-sum row U, deﬁne D = max(k∥U∥∞, ∥U∥1/2) and z∗= kU/D; set
z∗= 0 at U = 0. Then 1⊤z∗= 0, ∥z∗∥∞≤1 and ∥z∗∥1 ≤2k. With Q = 216, balanced
largest-remainder rounding produces integer q with zero sum, ∥q∥∞≤Q, ∥q∥1 ≤2kQ
and coordinate error |qj/Q −z∗
j | < 1/Q. The positive and negative sides share the same
rounded total; remainder ties use ascending coordinate index. S-CUM accumulates q; S-H2
additionally subtracts Q∆W for actual committed updates. Both retain the original active-
row gate and paired unit executor. Consequently S-H2 tracks the transformed demand, not
the original U.
The continuous map preserves each nonzero row’s direction. Nevertheless, class-speciﬁc fac-
tors αc = k/Dc change the proposed margin increment from (Uy−Uc)⊤x to (αyUy−αcUc)⊤x,
which can have the opposite sign. On 12 saved Fashion-MNIST states (1536 sample occur-
rences and 13824 class-pair comparisons), 461 of 7108 positive increments turn negative and
662 of 6660 negative increments turn positive; continuous-to-ﬁxed-point rounding causes
zero further sign changes. These are changes to proposed increments, not observed misclas-
siﬁcation counts or evidence that either scaling is preferable.
Temporal accumulation also changes:
for u = (1, 1, −1, −1) and k = 1, the demands
100u, −u, −u sum to 98u but their continuous calibrations sum to −u/2. On one exter-
nal Fashion-MNIST sequence generated by A from zero over 32 batches, the cumulative
raw-versus-calibrated cosine is 0.5401 after subtracting the vector common to all class rows.
This class-common component cannot aﬀect score diﬀerences. The sequence is repeatedly
analyzed exploratory material, not independent conﬁrmation of a closed-loop mechanism.
21

## Page 22

Under review as a conference paper at ICLR 2027
Table 17: Same-feature nearest neighbours: three-seed mean of the best validation accuracy
within 20 epochs (%). These are validation rather than test results, and the panel is not
matched on historical modiﬁcation counts.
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
Table 18: Event test accuracy at the ﬁxed endpoint J = 168,960 (%). A/CUM/H2 are three-
seed means ± sample SD; the ridge entry is a single real-valued row-zero-sum ﬁt without
an equal-J constraint and without a cross-seed SD.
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
H.2
Tracking versus classification
Let S = P q/Q include demands incorporated so far and E = S−W. For a ﬁxed comparison
class c,
(Wy −Wc)⊤x = (Sy −Sc)⊤x −(Ey −Ec)⊤x.
This is an exact state decomposition.
The historical target S depends on the training
trajectory and is not an independent teacher or an accuracy upper bound. Earlier diagnostics
of four Fashion-MNIST endpoint states found only 0.136–0.373 pp higher validation accuracy
for S than for W; even the worst conﬁguration’s S remained 2.254 pp below its H2 reference.
This ﬁxed-state comparison does not identify what would happen under a diﬀerent complete
training trajectory.
For the constant calibrated demand z = (1, 1, −1, −1)/2, k = 1, zero initialization, stable
index ties and no blocking, S-CUM repeatedly selects endpoints 0 and 3 and has tracking
error ∥nz −Wn∥2 = n. S-H2 alternates endpoint sets (0, 3) and (1, 2), with error 1 at odd
steps and 0 at even steps. The example uses ties explicitly; it is not a classiﬁcation result.
Table 20 gives the separate ﬁxed-stream measurement. The closed-loop conﬁrmation is a
diﬀerent comparison: H2, S-CUM and S-H2 use seeds 17/29/43, J = 3187200, and the two
image tasks, giving 18 runs and 54 validation checkpoints. Test accuracy was not evaluated.
Seeds change both split and order.
Table 21 reports every task and arm.
On Fashion-
MNIST, S-H2 minus H2 is negative on all three seeds (mean −2.2429 pp), as is S-H2 minus
S-CUM (mean −2.5819 pp). The predeﬁned main and feedback improvement gates both
fail. These gates are resource decisions, not signiﬁcance tests; the negative conﬁrmation is
not pooled with positive development runs.
H.3
Demand scale and fixed quota
A ﬁxed shared-scale diagnostic uses the ﬁrst eight batches to select Dref and the remaining
24 batches with Dt = max(Dref, maxc Dtc). No suﬃx batch exceeds the reference. Thus
the continuous demand preserves cumulative direction by construction; its rounded class-
centered cosine is 0.9999999965. Mean demand L1 is 11.5103% of row capacity, but the
ﬁxed-k executor still spends J = 61440, 8.69 times the demand’s cumulative L1 path length.
This denominator is not a proven minimum required write count.
For one legal pair with residual-coordinate gap g, the exact change of integer residual squared
norm is 2Q(Q −g). Under the ﬁxed shared-scale stream, 49.87% of pairs do not reduce this
norm, and 88.97% of unit actions reverse the preceding action at the same coordinate.
22

## Page 23

Under review as a conference paper at ICLR 2027
Table 19: Event paired diﬀerences with descriptive 95% paired t intervals (pp). The inter-
vals are not multiplicity-adjusted and reﬂect variation across three order seeds rather than
uncertainty over the subject population.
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
Figure 3: Both memory rules lie above A on the real event endpoint, while all three intervals
cross zero. The panels show per-seed test accuracy for the three integer rules with a mean
line for each method; the dashed line is the single ridge result of 31.944%. No interval error
bars are drawn here, and the statistical intervals are given in Table 19.
High reversal alone does not imply harm to classiﬁcation. In a same-state comparison over
240 row states, switching from residual-ranked to current-demand-ranked coordinates at
matched pair counts increases mean demand projection per pair from 0.0074 to 0.1144 but
changes mean tracking gain per pair from +5.696 × 109 to −7.160 × 109. The comparison
concerns single actions, not endpoint accuracy.
A separately trained adaptive-quota rule on the row-normalized S-H2 base retains only
pairs with gap g > Q. Its six-run, three-seed conﬁrmation fails the Fashion-MNIST im-
provement gate (mean adaptive-minus-ﬁxed validation diﬀerence −2.1525 pp at equal J;
MNIST +1.1017 pp). This is not training of the ﬁxed shared-scale diagnostic. It estab-
lishes neither a general impossibility of adaptive quotas nor a causal explanation for the
degradation; it shows why a local tracking criterion is insuﬃcient evidence of classiﬁcation
beneﬁt.
H.4
A sufficient condition for unchanged endpoint sets
For shared external demands, zero initialization and a complete active-row step, let Ct =
P
s≤t Us and W = W H2
t−1. H2 selects from Ct −W. Set ϵ = ∥W∥∞and sort Ct in descending
order. If
min{C(k) −C(k+1), C(d−k) −C(d−k+1)} > 2ϵ,
then subtracting W preserves both endpoint sets: each selected-versus-unselected coordinate
gap decreases by at most 2ϵ. Full unblocked commits therefore have identical net actions.
This elementary suﬃcient condition does not preserve internal pairing order and does not
apply to blocked or preﬁx-truncated commits; failing the condition does not force a change.
Large total memory relative to a small subtraction cannot alone establish action equivalence
when the selection boundary has ties. No claim is made about how frequently this condition
holds in full training.
23

## Page 24

Under review as a conference paper at ICLR 2027
Table 20: Calibrated tracking on ﬁxed external 32-batch vote streams, measured in weight
units. Each rule commits 40832 pairs per task (J = 81664). The ratio compares terminal
errors, not accuracy or speed.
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
Table 21: Separate closed-loop calibration conﬁrmation: three-seed mean validation ac-
curacy (%) at a ﬁxed J = 3187200. These are neither the primary test results nor the
trajectories of Table 20.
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
H.5
Evidence provenance and limitations
The source records are the saved calibration-geometry v2 analysis, frozen-sequence replay,
demand/execution analysis, three-seed conﬁrmation, ﬁxed-shared-scale and execution-quota
analyses, corrected same-state replay, and adaptive-quota stage-one summary. These records
and their source hashes accompany the revision supplement. Earlier theory-review prose is
not used as a proof: in particular, bound-induced dropping need not preserve a nearest-
action property, and per-step rounding error does not generally acquire an extra 1/n factor
after averaging. The claims here rest on the explicit identities, examples and separately
identiﬁed observations above, not a classiﬁcation convergence theorem.
24
