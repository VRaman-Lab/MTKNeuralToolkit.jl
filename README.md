# STG fit

**Elouan Simonneau**
November 2026

## Abstract

Conductance-based neuron models are mechanistically interpretable, but fitting them to experimental data is difficult: parameters are degenerate, stiff, and span many timescales. We fit the ion-channel conductances of the pyloric circuit of the crab *Cancer borealis* stomatogastric ganglion (AB, PY, LP) from voltage traces, assuming known channel kinetics and synaptic currents. Our method combines multiple shooting with an annealed observer current, a stage schedule that varies shoot length and loss weights, and alternating freezing certain fit parameters. Via such a staging procedure, we succeed in fitting via forward-mode BFGS. We compare two procedures: a joint fit of the whole network, and a fit in which neurons are first optimised independently from the recorded presynaptic voltages and then jointly. Because intracellular calcium is not experimentally observable, in one experiment we initialise calcium from an amplitude-perturbed prior (50–150% of the true trajectory), considering it as an educated prior. In such a manner, canonical bursting is retrieved in 4/6 seeds. Our results concern parameter recovery within a correct model structure, and rely on voltage recordings from all neurons and on a calcium prior that is informative. The fits are carried out in MTKNeuralToolkit, a new framework for conductance-based modeling.

## 1. Introduction

Conductance-based models describe neurons through the ion channels that shape their voltage. They can be considered highly biologically plausible, in the sense that they mechanistically replicate many behaviors from biological neurons while abstracting comparatively few. In the context of the stomatogastric ganglion (STG), the primary difficulties are that the problem is badly posed, and that fitting spiking dynamics to voltage traces is challenging. Dynamics are stiff, with gating timescales ranging from milliseconds to hundreds of milliseconds. Voltage is a sensitive function of the conductances, with spikes appearing or vanishing across narrow parameter ranges. [prinz2004], [marder2006], [deistler2022], [alonso2019].

The STG's three-neuron network (AB, PY, LP) generates an endogenous stable triphasic rhythm from disparate underlying conductances. Recovering conductances from the activity it produces tests a fitting method on a problem where the target behaviour is a coordinated, multi-timescale pattern rather than a single spike train. Furthermore, it isn't sensible to inject (experimentally or in simulation) alternative currents, then study and fit to the resulting voltage traces, which would increase the search space.

Established approaches treat fitting as global search, using evolutionary algorithms or database sampling over many simulated models [prinz2003, druckmann2007]. These become expensive with higher parameter counts [deistler2025] and do not exploit gradient information. Gradient-based fitting has become practical with differentiable simulators [deistler2025], but long simulations of spiking systems remain hard to differentiate through. Small errors in timing accumulate, and mean squared error is uninformative once spikes have drifted out of alignment.

![Phase drift when fitting a model, highlighting the need for an alternative loss method to MSE](figures/continuous_8_ab.png)

*Figure 1: Phase drift when fitting a model, highlighting the need for an alternative loss method to MSE.*

Two ideas from state estimation address this. Multiple shooting divides a trajectory into short segments that are optimised jointly [bock1984], and observer-based methods (prediction error method, or teacher forcing) guide the model toward the data while it learns [abarbanel2009, burghi2025a, burghi2025b]. This paper combines these ideas into a staged procedure. Multiple shooting is used with an observer whose gain is annealed to zero, and the shoot length and loss weights are scheduled so that conductances acting on different timescales are each fitted in a stage where they are identifiable. We apply it to the STG network, where canonical bursting is recovered from poor starting parameters, given ground truth synaptic conductances and perturbed ground truth intra-neuron calcium concentrations. Ground truth here being considered as those found by Prinz et al. 2004 [prinz2004]
We also report the failure mode that remains: when calcium initial conditions must be fitted, multiple shooting reaches a near-perfect loss while the continuous run is poor; furthermore, fitting these calcium initial conditions [ARE VERY BAD BECAUSE THESE CA U0S DEGENERATE BADLY INTO OVERFITTING TO THE POOR INITIAL ION CHANNEL CONDUCTANCES]
Our contribution is a method and a proof of concept. The fits are carried out in MTKNeuralToolkit, a new framework for conductance-based modelling, and demonstrate that complex fits of this kind are feasible there. Its speed and functionality are the subject of a separate paper.

The rest of the paper is organised as follows. Section Methods describes the models, the fitting problem, and the staged procedure. Section Experiments presents experiments on STG models. Section Discussion discusses limitations and identifiability.

## 2. Methods

### 2.1 Models

We study a conductance-based system built in MTKNeuralToolkit: the pyloric circuit of the crab stomatogastric ganglion (STG) as modeled by [prinz2004]. In the STG, the pyloric rhythm is a triphasic motor pattern that drives the filtering of food through the foregut. The model reproduces it with three single-compartment neurons, the anterior burster (AB) and the pyloric (PY) and lateral pyloric (LP) followers, coupled by seven synapses, both cholinergic and glutamatergic. The AB neuron bursts intrinsically, and PY and LP burst in alternation through AB drive and mutual inhibition.

Each neuron has membrane potential $V$ obeying

$$
C\,\dot V = -\sum_{i} \bar g_i\, m_i^{p_i} h_i^{q_i}\,(V - E_i) \;-\; I_{\mathrm{syn}} \;+\; I_{\mathrm{ext}} \;+\; I_{\mathrm{obs}},
$$

where $\bar g_i$ is the maximal conductance of channel $i$ and $E_i$ its reversal potential, and each gating variable $x \in \{m_i, h_i\}$ relaxes as

$$
\dot x = \frac{x_\infty(V) - x}{\tau_x(V)}.
$$

$I_{\mathrm{obs}}$ is the observer current (Section Observer current and gain annealing), zero outside of fitting. The STG neurons have eight in total: fast sodium (Na), transient and slow calcium (CaT, CaS), delayed-rectifier potassium (Kdr), calcium-activated potassium (KCa), A-type potassium (Ka), the hyperpolarisation-activated cation current (H), and leak [alonso2019, Liu1997, prinz2004]. Their time constants span milliseconds (Na, Kdr) to hundreds of milliseconds (CaS, H), which motivates the staging in Section Stage schedule. The STG bursting depends on an additional state per neuron, the intracellular calcium concentration,

$$
\frac{d[\mathrm{Ca}]}{dt} = -\frac{[\mathrm{Ca}]}{\tau_{\mathrm{Ca}}} + \phi\,\frac{I_{\mathrm{Ca}}}{C},
$$

where $\tau_{\mathrm{Ca}}$ is the removal time constant, $\phi$ converts current to concentration change, and $I_{\mathrm{Ca}}$ sums the CaT and CaS currents. Calcium reversal potential is no longer fixed, but follows the Nernst relation with $[\mathrm{Ca}]$, and KCa is gated by calcium in addition to voltage. Here, calcium acts as a second, slow driver that couples the channels to one another.

This coupling matters for fitting. Calcium-influx conductances (CaT, CaS) and calcium-sensitive ones (KCa) depend on each other through $[\mathrm{Ca}]$, so under multiple shooting their effects on the loss are entangled, and the initial calcium value of each shoot becomes a further unknown. We address the first with alternating fits (Section Stage schedule) and examine the second in Section Calcium perturbances.

The STG is also a useful target because it is degenerate: very different conductance sets produce similar rhythms [prinz2004, Liu1997, burghi2025a, burghi2025b]. Behavior recovery is therefore judged on the resulting activity, with canonical parameter recovery being of secondary importance at best, and primarily a question of recovering suitable conductance ratios instead of matching a reference. These ratios are themselves not a good metric, as these conditional relationships are non-linear and non-convex [golowasch2002].

Synaptic currents take the form $I_{\mathrm{syn}} = \sum_k \bar g_k\, s_k\,(V_{\mathrm{post}} - E_k)$, with $s_k$ driven by presynaptic voltage. Gating kinetics, synaptic currents and synaptic strengths are treated as known. Only the maximal conductances $\bar g_i$ of the ion channels are fitted, in $\log \bar g$, which enforces positivity and equalises conductances that differ by orders of magnitude, in a similar idea to [deistler2025].

### 2.2 What does a successful fit consist in? What is "success"?

This subsection seeks to tackle two questions:
-The first, what is a succesful fit? Here I look at how do we determine the extent to which a fit needs to adapt a pre-existing system for it to be considered a full fit. For instance, modeling the STG as in [prinz2004] has hundreds of parameters, ranging from internal ion channel kinetics, calcium pool properties, synapse kinetics, to ion channel conductances. Burghi et al. 2025 [burghi2025a] highlight the risks of intrinsic currents 'absorbing' synaptic currents (and vice versa), ie supplanting their role; which is often a problem leading to poor local minima while fitting, and reduces to what extent the fit can retroactively be considered bio-interpretable, as the degeneracy of the problem means that the fit will often differ more. As such counterproductive towards the objective of finding bio-interpretable dynamics. Here, parameters that can be guessed, or considered to be part of a warm start hypothesis, or otherwise consist in the intrinsics of a building block, or scaffolding, are not assessed. Therefore, we decide to consider fit only the conductances of ion channels for this preliminary work. Prior work [goncalves2020, deistler2025sbi] consider 31 free parameters (24 membrane parameters, the ion channel conductances here, and 7 synapse parameters); we consider only the 24.

### 2.3 On fitting conductance models: spike-time mismatch and the failure of MSE

The default objective for trajectory fitting is the mean squared error (MSE) between simulated and target voltage over the whole simulation window. For spiking neurons this objective is poorly behaved. Two spike trains that appear functionally equivalent can be offset by a small fraction of a spike width, and MSE then penalises them as if they were unrelated. When the spikes do not overlap at all, the squared error of a misplaced spike is roughly the sum of the energies of the target spike and of the model spike, roughly twice the error incurred by a silent model that holds a constant value. A mistimed spike is therefore worse, under MSE, than no spike. Since perfectly aligned spikes are hard to reach from an arbitrary initialisation, the optimiser is pushed toward quiescent solutions that sit near the mean of the target. We observed this failure repeatedly in preliminary fits. Figure in introduction (Figure 1).

Related work fits conductance-based models with teacher forcing over very short shoots and compares smoothed spike trains rather than raw voltage [burghi2025a] [burghi2025b]. We arrived at our procedure independently, starting from a PEM observer alone. This work differs in that the observer is a continuous current in the membrane equation, handled directly by the ODE solver and annealed over stages, rather than a discrete state substitution, and in that shoots are generally longer and the loss remains voltage MSE. MTKNeuralToolkit as a tool functions better with fewer, longer shoots, motivating this decision. The objective was not inherently to compare the two approaches, rather to see if one was possible.

### 2.4 MTKNeuralToolkit

This paper fits in as both a segment of independent research, and a proof of concept of functionality of a new framework for conductance neuron modeling, MTKNeuralToolkit.  ....
MTKNeuralToolkit is a : [INSERT DHRUVA STATEMENT]

### 2.5 Multiple shooting

Fitting a long trajectory in a single pass is both expensive and fragile. Multiple shooting [bock1984, abarbanel2016] instead cuts a run of duration $T$ into $N$ shoots $[t_j, t_{j+1}]$, each simulated from its own initial condition and differentiated independently. Gradients are accumulated shoot by shoot rather than through the whole trajectory, and since shoots are independent they run in parallel, which is what made the longer simulations in this work tractable.

Short shoots bound drift by shoot duration (Section Introduction). Neighbouring shoots overlap by one sample. Gating variables are initialised from the target trajectory. Calcium initial conditions come from an amplitude-perturbed copy of the ground-truth trajectory, perturbed at an order of 50%–150% (Section Calcium perturbances). Continuity across boundaries is encouraged by a penalty on the gap between the end state of one shoot and the start state of the next,

$$
\mathcal{L}_{\mathrm{cont}} = \sum_{j=1}^{N-1} \big\| \phi(s_j;\, t_j \to t_{j+1}) - s_{j+1} \big\|^2,
$$

where $\phi$ is the flow of the model.

### 2.6 Observer current and gain annealing

A model that cannot yet behave reasonably well gives the optimizer little to work with. We therefore start from a guided model: a prediction-error-method (PEM) observer, i.e. teacher forcing, injects into the membrane a current proportional to the voltage error,

$$
I_{\mathrm{obs}}(t) = K\,\big(V^\ast(t) - V(t)\big),
$$

with $V^\ast$ the target voltage and $K$ the gain. This is the continuous-time counterpart of generalized teacher forcing [abarbanel2009, burghi2025b], in which the predicted voltage is replaced at each step by a convex combination $\check v_t = \check v_t^- + \gamma\,(v_t - \check v_t^-)$ of prediction and measurement, $\gamma\in[0,1]$. Under a forward-Euler step of size $\delta$, our current gives such an update with $\gamma \approx \delta K / C$ to first order, so the two parametrisations differ in where the correction enters (a current integrated by the ODE solver, rather than a state substitution) but not in kind. Within this family, $\gamma = 0$ is free-running simulation-error identification and $\gamma = 1$ is plain teacher forcing; annealing $K\to 0$ moves our fit from the second extreme to the first. Following [burghi2025b], the guided model is best read as a nonlinear filter (a Luenberger-type observer) for the membrane voltage, trained jointly with the parameters.

The observer pulls spike timing and subthreshold voltage toward the target, so that the model is aligned before it can reproduce the behaviour unaided. The same current provides a loss signal at no extra cost. The *observer effort*,

$$
\mathcal{L}_{\mathrm{obs}} = \int I_{\mathrm{obs}}(t)^2\,dt,
$$

measures how much help the model needed. One interpretation of the correction term of an observer is as an estimate of unmodelled input disturbances [sontag1998]; [burghi2025b] invoke this to explain why very small $\gamma$ already yields good filter predictions. Read this way, $\mathcal{L}_{\mathrm{obs}}$ is the size of the current the model would need in addition to its own to reproduce the data, and parameters under which it is small are parameters under which the model already behaves like the target. We treat this as an interpretation, not as a guarantee for our nonlinear, calcium-coupled model.

As fitting progresses, $K$ is annealed towards zero and the objective shifts from observer effort to free-running MSE.

### 2.7 Timescales and identifiability

Channels differ in how quickly their gates move. Consider a window of length $w$ and a channel $k$ whose gating product $g_k(t)=m_k^{p_k}h_k^{q_k}$ has a time constant $\tau_k \gg w$. Over the window the gate stays close to its initial value $g_k(t_0)$, so the channel contributes

$$
I_k(t) \approx \theta_k\,\big(V(t)-E_k\big), \qquad \theta_k=\bar g_k\,g_k(t_0).
$$

Summing over a set $\mathcal{F}$ of such channels gives

$$
I_{\mathcal{F}}(t) \approx G\,V(t) - B, \qquad G=\sum_{k\in\mathcal{F}}\theta_k,\quad B=\sum_{k\in\mathcal{F}}\theta_k E_k,
$$

that is, a leak-like current whose conductance $G$ and offset $B$ are the only quantities the voltage trace can see. Any change of the individual $\theta_k$ that preserves $G$ and $B$ leaves $I_{\mathcal{F}}$ unchanged, so $|\mathcal{F}|-2$ directions in parameter space are invisible in the frozen-gate limit. Equivalently, the sensitivities $\partial I_{\mathcal{F}}/\partial\bar g_k = g_k(t_0)\,(V(t)-E_k)$ are all combinations of the two functions $V(t)$ and $1$.

In practice gates are not exactly frozen. Over a window $w\ll\tau_k$ the gate moves by roughly a fraction $w/\tau_k$ of its range, and only this movement distinguishes channel $k$ from a leak and from the other slow channels. Slow conductances are therefore weakly identifiable from short windows, and the information that separates them grows as the window approaches $\tau_k$.

This is the rationale for the schedule. Short windows constrain the fast conductances (Na, Kdr), while the slow ones (H, CaS, and KCa through the calcium state) require windows comparable to their time constants. Such windows are unusable unaided, because of phase drift (Section Multiple shooting), and are made tractable by a strong observer gain (Section Observer current and gain annealing).

### 2.8 Stage schedule

We therefore use the following staging methodology, whereby:

Stage $i$ minimises a weighted sum of three terms,

$$
\mathcal{L}^{(i)} \;=\; w_{\mathrm{obs}}^{(i)}\,\mathcal{L}_{\mathrm{obs}}
\;+\; w_{\mathrm{mse}}^{(i)}\,\mathcal{L}_{\mathrm{mse}}
\;+\; w_{\mathrm{cont}}^{(i)}\,\mathcal{L}_{\mathrm{cont}},
$$

where $\mathcal{L}_{\mathrm{obs}}$ is the observer effort (Section Observer current and gain annealing), $\mathcal{L}_{\mathrm{mse}}$ the voltage MSE between the free-running shoots and the target, and $\mathcal{L}_{\mathrm{cont}}$ the continuity penalty (Section Multiple shooting); each is summed over the $N^{(i)}$ shoots of stage $i$. Tables 1 and 2 give the schedule.

*Table 1: Joint fit schedule. $N$: shoots; $K$: observer gain; $w$: loss weights; alt.: alternating fit of calcium-related conductances. Iteration cap 140 (100 in stages 7–9), tolerance $10^{-10}$.*

| $i$ | $N$ | $K$ | $w_{\mathrm{obs}}$ | $w_{\mathrm{mse}}$ | $w_{\mathrm{cont}}$ | alt. |
|--:|--:|--:|--:|--:|--:|:-:|
| 1 | 16 | 0.285 | 0.9 | 0 | 0.1 | ✓ |
| 2 | 40 | 0.2 | 0.9 | 0 | 0.1 | ✓ |
| 3 | 160 | 0.12 | 0.8 | 0 | 0.2 | ✓ |
| 4 | 800 | 0.025 | 0.25 | 0.5 | 0.25 | |
| 5 | 2000 | 0 | 0 | 1 | 0.5 | |
| 6 | 800 | 0 | 0 | 1 | 0.5 | |
| 7 | 400 | 0 | 0 | 1 | 0.25 | |
| 8 | 160 | 0 | 0 | 1 | 0.1 | |
| 9 | 40 | 0 | 0 | 1 | 0.05 | |

*Table 2: Per-neuron schedule (stages 1–8, each neuron fitted independently) followed by joint refinement (stages 9–10). Alternation applies to AB only. Iteration cap 200 (per-neuron) and 180 (joint), tolerance $10^{-11}$.*

| $i$ | $N$ | $K$ | $w_{\mathrm{obs}}$ | $w_{\mathrm{mse}}$ | $w_{\mathrm{cont}}$ | alt. |
|--:|--:|--:|--:|--:|--:|:-:|
| 1 | 16 | 0.35 | 0.9 | 0 | 0.1 | ✓ |
| 2 | 40 | 0.3 | 0.8 | 0 | 0.2 | ✓ |
| 3 | 160 | 0.125 | 0.2 | 0.55 | 0.25 | ✓ |
| 4 | 400 | 0.05 | 0.05 | 1 | 0.5 | |
| 5 | 2000 | 0 | 0 | 1 | 0.5 | |
| 6 | 160 | 0.1 | 0.2 | 0.5 | 0.4 | ✓ |
| 7 | 40 | 0.05 | 0.05 | 1 | 0.25 | |
| 8 | 16 | 0.05 | 0.05 | 1 | 0.1 | |
| 9 | 40 | 0.15 | 0.7 | 0.15 | 0.15 | ✓ |
| 10 | 16 | 0.15 | 0.35 | 0.5 | 0.15 | ✓ |

The intention is to sweep through the different stages, each tilted towards optimizing a certain conductance. *INSERT EXPERIMENT HERE*

#### 2.8.1 Parameter choice

Hyperparameters were chosen empirically, with little in the matter of parameter sweep.

#### 2.8.2 Alternating fits of calcium-related conductances

In the STG calcium circuit, $[\mathrm{CaT}]$ and $[\mathrm{CaS}]$ channels set the calcium influx, and $[\mathrm{Ca}]$ in turn gates $[\mathrm{KCa}]$ and shifts the calcium reversal potential through the Nernst relation (Section Models). The effect of a $[\mathrm{KCa}]$ conductance on the loss therefore depends on the calcium trajectory produced by $[\mathrm{CaT}]$ and $[\mathrm{CaS}]$, and the reverse.

To limit this entanglement, some stages alternate between two groups of parameters: the calcium-influx conductances ($[\mathrm{CaS}]$ and $[\mathrm{CaT}]$ of AB and PY, $[\mathrm{CaS}]$ of LP) and the calcium-activated potassium conductance ($[\mathrm{KCa}]$) of AB. Within a block, one group is optimized while the other is held fixed. Only AB has a $[\mathrm{KCa}]$ channel in the model, so alternation is disabled when PY or LP is fitted on its own. Blocks alternate in a fixed order, and a block ends when the plateau criterion of Section Optimization is met or the iteration limit is reached. Alternation is used in the early, long-window stages only (stages 1–3 of the joint schedule; stages 1–3 and 6 of the per-neuron schedule; both refinement stages), and later stages optimize all conductances together.

Alternating between parameter groups is block coordinate descent. Our motivation is practical: each block is a lower-dimensional problem in which the calcium signal that couples the groups changes more slowly than when all conductances move at once.

### 2.9 Optimization

**Parametrization and solver.** The fitted parameters are the conductances of the ion channels, optimized in $\log \bar g$ within box bounds ($\log(1e^{-3})-\log(150)$, except for sodium ($[\mathrm{Na}]$) channels which are lower bounded to $\log(30)$. We consider this a reasonable guess prior, which also helps counter cases of a model falling into a local optima of not firing at all. All fits start from a fixed vector in which each conductance is set to the nearest of $\{80, 8, 0.8\}$ to its canonical value, so the start lies within a factor of 10 of the target. Shoots are simulated with a TRBDF2 solver, using tolerances of $[\mathrm{1e^{-11}}]$ for ground truth simulations, $[\mathrm{1e^{-10}}]$ for group fits and $[\mathrm{1e^{-11}}]$ for the individual fit and the subsequent joint fit. This is due to computation time, decreasing the tolerance value increases the time taken to solve the system, and decreasing it too low for the group stage becomes unwieldingly and uninterestingly long. Gradients are computed by forward-mode automatic differentiation. Shoots are distributed over 16 threads, due to hardware availability predispositions and 16 being a easy-to-work with divider.

## 3. Experiments

### 3.1 STG with ground-truth Ca initial conditions

#### 3.1.1 grouped fitting vs spliced-> Group

### 3.2 Calcium perturbances

Calcium perturbances

## 4. Discussion

## 5. Reproducibility

## 6. Conclusion
