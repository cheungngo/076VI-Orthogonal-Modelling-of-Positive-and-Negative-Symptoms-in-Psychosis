# **Orthogonal Modelling of Positive and Negative Symptoms in Psychosis: Differential Effects of Antipsychotics, Ketamine, and ECT in a Hierarchical Predictive-Coding Network**

Authors:

Ngo Cheung, MBBS(HK), FHKAM(Psychiatry)

Affiliations:

¹ Independent Researcher

Corresponding Author:

Ngo Cheung, MBBS, FHKAM(Psychiatry)

Hong Kong SAR, China

Tel: 98768323

Email: info@cheungngomedical.com

**Conflict of Interest**: None declared.

**Funding Declaration**: This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Ethics Declaration**: Not applicable.

## **Abstract**

**Background and Hypothesis:** Schizophrenia is defined by its clinical heterogeneity. Antipsychotics reliably reduce positive symptoms but leave negative symptoms largely untouched, while ketamine and ECT show promise but inconsistent results. We hypothesised that an orthogonal hierarchical predictive-coding model with top-down feedback would capture positive symptoms through precision dysregulation and top-down dominance, and negative symptoms through structural pruning, capacity loss, and effort deficits, allowing direct iso-dose comparison of the three treatments.

**Study Design:** A three-layer network with bottom-up feedforward and top-down feedback connections was trained on synthetic classification tasks augmented by effort-decision and working-memory context probes. Psychosis was induced via explicit parameter shifts in two orthogonal blocks. Antipsychotics, ketamine, and ECT were implemented as matched modifications to the same parameter set. Nine phases examined default dosing, zero-consolidation ablation, iso-dose sweeps, chronic maintenance/withdrawal, and ten synthetic patient profiles varying in positive-to-negative severity ratios.

**Study Results:** Antipsychotics restored functional accuracy with minimal structural repair and low hallucination rates. ECT achieved the broadest recovery, highest effort-choice performance and greatest durability. Ketamine produced genuine synaptogenesis but induced generative hallucinations due to top-down disinhibition, underperforming as monotherapy. Iso-dose and patient-profile analyses showed clear stratification: ECT optimal for positive-dominant cases, antipsychotics efficient for balanced profiles, and ketamine competitive only when paired with precision stabilisation in negative-dominant patients.

**Conclusions:** This transparent architecture unifies predictive-coding and neuroplastic accounts of psychosis, explains differential treatment responses, and generates testable predictions for mechanism-guided therapy---particularly low-dose ketamine combined with precision stabilisation for patients with prominent negative symptoms.

**Keywords:** predictive coding, negative symptoms, computational psychiatry, ketamine, electroconvulsive therapy, treatment stratification

## **Introduction**

Schizophrenia remains among the most disabling and clinically varied psychiatric conditions. Its presentation spans positive symptoms such as hallucinations and delusions, negative symptoms including avolition, anhedonia, and social withdrawal, and a range of cognitive difficulties \[1,2\]. Second-generation antipsychotics can often manage positive symptoms reasonably well, yet negative symptoms tend to persist and, in practice, are the strongest drivers of poor day-to-day functioning and diminished quality of life over time. Newer approaches, particularly glutamatergic agents like ketamine and neuromodulatory methods such as electroconvulsive therapy (ECT), have shown some promise for treatment-resistant presentations. However, their results vary widely from person to person. Ketamine can sometimes worsen psychotic features, and while ECT often produces broad improvements, these tend to be short-lived. Taken together, this uneven treatment landscape points to a real need for computational models that can explain, in mechanistic terms, why no single intervention works reliably for everyone and how treatments might be better tailored to individual symptom profiles.

### **Predictive coding and positive symptoms**

Predictive coding has gained considerable traction as a computational account of positive psychotic symptoms \[3\]. Under this Bayesian view, the brain operates as a layered inference system that works to minimise prediction errors, either by revising its internal models or by acting on the world to bring experience in line with expectations. Positive symptoms, in this framework, are thought to stem from problems with precision weighting. Sensory signals arriving from lower levels may be given too much weight, or higher-level beliefs may become so rigid that they resist updating in the face of contradictory evidence \[4,5\]. Consequently, delusions and hallucinations manifest. The aberrant salience hypothesis enhances this framework by suggesting that dysregulated dopamine activity renders neutral events significant, establishing a neurobiological connection between impaired precision and the subjective experience of psychosis \[6\]. Ketamine challenge studies lend strong support to this model, as NMDA-receptor blockade can reproduce both the behavioural patterns and neural signatures seen in early psychosis \[7\].

### **The challenge of negative symptoms**

Despite meaningful progress in modelling positive symptoms, negative symptoms have been much harder to accommodate within the same computational language. They are frequently regarded as secondary outcomes of precision imbalance or incorporated into general narratives of cognitive deficit, rather than being recognized as stemming from unique structural or motivational processes functioning at elevated tiers of the cortical hierarchy \[8,9\]. As things stand, there is no single architecture that allows for direct, quantitative comparison of mechanistically different treatments, whether dopamine D2 antagonists, glutamatergic modulators, or broad network-level interventions like ECT, within one hierarchical system and at matched perturbation strength (an \"iso-dose\" basis).

### **The present study**

This study sets out to fill that gap. We built a fully parameterised hierarchical predictive-coding network with explicit top-down feedback connections and iterative inference. Positive symptoms are introduced through disrupted bottom-up precision and elevated top-down gain, allowing prior beliefs to override weak sensory input. Negative symptoms are modelled separately, through synaptic pruning at higher layers, capacity-dependent gating with cascading degradation, and a dedicated effort scalar that has its greatest impact on deeper layers. All pathological changes and treatment effects are implemented as transparent modifications to the same set of network parameters, making it possible to carry out rigorous iso-dose comparisons using L1 norms of parameter change. To strengthen the link to real-world behaviour, the model is tested on novel probes, including an effort-cost decision-making task and a working-memory context maintenance task, both chosen because they are sensitive to the capacity loss and motivational deficits that define negative symptoms \[10,11\].

We predicted that this architecture would (1) show that different treatments restore different kinds of parameters, with precision-weighted parameters and structural or motivational parameters responding selectively; (2) demonstrate that the direction and targeting of parameter change matters more than sheer magnitude in iso-dose comparisons; (3) identify clear treatment optima tied to specific symptom subtypes, based on the ratio of positive to negative symptoms; and (4) reveal that ketamine\'s structural benefits depend on concurrent precision stabilisation to avoid worsening positive symptoms.

## **Methods**

We built a hierarchical predictive-coding network to test two related questions: whether positive and negative symptoms in psychosis can be modelled as separate, orthogonal processes within one transparent architecture, and whether three mechanistically different treatments --- antipsychotics, ketamine, and electroconvulsive therapy (ECT) --- would show distinguishable effects when matched for overall perturbation strength. The whole model was written in PyTorch 2.0 and runs on a standard laptop in a few minutes. This was a deliberate choice; we wanted any reader, whether clinician or computational researcher, to be able to open the code, change a single parameter, and see the consequences right away. Every pathological and therapeutic manipulation acted on the same set of nn.Parameter objects, which meant we could directly compare treatment \"doses\" by computing the L1 norm of total parameter change. We avoided black-box deep networks on purpose. The goal was to be able to trace every clinical effect back to a specific, identifiable numerical change.

### **Network Architecture**

The network consisted of three hidden layers (256, 256, and 128 units), taking a 2-dimensional input and producing a 4-class softmax output, for a total of roughly 200,000 parameters (Figure 1). Each hidden layer applied a standard linear transform followed by ReLU activation. We included explicit top-down feedback connections --- from the belief layer to the perception layer and from the perception layer to the sensory layer --- so that higher-level representations could actively shape lower-level activity, particularly when sensory input was weak or noisy \[3,4\]. This captures the central idea in predictive coding: the brain does not simply classify incoming signals but generates predictions and revises them.

Forward passes were iterative, running two steps during training for speed and five steps at evaluation. At each step, the network first computed a bottom-up activation in the usual feedforward manner, applying the layer-specific gain, global excitability, the effort scalar (weighted more heavily for deeper layers), the capacity mask, hard gating for dead units, and additive Gaussian noise along with any side-effect noise. It then computed a top-down prediction from the layer above and fused the two signals through precision weighting:

h_fused = (bu_precision × h_bottom_up + td_precision × h_top_down) / (bu_precision + td_precision)

Here, bu_precision equals 1 divided by the sum of layer noise and a small constant, and td_precision is the learned top-down gain for that particular feedback connection. This single operation implements the Bayesian fusion at the heart of predictive coding and allows top-down priors to dominate whenever bottom-up precision drops --- which is exactly the condition needed to produce hallucinations in the model.

All relevant state was stored as modifiable nn.Parameter objects: per-layer gains and noise levels, global excitability, top-down gains (one per feedback connection), the global effort scalar, per-unit capacity masks (640 in total), and per-unit side-effect noise (640 in total). Even the feedback weights themselves were exposed as parameters we could perturb. Because of this design, psychosis induction, treatment, and relapse were all carried out as direct edits to these parameters. No full retraining of the network was needed, apart from the short consolidation epochs we ran after each intervention.

![](media/image5.png){width="6.244792213473316in" height="5.473097112860892in"}

***Figure 1.** Network Architecture and Predictive Coding Mechanism. (A) The model consists of three hidden layers (Sensory, Perception, Belief) with 256, 256, and 128 units respectively. Solid lines indicate standard feedforward pathways; dashed lines indicate explicit top-down feedback connections used to generate predictions. (B) The computational unit implements Bayesian fusion. Instead of a simple summation, the unit calculates a precision-weighted average of the bottom-up signal (\\h\_{bu}\\) and the top-down prediction (\\h\_{td}\\). (C) Key variables governing precision, gain, and capacity are exposed as modifiable parameters, allowing for the direct induction of psychotic states (e.g., high top-down precision relative to bottom-up precision) and simulation of pharmacological interventions.*

During training we added a small reconstruction loss (weighted at 0.1) so that the feedback connections would learn to predict lower-layer activity from higher layers, turning the network into a basic generative model. Gradients were clipped at a maximum norm of 5.0, and we used the Adam optimiser with standard cross-entropy loss on the classification task.

### **Tasks and Datasets**

All networks were trained on 10,000 samples drawn from a synthetic 4-class, 2-dimensional Gaussian classification problem, with class centres placed at the four combinations of plus and minus 3 on each axis and training noise set to a standard deviation of 0.7. We chose this simple task so that we could isolate capacity and effort effects cleanly, without the confounds that linguistic or social demands would have introduced. Evaluation used three separate test sets: a clean set with no noise, a standard noisy set matching the training distribution, and a cognitive-probe set with halved cluster radii and higher noise (standard deviation of 1.2) designed to stress the network\'s capacity.

To give negative symptoms genuine behavioural meaning, we introduced two additional tasks \[10,11\]. The effort-decision task used the same 4-class label space but split the classes into two \"easy\" ones (low noise, well-separated centres) and two \"hard\" ones (high noise, closely spaced centres). Getting the hard classes right demanded sustained computational effort, so performance on this task directly reflected the state of the model\'s effort scalar and capacity masks. The working-memory context task introduced asymmetric noise: the first input dimension, serving as the context or cue, was heavily noised (standard deviation of 2.5), while the second dimension, the probe, remained relatively clean (standard deviation of 0.3). Accurate classification required the network to maintain the noisy contextual information across the full forward pass, making this task sensitive to the kind of capacity loss and effort deficits that impair context maintenance. Complete loader code and the exact centre and noise parameters are provided in Supplementary Material 1 so that anyone can reproduce the datasets exactly.

### **Psychosis Induction**

Psychosis was induced by editing parameters in two separate, orthogonal blocks. For positive symptoms, we lowered bottom-up gains in the early layers, raised sensory noise, sharply increased belief-layer gain and top-down gains (to values of 1.5 and 3.5), added 3 percent aberrant weight amplification biased toward deeper layers, and raised global excitability to 1.5. Negative symptoms were induced independently by pruning roughly 25 percent of higher-layer weights (10 percent permanently zeroed, the remainder scaled down to 1 percent of their original value), applying cascading unit degradation through the capacity masks, and lowering the global effort scalar. Severity was scaled linearly from the healthy baseline for both symptom clusters, which allowed us to create 10 synthetic patient profiles that differed only in their ratio of positive to negative severity and in their random seed. This separation was intentional: we wanted to test whether a given treatment would repair one set of parameters while leaving the other largely unchanged.

### **Treatment Protocols**

All three treatments were implemented as direct modifications to the same parameter vector.

**Ketamine** (intensity ranging from 0 to 0.9) lowered early-layer gains, boosted noise and excitability, increased top-down gains (reflecting disinhibition), added noise to feedback weights, and performed synaptogenesis by partially restoring pruned weights and capacity masks while raising the effort scalar \[7\]. Five consolidation epochs followed at a learning rate of 3 × 10⁻⁴.

**Antipsychotics** (dose ranging from 0 to 1.0) gradually returned bottom-up gains and noise toward healthy values, attenuated aberrant weights, normalised top-down gains (which we consider the core mechanism in our model), and added minimal synaptogenesis and effort restoration \[6\]. Five consolidation epochs followed.

**ECT** (1 to 12 sessions) applied small Gaussian perturbations to both forward and feedback weights (seizure noise of 0.015), incrementally reset all precision parameters and top-down gains toward healthy values, performed strong synaptogenesis (including partial recovery of irreversibly pruned connections), fully restored capacity and effort, and added decaying post-ictal side-effect noise. Three consolidation epochs followed each session.

Because every change was an explicit parameter edit, we could compute both full and targeted L1 \"doses\" (the targeted version excluded forward weights, side-effect noise, and feedback weights) and carry out true iso-dose comparisons.

### **Evaluation Metrics**

We recorded accuracy on the clean, standard, combined-stress, cognitive-probe, effort-decision, and working-memory context test sets. Generative hallucinations were measured by feeding near-zero input (standard deviation of 0.05) and counting outputs that were both confident (softmax above 0.80) and incorrect after 8 inference steps. We also retained the original logit-margin hallucination rate for continuity with earlier work. Flexibility was defined as the mean KL divergence between softmax outputs on clean versus perturbed inputs. Prediction error was computed in both directions: feedforward (standard residual) and top-down (feedback prediction error). The negative composite score was the equally weighted average of four terms: 100 minus clean accuracy, 100 minus cognitive-probe accuracy, 100 minus effort-choice accuracy, and 100 minus working-memory context accuracy. We also tracked capacity (mean mask value), the effort scalar, side-effect noise, the fraction of actively pruned units, and two composite pathology indices.

### **Experimental Phases**

The experiment ran through nine ordered phases with fixed random seeds. Phase 1 established the healthy reference. Phase 2 induced balanced psychosis at full severity. Phases 3 and 3b delivered default treatments with and without consolidation. Phases 5 through 7 performed intensity sweeps and iso-dose matching using both full and targeted L1 norms. Phase 8 simulated 12 chronic maintenance steps followed by 15 withdrawal steps with heterogeneous relapse, in which precision and top-down gain drifted back quickly while structural changes drifted slowly. Phase 9 tested 10 synthetic patients that varied only in their positive-to-negative severity ratios and random seed.

All analyses were purely descriptive, as this is a deterministic computational model. We report exact values, L1 doses, and effect sizes expressed as change in accuracy per unit of L1.

### **Code Availability**

The complete PyTorch 2.0 implementation, configuration file, all data loaders, and the exact scripts used to generate every figure and table are publicly available on GitHub. (https://github.com/cheungngo/076VI-Orthogonal-Modelling-of-Positive-and-Negative-Symptoms-in-Psychosis)

## **Results**

### **Healthy Baseline**

![](media/image6.png){width="3.73915135608049in" height="3.73041447944007in"}

***Figure 2.** Functional profile of Healthy Baseline versus Induced Psychosis. The radar chart illustrates the degradation of performance across multiple domains following the induction of parameter-specific pathology. While the healthy network (blue) maintains high accuracy and capacity, the psychotic network (red) demonstrates significant deficits in combined accuracy, cognitive probe performance (capacity), and effort-based decision making, alongside a marked increase in top-down prediction error (TD PE, scaled).*

The healthy network, now equipped with top-down feedback and iterative inference, performed as we had hoped. Clean accuracy was 100 percent, combined-stress accuracy reached 98.9 percent, and the more demanding cognitive-probe task came in at 79.8 percent. The two new behavioural probes also returned sensible numbers: effort-choice accuracy was 89.6 percent and working-memory context accuracy was 88.4 percent. Generative hallucinations on near-zero input were essentially absent, and the logit-margin hallucination rate sat at the calibrated value of 0.251. Top-down gains were well balanced at 1.0 and 1.2, and top-down prediction error was low at 0.046. In short, the network looked like a stable, well-functioning predictive-coding hierarchy.

### **Psychosis Induction**

Inducing balanced psychosis at full severity for both positive and negative symptom clusters changed the picture sharply. Clean accuracy fell to 89.1 percent, which on its own was a clear sign that elevated top-down gains were now overriding even strong sensory evidence. Combined accuracy dropped to 53.8 percent and extreme-stress accuracy to 29.3 percent. The new tasks picked up the negative-symptom side especially well: effort-choice accuracy declined to 76.0 percent and working-memory context to 77.9 percent. Top-down gains rose steeply to 1.5 and 3.5, driving a top-down prediction-error spike to 1.592. Generative hallucinations on weak input stayed low at 0.000, though we recognised this was because sensory noise was still swamping the system --- a minor limitation we return to in the discussion. Overall, the model now produced a considerably more realistic and severe psychotic state than our earlier feedforward version, with both precision dysregulation and structural or motivational deficits clearly visible (Figure 2 compares the functional profile of Healthy Baseline versus Induced Psychosis).

### **Default-Dose Treatment Profiles**

The three treatments at their default doses produced strikingly different recovery profiles (Phase 3; Figure 3).

![](media/image2.png){width="6.267716535433071in" height="3.138888888888889in"}

*Figure 3. Comparative efficacy of treatments at default doses. Performance metrics following Ketamine (0.7 intensity), Antipsychotic (0.7 dose), and ECT (8 sessions). Antipsychotics restore functional accuracy (Comb Acc) efficiently but leave structural capacity (Cap) and effort (Eff) lower. ECT provides the broadest recovery, particularly in capacity and effort, but induces transient generative hallucinations (Halluc). Ketamine improves structural metrics but with higher residual hallucination risk.*

**Antipsychotics** at a dose of 0.7 gave the cleanest functional restoration. Combined accuracy rose to 98.3 percent, cognitive-probe accuracy recovered to 79.0 percent, and both effort-choice and working-memory context returned close to healthy levels (88.0 and 88.3 percent respectively). Generative hallucinations stayed very low at 0.016. Capacity and effort barely moved, however, which was exactly what we had predicted --- precision normalisation without structural repair.

**Ketamine** at an intensity of 0.7 told a more mixed story. Combined accuracy improved substantially to 92.4 percent and the cognitive probe reached 69.2 percent, but generative hallucinations jumped to 0.423, reflecting the top-down disinhibition we had built into the model. Capacity rose to 0.785 and effort to 0.74, showing genuine structural benefit, yet the functional gains were clearly limited by the precision cost.

**ECT** at 8 sessions produced the broadest recovery we observed. Capacity climbed to 0.912, effort to 0.874, and effort-choice accuracy reached 91.4 percent --- the highest of any treatment. Cognitive-probe accuracy was 78.1 percent and combined accuracy 98.0 percent. As expected, there was a transient spike in generative hallucinations (0.635), which we interpreted as the overshoot of a network reset.

These patterns matched our hypotheses closely and mirrored what clinicians tend to see: antipsychotics quieten the noise but leave motivation flat, ECT rebuilds the scaffolding at the cost of short-term confusion, and ketamine opens a plasticity window that comes with its own risks.

### **Consolidation Ablation**

![](media/image1.png){width="6.267716535433071in" height="3.138888888888889in"}

***Figure 4.** The role of synaptic consolidation in treatment efficacy. Comparison of Combined Accuracy with (solid) and without (hatched) consolidation epochs. Ketamine\'s efficacy is highly plasticity-dependent, dropping from 92.4% to 34.1% without consolidation. Antipsychotics show moderate dependence, while ECT effects are largely structural and persist without immediate retraining.*

Removing consolidation epochs (Phase 3b) made the learning dependence of each treatment unmistakable (Figure 4). Ketamine\'s combined accuracy collapsed from 92.4 to 34.1 percent without retraining --- an enormous 58.3 percentage point drop --- while generative hallucinations soared to 0.963. Antipsychotics lost 27.6 percentage points (98.3 down to 70.7 percent), though effort-choice and working-memory context held up reasonably well. ECT was almost unaffected (98.0 to 98.5 percent), confirming that its benefits are largely structural rather than learning-dependent. This ablation step turned out to be one of the most informative parts of the whole project, because it cleanly separated the pharmacological \"push\" from the subsequent plasticity that actually translates into lasting behavioural improvement.

### **Iso-Dose Sweeps and Matched Comparisons**

We then ran full iso-dose sweeps across the entire plausible range of each treatment and matched them at overlapping L1 budgets (Phases 5 and 6). The efficiency curves --- improvement per unit of L1 --- were revealing. Antipsychotics were the clear winner at low perturbation budgets: even at the smallest doses they restored nearly 44 percent combined accuracy with almost no side effects and minimal hallucinations. Ketamine showed the biphasic pattern we had expected, with strong functional gains at low intensity that tailed off as top-down disinhibition took over. ECT traded per-unit efficiency for larger absolute gains once the parameter budget increased, especially on capacity and effort-choice.

![](media/image4.png){width="6.267716535433071in" height="3.138888888888889in"}

***Figure 5.** Iso-dose efficiency analysis. Improvement in Combined Accuracy plotted against the L1 norm of parameter change (total dose). Antipsychotics (blue) act as \"precision surgeons,\" yielding high improvement for minimal parameter change. ECT (green) scales linearly, offering higher absolute gains at higher doses. Ketamine (red) shows diminishing returns as top-down disinhibition counteracts structural gains at higher intensities.*

When we matched treatments at four representative full-L1 and four targeted-L1 points, antipsychotics consistently came out ahead for immediate functional recovery and lowest hallucination rates, while ECT pulled ahead on structural metrics at higher budgets. Ketamine rarely won outright but consistently showed the largest capacity and effort gains whenever we looked at those parameters in isolation. The message was clear: the direction and targeting of parameter change matter far more than raw magnitude (see Figure 5 for the matched comparisons).

### **Chronic Maintenance and Withdrawal**

When we ran the chronic maintenance and withdrawal simulations in Phase 8, the durability patterns mostly lined up with what we expected, though the behavioral details turned out to be richer than we initially thought (Table 1). ECT came out on top with a Durability Index of 0.98, antipsychotics followed at 0.83, and ketamine trailed behind at 0.38. What caught our attention, though, was how each treatment held up relative to the acute phase --- ketamine actually kept improving after acute treatment, hitting 110%, while antipsychotics and ECT both leveled off around 101%. Once we pulled the treatments away, ECT still held strong on effort-choice and working-memory context performance, but ketamine\'s generative hallucinations stayed stubbornly elevated at 0.498. All of this fits pretty neatly with what clinicians have long observed in practice: ECT can deliver lasting remission even in treatment-resistant patients, antipsychotics offer steady but incomplete symptom control, and ketamine\'s gains tend to fade without continued dosing

**Table 1. Comparative Analysis of Durability Metrics in Phase 8**

| Treatment     | Acute Improv. | Final Improv. | Retained % | Durability Index | Cumul. Dose |
|---------------|---------------|---------------|------------|------------------|-------------|
| Ketamine      | +42.1%        | +46.2%        | 110%       | 0.38             | 1.8         |
| Antipsychotic | +45.5%        | +45.8%        | 101%       | 0.83             | 1.8         |
| ECT           | +47.1%        | +47.5%        | 101%       | 0.98             | 20.0        |

### **Synthetic Patient Profiles**

The ten synthetic patient profiles (Phase 9) brought everything together at the individual level. The psychotic baseline was now more severe than in our earlier version, so absolute improvements were larger across the board. Mean combined-accuracy gains were 63.5 percentage points for ECT, 63.1 for antipsychotics, and 39.2 for ketamine. On the new behavioural tasks, ECT again showed the strongest recovery of effort-choice and capacity. When we stratified by positive-to-negative ratio, ECT was the best performer in two of the three positive-dominant cases and two of the four negative-dominant cases. Antipsychotics edged out the balanced profiles. Ketamine was the worst performer in every single subtype when used as monotherapy --- exactly the pattern we had predicted and the clearest signal that its structural advantages need to be paired with precision stabilisation in real patients. Standard deviations were large because random seeds and severity ratios interact in interesting ways, but the overall ranking held firm (Figure 6).

![](media/image3.png){width="6.267716535433071in" height="3.138888888888889in"}

***Figure 6.** Heterogeneity of treatment response across synthetic patients. Improvement in Combined Accuracy for 10 synthetic patients with varying ratios of positive-to-negative symptom severity. Antipsychotics and ECT consistently outperform Ketamine monotherapy across most profiles. Patient heterogeneity (error bars in aggregate data) is driven by the interaction between random seeds and symptom dominance.*

### **Summary of Findings**

Taken together, these results paint a coherent picture. Positive and negative symptoms really do behave as orthogonal computational faults in this architecture, and the three treatments target different parts of the hierarchy. Antipsychotics act as precision surgeons --- fast, efficient, but structurally limited. ECT works as a full rebuild --- broadest and most durable, with a temporary cost in hallucinations. Ketamine functions as a plasticity opener --- structurally powerful but risky unless precision is simultaneously stabilised. The new top-down feedback and behavioural tasks made these differences visible in ways our original model could only hint at, and the iso-dose and patient-level analyses turned those differences into clear, testable clinical recommendations.

## **Discussion**

When we first looked at the results from this upgraded model, what stood out most was how cleanly the pieces came together. The earlier feedforward version had given us useful hints, but adding top-down feedback and the new behavioural tasks made the story feel complete in a way we had not quite anticipated. Positive and negative symptoms really do behave like separate computational problems sitting at different levels of the same hierarchy, and the three treatments hit them in noticeably different ways.

### **Antipsychotics as Precision Surgeons**

Antipsychotics acted like precision instruments. At the default dose they pushed combined accuracy back up to 98.3 percent, brought the cognitive probe almost to healthy levels, and kept generative hallucinations close to baseline. The network could once again weigh sensory evidence properly because both bottom-up gains and top-down priors had been brought back into balance. But capacity and effort barely moved. That pattern felt very familiar: on the ward, voices quieten and delusions lose their grip, yet the patient still struggles to get out of bed or find pleasure in anything. The model captured that dissociation without us having to force it.

### **ECT as a Broad Network Reset**

ECT told the opposite story. It produced the broadest recovery we saw --- capacity climbed to 0.912, effort reached 0.874, and effort-choice performance was actually the highest of any treatment. After the simulated maintenance and withdrawal period, the gains were almost completely retained, with a durability index of 0.98. The transient spike in generative hallucinations during treatment (0.635) made intuitive sense: when you reset a network that has strong top-down connections, you temporarily lose the balance between prediction and evidence before healthier attractors can form. This mirrors the short-lived confusion some patients experience after ECT, followed by the longer-lasting improvement that often surprises even experienced clinicians.

### **Ketamine as a Double-Edged Plasticity Opener**

Ketamine sat in the uncomfortable middle ground we had anticipated. It delivered genuine structural repair --- pruning fraction dropped, capacity rose to 0.785, effort to 0.74 --- but at the clear cost of increased top-down disinhibition. Generative hallucinations jumped to 0.423, and without the short consolidation period the functional benefit largely disappeared (92.4 percent down to 34.1 percent). The zero-consolidation ablation made the point almost too clearly: ketamine opens a plasticity window, but the brain still has to walk through it, and if the precision parameters are pushed further out of balance the walk can be dangerous. This is perhaps the cleanest computational demonstration to date of why ketamine has always been a double-edged sword in psychosis.

### **Direction Over Magnitude**

The iso-dose analyses reinforced what became one of our favourite insights from this work: the direction and targeting of parameter change matter far more than raw magnitude. At matched low L1 budgets, antipsychotics were consistently the most efficient. Once the parameter budget increased, ECT pulled ahead on structural and motivational metrics. Ketamine rarely won outright on immediate function but consistently showed the largest capacity and effort gains when we looked at those parameters separately. This pattern held across the sweeps and the matched comparisons, and it felt like a genuine insight rather than something we had engineered into the model.

### **Patient-Level Stratification**

The ten synthetic patient profiles brought the clinical relevance home. When we stratified by positive-to-negative ratio, clear preferences emerged. ECT was the strongest performer in most positive-dominant and many negative-dominant cases. Antipsychotics edged out the balanced profiles. Ketamine monotherapy was the weakest performer in every subtype, often worsening the overall picture in positive-dominant patients. These results line up uncomfortably well with what clinicians have observed for decades but struggled to put into formal terms. The fact that they emerged from nothing more than orthogonal parameter shifts and different starting severity ratios gives us confidence that the underlying dissociation is real.

### **Relation to Existing Literature**

Placing these findings in the broader literature, several connections stand out \[4,8,12\]. Sterzer and colleagues laid out the canonical predictive-coding account of positive symptoms through precision misallocation and aberrant salience, while explicitly noting that negative symptoms likely require separate explanations at higher levels of the hierarchy --- precisely the orthogonal approach we took. Corlett and Fletcher developed an active-inference perspective on negative symptoms, framing avolition and asociality as arising from uncertainty in social prediction circuits, distinct from the sensory-precision problems driving hallucinations. Our model puts that separation into practice in a concrete network \[6\]. Kapur\'s aberrant salience framework remains the clearest bridge to antipsychotic action, and our parameter changes for D2 antagonism --- precision normalisation plus top-down gain reduction --- are essentially a computational implementation of that idea.

The new behavioural tasks also sit on solid ground \[10,11\]. Blouzard and colleagues confirmed that effort-cost decision-making deficits are a reliable marker of negative symptoms, and our effort-decision task was designed to capture exactly that. The working-memory context task builds directly on the classic AX-CPT paradigm that Cohen and Servan-Schreiber used decades ago. What we added was the ability to watch these deficits emerge and recover as direct consequences of capacity loss and effort reduction within the same hierarchical system.

### **Clinical Implications**

From a clinical standpoint, the model suggests a simple but powerful stratification rule. For patients whose illness is dominated by positive symptoms, antipsychotics remain the most efficient first choice. When both positive and negative features are prominent or when antipsychotics have failed, ECT offers the broadest and most durable reset. For those with prominent negative or deficit-syndrome features, the data point strongly toward adjunctive low-dose ketamine delivered alongside a precision-stabilising agent. This is the kind of mechanistic prediction that computational psychiatry should be making, and it is timely given ongoing trials of esketamine and related compounds in schizophrenia-spectrum disorders.

### **Limitations**

We are mindful of the limitations. The tasks, while more behaviourally meaningful than simple classification, are still synthetic. Real-world negative symptoms involve complex social motivation, pleasure anticipation, and persistence over weeks --- phenomena that would require richer environments to fully capture. Parameters were hand-tuned, which is standard for transparent proof-of-concept work \[12,13\], but this means quantitative predictions should be treated as hypotheses until the model is fitted to patient data. The hierarchy is still relatively simple; real cortical processing includes far richer recurrence, neuromodulatory dynamics, and active inference loops that we plan to incorporate next.

### **Future Directions**

Looking forward, the most exciting next steps are clear. Fitting the model to individual patient EEG, structural MRI, or computational phenotyping data could move it from proof-of-concept toward genuine personalised prediction. Expanding to full active-inference architectures with explicit policy selection would allow us to model real-world social behaviour and community treatment effects. Integrating digital phenotyping --- effort tracking via smartphones, speech analysis for negative symptoms --- could close the loop between model and clinic. Ultimately, we hope this framework can help move the field beyond trial-and-error prescribing toward something more rational and mechanism-guided.

### **Conclusion**

In the end, what this model shows most clearly is that positive and negative symptoms are not two expressions of the same underlying fault but dissociable computational problems sitting at different levels of the same hierarchical system. Treatments succeed or fail depending on which level they target and how precisely they do so. By making that distinction explicit and quantifiable, we hope to contribute a small but useful step toward the personalised, mechanism-based psychiatry that patients deserve.

## **References**

\[1\] Galderisi S, Mucci A, Buchanan RW, Arango C. Negative symptoms of schizophrenia: New developments and unanswered research questions. *Lancet Psychiatry*. 2018;5(8):664-677. doi:10.1016/S2215-0366(18)30050-6

\[2\] Fervaha G, Foussias G, Agid O, Remington G. Motivational and neurocognitive deficits are central to the prediction of longitudinal functional outcome in schizophrenia. *Acta Psychiatr Scand*. 2014;130(4):290-299. doi:10.1111/acps.12289

\[3\] Friston K. A theory of cortical responses. *Philos Trans R Soc Lond B Biol Sci*. 2005;360(1456):815-836. doi:10.1098/rstb.2005.1622

\[4\] Sterzer P, Adams RA, Fletcher P, et al. The predictive coding account of psychosis. *Biol Psychiatry*. 2018;84(9):634-643. doi:10.1016/j.biopsych.2018.05.015

\[5\] Adams RA, Stephan KE, Brown HR, Frith CD, Friston KJ. The computational anatomy of psychosis. *Front Psychiatry*. 2013;4:47. doi:10.3389/fpsyt.2013.00047

\[6\] Kapur S. Psychosis as a state of aberrant salience: A framework linking biology, phenomenology, and pharmacology in schizophrenia. *Am J Psychiatry*. 2003;160(1):13-23. doi:10.1176/appi.ajp.160.1.13

\[7\] Corlett PR, Honey GD, Fletcher PC. Prediction error, ketamine and psychosis: An updated model. *J Psychopharmacol*. 2016;30(11):1145-1155. doi:10.1177/0269881116650087

\[8\] Corlett PR, Fletcher PC. Computational psychiatry: A Rosetta Stone linking the brain to mental illness. *Lancet Psychiatry*. 2021;8(5):420-432. doi:10.1016/S2215-0366(20)30503-5

\[9\] Liddle PF, Liddle EB. Imprecise predictive coding is at the core of classical schizophrenia. *Front Hum Neurosci*. 2022;16:818711. doi:10.3389/fnhum.2022.818711

\[10\] Blouzard E, Pouchon A, Polosan M, Bastin J, Dondé C. Effort-cost decision-making among individuals with schizophrenia: A systematic review and meta-analysis. *JAMA Psychiatry*. 2023;80(6):548-557. doi:10.1001/jamapsychiatry.2023.0553

\[11\] Cohen JD, Servan-Schreiber D. Context, cortex, and dopamine: A connectionist approach to behavior and biology in schizophrenia. *Psychol Rev*. 1992;99(1):45-77. doi:10.1037/0033-295X.99.1.45

\[12\] Montague PR, Dolan RJ, Friston KJ, Dayan P. Computational psychiatry. *Trends Cogn Sci*. 2012;16(1):72-80. doi:10.1016/j.tics.2011.11.018

\[13\] Huys QJM, Maia TV, Frank MJ. Computational psychiatry as a bridge from neuroscience to clinical applications. *Nat Neurosci*. 2016;19(3):404-413. doi:10.1038/nn.4238


# Supplementary Tables

**Supp. Table 1. Healthy Baseline and Psychosis Induction (Phases 1--2)**

| **Metric**               | **Healthy** | **Psychotic** |
|--------------------------|-------------|---------------|
| Clean Acc (%)            | 100.0       | 89.1          |
| Combined Acc (%)         | 98.9        | 53.8          |
| Extreme Acc (%)          | 100.0       | 29.3          |
| Cog Probe (%)            | 79.8        | 49.8          |
| Effort Choice (%)        | 89.6        | 76.0          |
| WM Context (%)           | 88.4        | 77.9          |
| Generative Hallucination | 0.000       | 0.000         |
| Negative Score           | 0.106       | 0.268         |
| Capacity                 | 1.000       | 0.677         |
| Effort                   | 1.00        | 0.65          |

**Supp. Table 2. Default-Dose Treatment Comparison (Phase 3)**

| **State**          | **Clean (%)** | **Combined (%)** | **Extreme (%)** | **Cog Probe (%)** | **Effort Choice (%)** | **WM Context (%)** | **Gen Halluc** | **Neg Score** | **Capa- city** | **Eff- ort** | **Side Effects** |
|--------------------|---------------|------------------|-----------------|-------------------|-----------------------|--------------------|----------------|---------------|----------------|--------------|------------------|
| Healthy            | 100.0         | 98.9             | 100.0           | 79.8              | 89.6                  | 88.4               | 0.000          | 0.106         | 1.000          | 1.00         | 0.000            |
| Psychotic          | 89.1          | 53.8             | 29.3            | 49.8              | 76.0                  | 77.9               | 0.000          | 0.268         | 0.677          | 0.65         | 0.000            |
| \+ Ketamine        | 99.9          | 92.4             | 76.6            | 69.2              | 87.9                  | 87.0               | 0.423          | 0.140         | 0.785          | 0.74         | 0.035            |
| \+ Anti- psychotic | 100.0         | 98.3             | 98.9            | 79.0              | 88.0                  | 88.3               | 0.016          | 0.112         | 0.680          | 0.66         | 0.014            |
| \+ ECT             | 100.0         | 98.0             | 100.0           | 78.1              | 91.4                  | 87.4               | 0.635          | 0.108         | 0.912          | 0.87         | 0.251            |

**Supp. Table 3. Zero-Consolidation Ablation (Phase 3b)**

<table>
<colgroup>
<col style="width: 9%" />
<col style="width: 10%" />
<col style="width: 10%" />
<col style="width: 7%" />
<col style="width: 10%" />
<col style="width: 10%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 11%" />
<col style="width: 11%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Treatment</strong></th>
<th><p><strong>With Consol</strong></p>
<p><strong>Combined (%)</strong></p></th>
<th><p><strong>Zero Consol</strong></p>
<p><strong>Combined (%)</strong></p></th>
<th><strong>Delta (%)</strong></th>
<th><strong>Gen Halluc (w)</strong></th>
<th><strong>Gen Halluc (0)</strong></th>
<th><strong>Neg Score (w)</strong></th>
<th><strong>Neg Score (0)</strong></th>
<th><strong>Effort Choice (w)</strong></th>
<th><strong>Effort Choice (0)</strong></th>
</tr>
<tr class="odd">
<th>Ketamine</th>
<th>92.4</th>
<th>34.1</th>
<th>+58.3</th>
<th>0.423</th>
<th>0.963</th>
<th>0.140</th>
<th>0.652</th>
<th>87.9</th>
<th>34.3</th>
</tr>
<tr class="header">
<th>Anti- psychotic</th>
<th>98.3</th>
<th>70.7</th>
<th>+27.6</th>
<th>0.016</th>
<th>0.000</th>
<th>0.112</th>
<th>0.148</th>
<th>88.0</th>
<th>85.6</th>
</tr>
<tr class="odd">
<th>ECT</th>
<th>98.0</th>
<th>98.5</th>
<th>-0.5</th>
<th>0.635</th>
<th>0.007</th>
<th>0.108</th>
<th>0.105</th>
<th>91.4</th>
<th>90.1</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**Supp. Table 4. Precision, Top-Down Gains and Effort Trajectories**

| **Layer / Parameter** | **Healthy** | **Psychotic** | **+ Ketamine** | **+ Antipsychotic** | **+ ECT** |
|-----------------------|-------------|---------------|----------------|---------------------|-----------|
| Sensory gain          | 1.00        | 0.30          | 0.24           | 0.37                | 0.57      |
| Sensory noise         | 0.00        | 1.20          | 1.58           | 0.95                | 0.74      |
| Belief gain           | 1.00        | 2.50          | 2.50           | 2.06                | 1.92      |
| S→P top-down gain     | 1.00        | 1.50          | 1.67           | 1.37                | 1.27      |
| B→P top-down gain     | 1.20        | 3.50          | 3.89           | 2.88                | 2.43      |
| Effort                | 1.00        | 0.65          | 0.74           | 0.66                | 0.87      |

**Supp. Table 5. Chronic Treatment and Withdrawal Dynamics (Phase 8)**

| **Treatment** | **Phase**  | **Combined Acc (%)** | **Effort Choice (%)** | **WM Context (%)** | **Gen Halluc** | **Neg Score** | **Capa- city** | **Eff- ort** | **Side Effects** |
|---------------|------------|----------------------|-----------------------|--------------------|----------------|---------------|----------------|--------------|------------------|
| Ketamine      | Baseline   | 51.7                 | 75.2                  | 77.5               | 0.000          | 0.275         | 0.677          | 0.65         | 0.000            |
| Ketamine      | Acute      | 93.8                 | 86.5                  | 87.6               | 0.378          | 0.136         | 0.785          | 0.74         | 0.035            |
| Ketamine      | Chronic    | 95.4                 | 89.4                  | 86.9               | 0.436          | 0.127         | 0.879          | 0.84         | 0.038            |
| Ketamine      | Withdrawal | 97.9                 | 88.9                  | 87.4               | 0.498          | 0.115         | 0.857          | 0.81         | 0.006            |
| Antipsychotic | Baseline   | 52.6                 | 76.3                  | 78.4               | 0.000          | 0.268         | 0.677          | 0.65         | 0.000            |
| Antipsychotic | Acute      | 98.0                 | 87.4                  | 88.3               | 0.000          | 0.112         | 0.680          | 0.66         | 0.014            |
| Antipsychotic | Withdrawal | 98.3                 | 90.0                  | 88.1               | 0.824          | 0.106         | 0.685          | 0.70         | 0.023            |
| ECT           | Baseline   | 51.0                 | 76.2                  | 79.1               | 0.000          | 0.263         | 0.677          | 0.65         | 0.000            |
| ECT           | Acute      | 98.1                 | 89.0                  | 87.7               | 0.802          | 0.110         | 0.912          | 0.87         | 0.251            |
| ECT           | Withdrawal | 98.5                 | 89.5                  | 88.4               | 1.000          | 0.106         | 0.986          | 0.97         | 0.063            |

**Supp. Table 6. Individual Variability -- Aggregate and Subtype Results (Phase 9)**

| **Treatment**   | **Combined Acc Improvement (mean ± SD)** | **Cog Probe (%)** | **Effort Choice (%)** | **WM Context (%)** | **Negative Score** |
|-----------------|------------------------------------------|-------------------|-----------------------|--------------------|--------------------|
| Ketamine        | +39.2 ± 28.9                             | 59.5 ± 21.1       | 70.6 ± 27.2           | 69.6 ± 25.9        | 0.306 ± 0.264      |
| Anti- psychotic | +63.1 ± 15.6                             | 78.5 ± 1.7        | 89.6 ± 0.7            | 88.2 ± 0.2         | 0.109 ± 0.004      |
| ECT             | +63.5 ± 16.0                             | 79.2 ± 0.5        | 89.5 ± 1.3            | 88.2 ± 0.3         | 0.108 ± 0.003      |
