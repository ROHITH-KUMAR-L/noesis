# I. INTRODUCTION
An interactive language-model agent repeatedly makes decisions from a conversation that grows after every action. A new observation may contain a useful object location, a failed action or a change in the environment. Sending that full history is a natural reference strategy, but it means the same input is processed across many calls. Memory management determines which of those earlier messages remain available.

The difficult part is not merely choosing what to delete. An edit changes a serialized prompt, and a serving system may already have reusable computation for its unchanged prefix. Removing an early item can shorten the input while changing the reuse opportunities of later tokens. Context length and cache-adjusted cost therefore describe related but different properties of an agent trajectory.

This paper presents Noesis, a working reinforcement-learning interface for that decision. A lightweight PPO controller acts before each call to a frozen Qwen2.5-14B-Instruct-AWQ agent. A hierarchical policy first chooses NO_EDIT or EDIT, then selects KEEP, COMPRESS or PRUNE for eligible history items. A separate engine executes the operations and rejects illegal or ineffective edits.

The design emphasizes three properties. First, the controller sees only inference-available state and cannot edit the protected task or system instructions. Second, all cost accounting uses the exact serialized model input rather than a memory-only proxy. Third, records retain outcomes, cost components and edit counts together, so a result can be interpreted in terms of what the policy actually executed.

The study asks three questions: RQ1, can this controller be integrated with a real frozen-model agent under a common task protocol? RQ2, what do episode-level token and cache-cost measurements reveal about the workload? RQ3, do the selected cache- and token-reward controllers differ on the available validation sample?

Our contributions are the implemented gate-and-item policy interface, a memory lifecycle with tokenizer-validated operation results, and an auditable three-arm validation study. Across 15 ALFWorld tasks and 135 recorded evaluations, all arms reach 73.3% completion. The selected controllers retain the full history on this sample; the comparison establishes common observed behaviour rather than a measured editing advantage.

# II. BACKGROUND AND RELATED WORK
## A. Interactive agents
ALFWorld provides aligned text and embodied household environments [1]. Noesis uses its text interaction path, where actions alter the simulator and observations describe the resulting state. Unlike isolated question answering, later decisions may depend on evidence gathered several actions earlier.

ReAct interleaves reasoning and acting in language-model trajectories [2]. It motivates the action–observation history on which the memory controller operates. Noesis does not train a new household-action language model. It controls the context available to a frozen one, allowing the same agent to support several memory policies.

## B. Prompt compression and retention
LLMLingua studies coarse-to-fine compression of long prompts [3]. LLMLingua-2 uses data distillation and token classification for task-agnostic compression [4]. These approaches show why compression quality matters, but a compressor and an edit policy answer different questions: how to represent content more compactly, and whether that representation should replace the original at a particular turn.

Noesis keeps that boundary explicit. Its learned component selects item-level operations, while a fixed compressor performs the rewrite. KEEP remains legal when no useful shortening exists. PRUNE removes an item from later prompts but retains a diagnostic original. No operation is assumed to preserve task-relevant meaning simply because it saves tokens.

Sliding windows and observation masking are useful conceptual alternatives. A window selects by recency; masking replaces selected tool observations while preserving more trajectory structure. Neither requires a learned gate, but both can remove evidence or change a reusable prefix. They are discussed as design alternatives, not assigned unmeasured performance scores.

## C. Learning and serving
PPO provides a clipped policy-gradient objective with repeated minibatch updates [6]. Generalized Advantage Estimation supplies a practical estimator for the delayed rewards of an episode [7]. Here, one RL step corresponds to one agent turn, so task completion and call cost can influence the same policy.

PagedAttention and vLLM address efficient key-value memory management at the serving layer [5]. Noesis does not modify those attention tensors. It operates at the message layer and uses a configurable prefix-cache cost simulator. This distinction prevents simulated reuse statistics from being mistaken for measured GPU memory or provider charges.

The project is positioned as an integrated experimental system, not a claim that PPO, prompt compression or caching is new by itself. Its central design choice is to expose cache economics to a small controller without changing the agent model's weights.

# III. PROBLEM FORMULATION
Let H(t) be the ordered history available before turn t, and let P contain the protected system, few-shot and task content. The controller receives an observation x(t) derived from H(t), the current prompt spans and the pricing profile. It selects a gate g(t) and, when the gate is EDIT, an operation a(t,i) for each eligible item i.

The memory engine produces an active history H′(t). The serialized input is S(P,H′(t)); its token IDs, not an informal concatenation of item text, determine the prompt count. The frozen model generates an action from this input, and ALFWorld supplies the next observation and terminal outcome.

The editable action set is {KEEP, COMPRESS, PRUNE}. Eligibility is part of the state contract. The policy cannot act on protected instructions, and COMPRESS is available only when the fixed compressor produces a valid shortening. Non-candidate items do not become candidates because the network assigns them a high score.

For a call with uncached input U, cache-read input R, cache-written input W and output O, the profile-based cost is
@equation C = p_in U + p_read R + p_write W + p_out O.  (1)
The counters follow the simulator's mode. In the automatic illustrative profile used here, new input is accounted through its configured write path. Costs are summed over actual model calls; a prompt rejected before inference adds no call cost.

The implemented reward is
@equation r(t) = −λ C(t)/Z + S(t) − Oᶠ(t).  (2)
Z is a positive calibration normalizer from full-history training episodes. S(t) is the terminal success reward and Oᶠ(t) is the optional overflow penalty. The cache variant uses the cache-adjusted meter, while the comparison variant uses a token-cost meter. Neither reward changes the frozen model's parameters.

The objective is sequential. An edit that reduces one prompt may change later action choices, the number of calls or prefix reuse. Consequently, a reduction in memory length is not sufficient evidence of lower episode cost. The evaluation keeps completion, cumulative tokens and cost together.

## A. A cache-priced decision boundary
An analytical example helps explain the distinction without adding a benchmark claim. Suppose that deleting an old observation removes d tokens but causes k otherwise reusable tokens to be processed at a more expensive input rate. Ignoring later calls for the moment, the edit trades the saving on d against the additional charge on k. Its sign depends on the read discount, the position of the edit and how long the changed prefix persists. The example is a decision argument, not a simulated Noesis trajectory.

This is why the policy receives both content-size signals and pricing signals. Age alone cannot reveal the value of an observation, and size alone cannot describe the effect on reuse. The gate provides a way to leave the entire prefix stable at a turn even when individual items could legally be shortened. Whether the learned policy exploits that freedom must be established from executed decisions.

The formulation also separates a constraint from an objective. The configured context limit is a per-call feasibility condition. The cost penalty is an episode-level preference. A policy may retain useful context while feasible, but crossing the limit terminates the current attempt rather than invoking a hidden cleanup procedure.

# IV. SYSTEM DESIGN
## A. Turn pipeline
Figure 1 is the print adaptation of Clearly P2. AgentEpisode owns the episode state and memory store; ControllerEnv exposes the loop to the learner. The policy returns a Decision rather than writing into the simulator. After memory execution, the serializer constructs the exact input and checks its size before model generation.

@figure p2
Fig. 1. Turn pipeline adapted from Clearly P2. The model response is metered before the generated action is executed in ALFWorld; overflow is detected before inference.
@end

The serializer takes instruction, few-shot content and active items. Its AgentPrompt carries messages, token IDs, protected-prefix count, memory count and per-item spans. The cost meter is called after generation, when output length is available. Assistant output and the subsequent environment observation are added as separate history items.

Terminal reasons are explicit: success, environment done, step limit, context overflow, budget violation or fatal error. The system does not truncate an oversized input behind the policy's back or repair an invalid operation into an apparently valid action.

## B. Memory operations and archive
Figure 2 adapts Clearly P4. A MemoryItem stores its current and original text, type, turn, tokenizer count, status and compression count. The active prompt view is separate from diagnostic provenance. Pruned originals are not available through an implicit retrieval channel.

@figure p4
Fig. 2. Memory lifecycle adapted from Clearly P4. An ineffective compression leaves the original unchanged; a pruned item is excluded from subsequent model input.
@end

The fixed rule-based compressor normalizes whitespace and removes a small list of filler words. Compression must return non-empty, changed text with a smaller configured tokenizer count. These are execution checks, not semantic guarantees. The outcome is still evaluated by task completion.

This separation gives operation traces a clear meaning. A failed COMPRESS is a failure with zero savings, not a successful edit whose benefit has been rounded away. The policy can be replaced while retaining the same memory engine, serializer and scorer.

## C. Controller observation and network
The observation schema uses 128 slots, 12 item features and 11 global features. Item features describe age, position, logarithmic token size, assistant/tool type, compression state and gain, instruction overlap, suffix share, token share, compressibility and candidate status. Instruction overlap is lexical Jaccard similarity, not simulator-labelled relevance.

Global features describe turn progress, context fill, previous cached fraction, read and write multipliers, cache mode, item fill, protected-prefix share and three budget-related entries. In the unconstrained observation path the latter default to zero. Identifiers map slots to memory objects but are not network inputs. The builder raises on capacity violations and non-finite features.

Each item is concatenated with globals to give 23 inputs to a width-128 encoder. Present-item mean and maximum pooling, together with globals, give 267 context inputs. Context feeds the gate and value heads; item embeddings concatenated with context feed the operation head. Validity masks remove illegal logits, and EDIT is masked when no candidates exist.

## D. Training and deployment
PPO uses a clip parameter of 0.2, four epochs, minibatches of 64 and learning rate 0.0003 in the reference configuration. The discount is 1.0 and the GAE parameter 0.95. Configured calibration uses 16 training tasks and update batches use 24 episodes. The saved checkpoint and its metadata, rather than the requested update target, identify the trained artefact.

Checkpoint metadata includes the model, tokenizer, schema, profile, normalizer, reward variant and loop settings. The live runner checks compatibility and exposes actual decisions and observations. The Docker runtime excludes the frozen model weights and uses mounted task and checkpoint assets with an external inference service.

## E. State isolation and validation
The protected prefix is constructed separately from editable history. Candidate masks are rebuilt from the current state rather than predicted by the network. The serializer rejects duplicate item identifiers and pruned inputs, and tokenizer support includes a prefix-stability check where available. These checks make serialization an explicit boundary between policy intent and model-visible content.

Episode state and simulator cache state belong to the current attempt. Evaluation must reset both rather than carrying history or discounted input from another task. Record ordering is similarly separated from worker completion order: an evaluation plan fixes the task–seed pairs, and results are associated with those pairs before aggregation.

These contracts are important for interpreting a small experiment. A high completion rate would be difficult to trust if one method accidentally saw another task's memory or a more favourable tokenizer. Noesis keeps the same inference and accounting interfaces across the reference and learned policies, while the method name identifies the policy that supplied the decision.

# V. EXPERIMENTAL METHODOLOGY
## A. Measured protocol
The measured sample consists of 15 ALFWorld valid_seen tasks evaluated with seeds 0, 1 and 2. Full history, cache-reward PPO and token-reward PPO each contribute 45 records, giving 135 records. The recorded model is Qwen/Qwen2.5-14B-Instruct-AWQ [8], decoding uses temperature 0, and the source revision recorded by the run is a32f6d1.

The study uses existing copied evaluation records. It does not perform a new final-test run or download a model for document preparation. The broader final-test configuration in the repository is not evidence that such a test was executed.

## B. Accounting and comparison
All methods share tasks, serialization, tokenizer, frozen model and outcome scoring. Pairs are aligned by task and evaluation seed. Cumulative prompt-token count is the sum of inputs across calls, not the maximum per-call prompt. Mean cost includes unsuccessful episodes as well as successful ones.

The local-vllm-illustrative profile assigns input and output base weights of 1.0 per million tokens, a 0.1 cache-read multiplier and a 1.0 write multiplier. Its cache block size is 16 and mode is automatic. The resulting values are normalized simulated units, not USD, measured vLLM hit rates or rental savings.

The repetitions have identical outcomes, token totals and edit behaviour. They therefore provide 15 distinct task outcomes, not 45 independent samples or three independently trained policies. Timing variation is not used to claim a speedup.

The analysis retains the important measurements: task completion, cumulative input tokens, turn dependence, cost components and edits. Optional balanced exploration is a separately labelled demonstration rule and has no batch results in this comparison.

## C. Provenance and metric checks
The source of each reported number is an episode record, not a model directory label or a UI screenshot. The analysis checks the number of methods and tasks, the successful outcomes and the equality of paired token and cost values before building the figures. The descriptive regression is fitted to distinct-task records; repeated seeds and tied methods do not create extra independent observations.

Cost components are retained rather than reconstructed from a single total. This makes it possible to check whether a claimed reduction came from fewer written tokens, more reuse or fewer generated tokens. The current profile supplies a controlled counterfactual cost environment. Matching it to a production provider would require a sourced profile and a separate validation against that provider's usage accounting.

Reported comparisons also retain unsuccessful attempts. Removing an overflow episode after seeing its outcome would change the task distribution and make a method appear cheaper for the wrong reason. The protocol instead reports its terminal reason and the calls made before termination.

# VI. RESULTS AND DISCUSSION
## A. Task execution and method comparison
All three arms solve 33 of 45 recorded episodes, or 11 of the 15 distinct tasks, giving 73.3% completion. Table I reports the shared result. The selected PPO controllers make no memory edits on this sample, so their input-token and cost totals coincide with full history.

@table TABLE I. MEASURED VALIDATION COMPARISON
Method | Success | Mean input tokens | Mean cost
Full history | 73.3% | 47,772.3 | 0.009061
Cache PPO | 73.3% | 47,772.3 | 0.009061
Token PPO | 73.3% | 47,772.3 | 0.009061
@end

The engineering interpretation is constructive but specific: the controller integration preserves observed task completion while using the common execution and accounting path. The records do not establish an editing-related saving or an advantage of one reward variant. Each arm has 12 context-overflow records, corresponding to four distinct tasks repeated across seeds; they remain in the denominator.

## B. Episode-level token behaviour
Mean cumulative prompt volume is 47,772.3 tokens. The median is 41,070, the 90th percentile 96,385 and the maximum 124,148. Figure 3 shows the distinct-task relation between turn count and cumulative prompt volume, collapsing repeated method/seed measurements.

@figure tokens
Fig. 3. Cumulative prompt input against episode turns for 15 distinct tasks. The fitted line describes the observed sample; points are not 135 independent task outcomes.
@end

The least-squares slope is 4,143.99 tokens per turn with R² = 0.9704. Its negative intercept is a descriptive fit over the observed range, not a possible negative prompt length. These results make an episode-level objective important: an apparent saving at one call could be offset by extra interaction later.

## C. Cost composition
Mean simulated cost is 0.0090607 units. Cache reads contribute 0.0043510, cache writes 0.0042619 and outputs 0.0004478. Figure 4 shows their approximately 48.0%, 47.0% and 4.9% shares.

@figure costs
Fig. 4. Mean episode cost components under the illustrative profile. Units are normalized simulator weights, not measured money spent.
@end

Mean cached input is 43,510.4 tokens, compared with 4,261.9 written-input tokens. The ratio of aggregate cached tokens to aggregate prompt tokens is 91.1%. The much smaller written portion contributes nearly as much simulated cost because reads receive a tenfold discount. This supports the motivation for a cache-aware objective, without attributing a saving to a policy that did not edit.

The aggregate ratio must not be substituted for an average of cached fractions computed at a different level. Similarly, cumulative episode input must not be confused with one request's context size. Keeping these definitions explicit makes the result interpretable across token and cost views.

@table TABLE II. WORKLOAD MEASURES AND THEIR UNITS
Measure | Observed value | Interpretation
Mean prompt input | 47,772.3 tokens | Sum across an episode
Median prompt input | 41,070 tokens | Median episode total
90th percentile input | 96,385 tokens | Episode-total percentile
Maximum prompt input | 124,148 tokens | Not a single-call context size
Mean output | 447.8 tokens | Generated total per episode
Cached-input ratio | 91.1% | Ratio of aggregate input counters
@end

Table II separates quantities that can otherwise look interchangeable in a dashboard. The maximum input total exceeds many individual-call limits because it accumulates repeated inputs. The output total is much smaller than cumulative input on this workload, which helps explain the modest output-cost share under equal base input/output weights.

## D. Implications and next evaluation
The system supplies a controlled setting for studying edit decisions: protected content is fixed, legality is enforced outside the policy and every arm shares the same accounting. That is valuable even before a method ranking emerges. It avoids attributing a different tokenizer, hidden truncation or a changed answerer to a memory policy.

The present validation sample is small, and the selected controllers' retention behaviour does not reveal the effect of active edits. The natural next step is a frozen evaluation over more tasks and independently trained controllers, with sliding-window, masking and cache-aware rule baselines. Real usage counters and deployment bills should be collected separately from simulated costs.

Exploration is another practical consideration. Gate and item heads begin with retention-favouring biases, and the fixed compressor only enables COMPRESS when it finds a genuine shortening. Both influence the experience collected during learning. A stronger compressor could expand that experience, but its latency and semantic effects would belong in the experimental comparison.

## E. Reproducibility and artefact use
The measured inputs are the three preliminary_valid15 JSONL collections, one for each arm. Every row identifies its task, seed, method, model, profile and source revision. The reporting build checks those identities and reconstructs its numerical figures from records rather than reading values from chart images. Original Clearly exports are retained separately from the print adaptations of P2 and P4.

A reader reproducing the analysis should first obtain the same record collection and then preserve the distinction between a repeated evaluation and a new training run. The model name is verified from the row content: a historical name embedded in a checkpoint directory is not a reliable description of the inference backend.

The records support inspection of this experiment without rerunning inference. Reproducing the live agent additionally requires compatible ALFWorld assets, the tokenizer revision, controller weights and a real model endpoint. Credentials and raw benchmark content are not placed in the paper or bundled into its figures. This separation makes the publication artefact lightweight while leaving the computational requirements explicit.

# VII. CONCLUSION
Noesis brings a hierarchical PPO memory controller, tokenizer-validated operations and cache-aware accounting into a real ALFWorld agent loop. The frozen language model remains responsible for acting; the controller governs eligible history without changing the task instruction or model weights. Its execution traces make memory state, model input and cost auditable.

The preliminary validation study reaches 73.3% task completion across all three compared arms. Token volume tracks episode length closely, while discounted cache reads and newly written input contribute almost equally to the declared simulated cost. The selected controllers retain history on this sample, so the measured outcome is a common completion and accounting result rather than a demonstrated pruning benefit.

The contribution is a working foundation for studying cache-priced memory control with clear experimental boundaries. Broader task coverage, active-edit trajectories, independent training seeds and provider-side measurements are the steps needed to establish the next efficiency claim.

# REFERENCES
@references
