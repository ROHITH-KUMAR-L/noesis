# 1. Introduction
## 1.1 Motivation
A language-model agent does not solve an interactive task in a single reply. It reads an instruction, chooses an action, examines the response and decides what to do next. A household task may require finding an object, opening a container and returning to a previously visited location. Earlier observations therefore matter, but not every line remains useful throughout the episode.

The straightforward solution is to send the entire conversation on every model call. This preserves information and gives a clear reference behaviour. It also repeats instructions and observations many times. As an episode grows, a memory decision becomes an engineering decision: should the agent keep a message, shorten it or remove it from its next prompt?

Token count alone does not settle that question. A serving system can reuse an unchanged prompt prefix, while an edit near the beginning can invalidate later cached content. A shorter prompt is therefore not automatically a cheaper sequence of requests. Noesis addresses this distinction by placing a small reinforcement-learning controller in front of a frozen language model.

## 1.2 Project objectives
The project has four practical objectives: implement a controller that decides both when and how to edit history; measure prompt cost using the exact serialized token sequence; preserve the task instructions and a diagnostic archive; and evaluate the system through a common ALFWorld protocol. These objectives connect reinforcement learning, natural-language processing and software-system design rather than treating them as separate demonstrations.

Only the controller learns. The agent model remains Qwen2.5-14B-Instruct-AWQ, reached through an OpenAI-compatible endpoint. Its weights are not updated by Noesis. This separation makes controller behaviour easier to inspect and permits the same inference model to serve all evaluated methods.

## 1.3 Scope and contributions
The delivered system includes a masked PPO controller, a memory engine with structured operation results, a tokenizer-aligned prompt serializer, a configurable prefix-cache simulator, episode-level evaluation records and a live inspection interface. The measured study covers 15 ALFWorld validation tasks, three evaluation seeds and three methods, giving 135 episode records.

The report develops the design first, then explains implementation and evaluation. Its central outcome is an operational, auditable context-management pipeline with 73.3% success on the selected validation tasks. The comparison is reported at the level supported by those records; it is not a claim of general benchmark leadership.
<!-- PAGE -->
# 2. Background and Related Work
## 2.1 Interactive language-model agents
ALFWorld aligns text-based household environments with embodied tasks [1]. In the text setting used here, an agent issues commands and receives descriptions of the resulting state. This is a useful setting for memory management because the agent may need an observation long after it first appears. An object location, an unsuccessful search or a container state can influence several later decisions.

ReAct interleaves reasoning and actions within language-model trajectories [2]. Its relevance to Noesis is the growing interaction history: successive action and observation messages become part of the evidence available to the next model call. Noesis does not introduce a new household-action policy. Instead, it changes the context presented to an existing frozen model.

## 2.2 Prompt compression
LLMLingua reduces prompts through a coarse-to-fine compression procedure [3]. LLMLingua-2 formulates task-agnostic prompt compression through data distillation and token classification [4]. Both establish prompt compression as a substantive research problem rather than a formatting operation.

Noesis works at a different decision boundary. It selects operations on complete history items and uses a fixed compressor when COMPRESS is available. The learned component decides whether an edit is appropriate; it is not a learned token-level compressor. This distinction keeps the action space small and separates the effects of choosing an edit from the effects of generating a new representation.

Shorter text is not assumed to preserve meaning. The memory engine verifies that compression actually reduces the configured tokenizer count, but downstream task success remains the check on usefulness. A legally compressed message can still omit information the agent needs.

## 2.3 Prefix reuse and serving systems
The vLLM work introduces PagedAttention for efficient management of attention key-value memory [5]. Noesis operates above that serving layer: it edits serialized messages rather than attention tensors. Its cache simulator models reuse under a declared pricing profile, while the language model performs real inference.

The two layers should not be conflated. A simulated cached-token counter is not a measurement of physical cache occupancy or GPU time. The project keeps those meanings distinct so that a repeatable cost experiment can be interpreted without inventing a hardware-efficiency result.
<!-- PAGE -->
# 2. Background and Related Work (continued)
## 2.4 Reinforcement learning for context decisions
Proximal Policy Optimization alternates environment interaction with updates to a clipped policy objective [6]. This is appropriate for Noesis because the controller receives delayed feedback: the value of retaining an observation may become apparent only when the task ends. Generalized Advantage Estimation provides the advantage estimates used during PPO updates [7].

The controller's environment is the agent loop itself. One controller action is followed by memory execution, one model call and one simulator step. Its reward combines task completion with the cost accumulated at that turn. This is a sequential decision problem, not a supervised classification task with a known correct retention label.

## 2.5 Comparison of context-management choices
@table Table 2.1: Conceptual comparison of context-management strategies; not a performance ranking.
Strategy | Main decision | Strength | Trade-off
Full history | Retain all history | Simple, information-preserving reference | Repeated context can grow
Sliding window | Retain recent items | Predictable size and little policy overhead | Older evidence can disappear
Observation masking | Replace selected tool observations | Retains more action structure | Mask timing affects available evidence
Prompt compression | Shorten text representations | Can preserve more content than deletion | Compression may lose task-relevant detail
Noesis PPO | Learn edit timing and item operations | Explicit masks and cache-priced feedback | Needs representative training trajectories
@end

Table 2.1 explains the design space. It does not attach benchmark scores to methods that were not evaluated in the measured three-arm study. Full history, cache-reward PPO and token-reward PPO are the empirical comparison in this report.

## 2.6 Positioning of Noesis
The contribution is the integration of a lightweight hierarchical policy with exact prompt accounting and an inspectable memory engine. A gate distinguishes leaving the prompt unchanged from selecting per-item operations. Pricing multipliers and cached-prefix information are inference-available features, making cache economics visible at the policy interface.

This report does not claim that PPO, compression, edit timing or prompt caching is new in isolation. Nor does it claim that a smaller prompt must improve completion. The research question is narrower: can a controller over a frozen agent learn useful memory decisions when its objective reflects cache-adjusted cost rather than raw token volume? The current implementation provides the machinery to study that question under a consistent experimental contract.
<!-- PAGE -->
# 3. Software Requirement Specification
## 3.1 Software and execution requirements
@table Table 3.1: Components used by the implemented Noesis system.
Layer | Component | Role
Runtime | Python 3.11; package memory_rl | Agent loop, memory and evaluation
Learning | PyTorch and NumPy | Controller network, rollouts and PPO
Language model | Qwen2.5-14B-Instruct-AWQ | Frozen action-generating model
Serving | OpenAI-compatible endpoint; vLLM deployment | Real inference outside the controller
Environment | ALFWorld text environment | Task reset, action execution and outcomes
Tokenization | Hugging Face tokenizer and chat template | Serialized token IDs and spans
Interface | FastAPI backend and built web interface | Live episode inspection
Packaging | Docker and Docker Compose | Controller/UI runtime with external assets
@end

The model card identifies the selected Qwen checkpoint and its tokenizer family [8]. A GPU serving host is needed for live inference, but the controller and reporting tools do not require the model weights on the report-authoring machine. Exact hardware, driver versions and serving throughput are not inferred from the model name.

## 3.2 Functional requirements
The system must reset a selected task, protect its instruction, construct an observation from inference-available state and obtain a legal controller decision. The memory engine must execute KEEP, COMPRESS or PRUNE and return a structured result. Serialization must include active history in order and exclude pruned items. Every model call must be accounted for, followed by the actual environment transition.

Evaluation must record outcomes, token totals, cost components, edits and protocol identity. The live interface must distinguish a checkpoint's recommendation from any separately enabled demonstration rule. Browsing the interface alone must not start inference.

## 3.3 Quality requirements
Reliability depends on finite episode horizons, explicit terminal reasons and rejected invalid actions. Reproducibility depends on saved configuration, seeds, tokenizer identity and method labels. Confidentiality requires credentials and raw task content to remain outside version control. Maintainability requires policy decisions, operation execution and cost accounting to remain separate modules.

The main accounting invariant is simple: total prompt tokens describe the full serialized model input, not merely the editable memory. The system must not silently truncate an oversized prompt and then report it as full history or as a successful memory edit.
<!-- PAGE -->
# 4. System Architecture and Data Flow
## 4.1 The turn-level pipeline
Figure 4.1 presents the turn pipeline adapted from Clearly panel P2. It is redrawn for print, retaining the original stages while making the serialized-input check explicit. The controller acts before inference; the cache meter is charged after the response is available.

@figure p2
Figure 4.1: Turn-level pipeline, adapted from Clearly P2. Model generation precedes cost accounting; an oversized serialized input terminates before inference.
@end

## 4.2 Responsibilities and interfaces
AgentEpisode owns the current episode, turn counter, memory store and meters. ControllerEnv exposes that loop as an RL environment. The policy receives ControllerState and returns a Decision; it does not write directly into the prompt or the simulator.

The serializer receives the instruction, few-shot content and active memory items. Its AgentPrompt contains messages, token IDs, protected-prefix tokens, memory tokens and token spans. The generated response is metered, appended as an assistant item and sent to the environment. The resulting observation becomes a tool-result item for the next turn.

The figure is an execution view, not a network deployment diagram. It deliberately omits transport ports and optional demonstration features so that the relationship between memory decisions and model inputs remains clear.
<!-- PAGE -->
# 4. System Architecture and Data Flow (continued)
## 4.3 Memory lifecycle
Figure 4.2 adapts Clearly panel P4 into a print-sized lifecycle. An active item is either retained, shortened through a valid compression or removed from the active prompt. The archive is a diagnostic view, not an alternative source the agent can retrieve.

@figure p4
Figure 4.2: Memory-item lifecycle, adapted from Clearly P4. Compression failures preserve the original; pruning removes the item from subsequent prompts while retaining diagnostic evidence.
@end

## 4.4 Protected content and provenance
The system instruction, task instruction and few-shot content are constructed outside the editable history. They are therefore not candidates for COMPRESS or PRUNE. The policy cannot trade away the question it is meant to solve.

A memory item contains its identifier, current text, original text, tokenizer count, turn index, type, status and compression count. Provenance records track operations without making simulator labels available to the policy. Metadata rejects designated simulator-only fields at construction.

## 4.5 Why the separation matters
The policy proposes an operation; the engine checks whether it is legal and useful under the operation contract. This prevents a controller from reporting token savings for an empty, unchanged or non-shorter result. It also makes policies interchangeable: a full-history reference and a PPO controller can share exactly the same serializer, environment and accounting code.
<!-- PAGE -->
# 5. Controller Design
## 5.1 Observation schema
The controller uses the schema memory-ctrl-v2-128. Each episode state is represented by up to 128 item slots, 12 features per item and 11 global features. A present-item mask distinguishes real slots from padding; an operation mask states which actions each candidate permits.

@table Table 5.1: Item-level controller features, grouped by purpose.
Purpose | Features
Time and position | age; position
Size and prompt contribution | log_tokens; token_share; suffix_share
Message role | is_assistant; is_tool_result
Compression state | is_compressed; compression_gain; can_compress
Task relevance proxy | instruction_overlap
Eligibility | is_candidate
@end

Instruction overlap is a lexical Jaccard measure, not a gold relevance label. Suffix share measures the portion of the serialized prompt beginning at an item's span, which helps expose how far an edit may disturb prefix reuse. Several normalized features are clipped to bounded ranges before entering the network.

## 5.2 Global context
The global vector contains turn progress, context fill, the last cached fraction, cache-read multiplier, half the cache-write multiplier, cache-mode indicator, item fill and protected-prefix share. Three additional entries carry budget normalization, budget remaining and cap headroom; they default to zero in the unconstrained observation path.

These are inference-available signals. Task answers, expert plans and pre-termination success labels do not belong in the observation. Item identifiers map network slots back to memory objects for execution and diagnostics; they are not learned numeric features.

## 5.3 Validity and capacity
The observation builder checks capacity rather than discarding old history to fit the tensor. An unsupported horizon or too many active items raises an error. It also rejects non-finite feature values.

The action space is ordered KEEP, COMPRESS, PRUNE. An item can be present without being a candidate. When no eligible candidate exists, EDIT is masked at the gate. This preserves a useful distinction between representing history and allowing the controller to modify it.
<!-- PAGE -->
# 5. Controller Design (continued)
## 5.4 Hierarchical network
The item encoder concatenates each 12-dimensional item vector with the 11 global features, producing a 23-dimensional input. Two hidden layers use width 128. Mean and maximum pooling over present items produce a history summary; concatenating these pooled vectors with the globals gives a 267-dimensional context input.

The context representation feeds a two-output gate head and a value head. Each item embedding is concatenated with context for the three-operation item head. Illegal operations are assigned a large negative logit. Non-candidate slots receive a safe dummy KEEP distribution that is excluded from the decision's relevant log probabilities.

## 5.5 Reward definition
The per-turn reward follows the implemented decomposition:
@equation r(t) = −λ C(t) / Z + S(t) − O(t)
Here C(t) is the selected cost meter, Z is a positive full-history calibration normalizer, S(t) is the terminal success reward and O(t) is the configured context-overflow penalty. The cache variant uses the cache-adjusted call cost; the token variant uses the token-cost meter. Their model and action interfaces remain the same.

The ALFWorld configuration requests 16 training tasks for calibration. The reusable calibration helper has a default of 32 when no explicit task list is passed. Calibration belongs to training data, not to the held-out task set. The default success reward is 1.0 and the default additional overflow penalty is 0.0.

## 5.6 PPO optimization
PPO uses a clipped likelihood-ratio objective [6], advantage estimates [7], a value loss and an entropy term. The reference configuration sets a clip parameter of 0.2, four epochs, minibatch size 64, learning rate 0.0003, discount 1.0 and GAE parameter 0.95. A 24-episode update batch is configured.

These are configuration values, not evidence that every requested training update completed. The measured checkpoint history is preliminary. Initial gate and item biases encourage retention; initialization and exploration should therefore be interpreted together when examining later edit behaviour.
<!-- PAGE -->
# 6. Implementation
## 6.1 Memory engine
The engine separates operations from policy selection. KEEP succeeds without changing text. COMPRESS calls a fixed compressor and checks its output against the original under the configured tokenizer. PRUNE changes the item's active status and removes its token contribution from the next serialized prompt.

The rule-based compressor normalizes whitespace and removes a small fixed set of filler words. It does not rewrite identifiers, numbers or punctuation inside words. It is intentionally modest: a learned policy should not receive credit for a sophisticated summarizer hidden inside its operation implementation.

An unsuccessful compression returns a failure with the unchanged item. Its active-token savings remain zero. This makes operation traces useful for debugging and avoids a misleading success-shaped result. Repeated compression is also controlled through candidate validity in the agent loop.

## 6.2 Serialization and token spans
AgentPromptSerializer builds protected messages first, then renders each active item in order. Assistant messages retain the assistant role; tool results are represented as user-role observation messages. It stores each item's token interval and returns both memory and full-prompt counts.

The serializer rejects duplicate IDs and pruned inputs. It verifies supported tokenizer prefix stability where that facility is available, and memoizes unchanged rendered messages. Memoization reduces repeated tokenization work; it does not change what is counted or make removed content available to inference.

## 6.3 Cost accounting
The prefix-cache simulator compares the exact serialized sequence with reusable cache state. A CallCost separates uncached input, cache reads, cache writes and generated output. Cache TTL, block size, minimum cacheable length and mode come from a pricing profile.

The local-vllm-illustrative profile uses normalized input and output weights of 1.0 per million tokens, a cache-read multiplier of 0.1, a cache-write multiplier of 1.0, block size 16 and automatic mode. Those weights provide a repeatable objective, not a measured rental bill.

## 6.4 Failure handling
Context overflow is checked before generation. Invalid decisions raise rather than being silently repaired. The environment has explicit success, environment-done, step-limit, context-overflow, budget-violation and fatal-error terminal categories. This makes unsuccessful runs inspectable and prevents a changed execution path from masquerading as the original policy.
<!-- PAGE -->
# 6. Implementation (continued)
## 6.5 Training workflow and checkpoints
Training begins with environment construction and calibration. Rollout collection then alternates with PPO updates. Validation selects a checkpoint using the configured objective, while last and recovery artefacts support resuming interrupted work. The model-serving process is separate from the controller optimizer.

The configuration file describes a 120-update target and a validation interval of ten updates. The repository documents the completed sweep as preliminary and single-seed, with runs reaching up to ten updates. This report therefore describes the implemented training mechanism separately from the amount of training established by the retained evidence.

Checkpoint metadata records the reward variant, cost multiplier, normalizer, pricing profile, seed, model identity, tokenizer, observation schema and loop configuration. A loading path can verify compatibility before a live episode. Reusing the same schema name without checking its dimensions would make a checkpoint difficult to trust.

## 6.6 Live demonstration
The web interface lets a user choose a validation task and a saved PPO controller, then explicitly start a real episode. Each completed turn exposes the generated action, the actual environment observation, memory decisions and accounting values. This is an inspection tool, not a pre-recorded success animation.

Only one live episode runs at a time to avoid resource contention. A stop request takes effect after an in-flight inference call returns. The runner checks model, tokenizer and saved-loop compatibility and does not expose the final test split for browsing.

## 6.7 Optional exploration mode
A separately labelled demonstration mode can add an automatic edit rule when prompt fill reaches a threshold. That rule is not retraining and is not an unchanged PPO decision. The interface preserves both the original recommendation and the executed choice.

No batch evaluation records for that mode are used in this report. Keeping it separate is important: showing COMPRESS or PRUNE during an interactive demonstration does not establish that the trained controller learned those choices.

## 6.8 Reproducible outputs
The evaluation layer writes one JSON object per episode and summaries computed from those rows. Analysis should begin with these records, not with screenshots or directory names. In particular, checkpoint-directory labels can be historical; the recorded inference model is the authority for the measured experiment.
<!-- PAGE -->
# 7. Experimental Methodology
## 7.1 Measured task set and protocol
The study uses the copied preliminary_valid15 evaluation outputs: 15 ALFWorld valid_seen tasks, evaluation seeds 0, 1 and 2, and three methods. Each method has 45 records, producing 135 records overall. This is validation evidence, not the final valid_unseen test evaluation.

@table Table 7.1: Protocol used by the measured comparison.
Setting | Value
Environment | ALFWorld text tasks; valid_seen
Distinct tasks | 15, shared by all methods
Evaluation seeds | 0, 1, 2
Methods | full_history; ppo_cache; ppo_token
Records | 45 per method; 135 total
Recorded inference model | Qwen/Qwen2.5-14B-Instruct-AWQ
Decoding | Temperature 0
Pricing | local-vllm-illustrative; normalized simulated cost
Recorded source revision | a32f6d1
@end

## 7.2 Fair comparison and aggregation
All arms use common tasks, a frozen answerer, tokenizer, serializer and scoring rules. Comparisons are paired by task ID and evaluation seed. Success is the terminal task outcome, while token and cost totals sum the calls that were actually made within an episode.

The three seeds reproduce the same task outcomes, token totals and edit behaviour in the retained records. They are repeated evaluations, not three independently trained models or 45 independent tasks. The effective task sample is 15. Small differences in recorded elapsed time are not treated as evidence of an algorithmic speedup.

## 7.3 Metrics and evidence selection
The main report keeps four measurements: task completion, cumulative prompt-token volume, simulated cost composition and the relationship between episode turns and token volume. Memory-edit counts accompany the method comparison because they explain whether observed differences can be attributed to editing.

Latency, malformed actions and unsuccessful environment actions remain in the source records but are not promoted into separate headline figures. This keeps the presentation focused. No graph of hypothetical PPO improvements is included, and no unmeasured context-management method receives an experimental score.
<!-- PAGE -->
# 8. Results and Analysis
## 8.1 Task completion
Each arm solved 33 of its 45 recorded episodes, corresponding to 73.3% success. Because repeated seeds produce identical task-level outcomes, this is also 11 of the 15 distinct tasks. Figure 8.1 reports the common result without visually implying an ordering between tied methods.

@figure success
Figure 8.1: Measured ALFWorld validation success. Each method solves 11 of 15 distinct tasks (33 of 45 repeated evaluations); all bars represent the same measured completion rate.
@end

@table Table 8.1: Measured three-arm comparison.
Method | Success | Mean prompt tokens | Mean cost units | Memory edits
Full history | 73.3% | 47,772.3 | 0.009061 | 0
Cache-reward PPO | 73.3% | 47,772.3 | 0.009061 | 0
Token-reward PPO | 73.3% | 47,772.3 | 0.009061 | 0
@end

Table 8.1 shows that the controller integration preserved the observed full-history completion rate. The selected controllers retained history throughout this sample, so cost and token totals also coincide. This is an integration and retention result; it does not establish an editing-related saving.

The records also make termination visible: each method has 12 context-overflow records, representing four distinct tasks repeated across seeds. They are included in the denominator rather than removed after evaluation. Noesis therefore reports completion on the full selected task set, not only on episodes that stayed within the active context limit.
<!-- PAGE -->
# 8. Results and Analysis (continued)
## 8.2 How context grows during an episode
The mean cumulative prompt-token count is 47,772.3 per recorded episode. The median is 41,070, the 90th percentile is 96,385 and the maximum is 124,148. These are sums across model calls. They are not the size of a single prompt and should not be compared directly with a model's per-call context window.

@figure tokens
Figure 8.2: Cumulative prompt-token volume against episode turns for the 15 distinct tasks. Repeated method/seed observations are collapsed; the fitted line is descriptive, not a causal estimate.
@end

## 8.3 Interpretation of the relationship
The descriptive least-squares fit has slope 4,143.99 prompt tokens per turn and R² = 0.9704. Longer trajectories account for much of the variation in cumulative token volume on this sample. The association is useful operationally: a memory policy needs to be judged on the entire trajectory, since an edit that causes extra actions may offset a shorter individual prompt.

The fitted intercept is approximately −17,426.5 tokens. It is a statistical intercept over the observed task range, not a physical prediction of negative prompt size. The line is not extrapolated to zero-turn episodes.

This analysis supports the project's emphasis on sequential accounting. It does not prove that compression causes shorter trajectories, nor that any particular observation can be removed safely. Those questions require episodes with actual executed edits and a controlled comparison.
<!-- PAGE -->
# 8. Results and Analysis (continued)
## 8.4 Cache-adjusted cost
The mean simulated episode cost is 0.0090607 normalized units. Cache reads contribute 0.0043510, cache writes 0.0042619 and output tokens 0.0004478. Figure 8.3 separates those contributions instead of presenting one opaque total.

@figure costs
Figure 8.3: Composition of the mean simulated episode cost under local-vllm-illustrative. Values are normalized cost units, not USD or measured GPU expenditure.
@end

## 8.5 Why token volume and cost need separate views
Cached input accounts for 43,510.4 tokens in the mean episode, while written input accounts for 4,261.9. Under the declared ten-to-one read/write weighting, the smaller written portion contributes almost as much cost as the much larger cached portion. Cache reads represent approximately 48.0% of the total cost and cache writes 47.0%; output contributes about 4.9%.

The ratio of aggregate cached-input tokens to aggregate prompt tokens is approximately 91.1%. This ratio is calculated from token totals. An average of per-call or per-episode cached fractions is a different statistic and is not substituted for it.

The cost split illustrates the design motivation without claiming a policy benefit: changes to reusable input can matter disproportionately under a discounted-prefix profile. Actual provider charges, physical cache hits and GPU rental costs would need their own measurements. The profile's illustrative flag is therefore retained in the interpretation.

## 8.6 Per-episode versus per-success cost
An episode cost includes both successful and unsuccessful attempts. Dividing total cost by successful attempts gives a different workload metric. It is not used to obscure the common completion rate or to remove unsuccessful runs. For a method with no successes, that derived quantity would be undefined rather than zero.
<!-- PAGE -->
# 8. Results and Analysis (continued)
## 8.7 What the current outcomes establish
The strongest result is that the complete controller path runs against a real frozen model and environment under a shared evaluation protocol. The system captures every decision boundary: which history was available, which operations were legal, what prompt was serialized, what inference was performed and how the outcome was classified.

The 73.3% completion rate demonstrates useful task execution on the selected validation sample. The token analysis shows why cost should be accumulated across the episode. The cost breakdown makes the assumed cache economics explicit. Together these outcomes make Noesis a practical platform for evaluating memory-management policies rather than a diagram-only proposal.

The method comparison is deliberately precise. The evaluated checkpoints make no memory edits and match full history on the recorded outcome, token and simulated-cost metrics. Consequently, the present evidence does not separate cache-reward PPO from token-reward PPO on editing effectiveness. The implementation supports that experiment, but the result cannot be supplied by the architecture alone.

## 8.8 Design implications
Retention can be a sensible action when earlier observations remain useful or when edits would disturb cheap cached input. However, a zero-edit trajectory cannot by itself demonstrate that the policy identified an optimal trade-off. Exploring edit timing and task sensitivity requires additional trajectories, not a stronger adjective attached to the same measurement.

A useful next evaluation would freeze checkpoint selection on validation, compare independently trained seeds and include active rule-based context managers under the same tokenization and cost model. Task-level uncertainty should then be computed over distinct tasks, retaining repeated seed observations inside their task groups.

## 8.9 Evidence boundaries
The measured task set is small and validation-based. The cost profile is simulated. The retained evaluations do not measure a final test benchmark, a provider bill or a guaranteed latency benefit. The separate balanced-exploration interface mode is not included as learned behaviour.

These boundaries leave the principal engineering achievement intact: a working, instrumented cache-aware learning interface whose outputs can be checked against real episode records. They also identify exactly which further experiment would turn a plausible design mechanism into a demonstrated efficiency result.
<!-- PAGE -->
# 9. Deployment, Verification and Reproducibility
## 9.1 Deployment model
The native deployment keeps the existing inference service separate from the web application. The controller runtime loads compatible saved weights and uses an already available tokenizer and dataset. The Docker image packages the CPU controller runtime, ALFWorld adapter and built interface; it does not bundle or serve the frozen model.

Docker Compose uses host networking on the intended Linux GPU host to reach the loopback inference endpoint. Dataset, configuration and checkpoint mounts are read-only, while the tokenizer cache is separately mounted. This avoids copying large mutable research assets into every image layer.

## 9.2 Verification responsibilities
@table Table 9.1: Verification contracts relevant to the reported system.
Contract | Required check
Compression | Empty, unchanged and non-shorter outputs fail without mutation
Pruning | Archived items are absent from serialized model input
Protected content | Instructions and task text are not action candidates
Observation safety | Simulator labels do not enter policy features or metadata
Accounting | Full serialized tokens and cost components agree with traces
Episode lifecycle | Reset isolation, finite horizon and explicit terminal reasons
Checkpoint loading | Model, tokenizer, schema and loop compatibility
@end

These are test responsibilities and implementation contracts, not a newly measured aggregate test score. This report does not reproduce a test count from another project's reference document. Dataset integration and live inference require their own configured assets and explicit execution.

## 9.3 Reproduction and artefact identity
The reported analysis reads the preliminary_full_history_valid15, preliminary_ppo_cache_valid15 and preliminary_ppo_token_valid15 record sets. Their rows identify inference model Qwen/Qwen2.5-14B-Instruct-AWQ, pricing profile local-vllm-illustrative and source revision a32f6d1.

Reproduction should preserve those record identities, task IDs and tokenizer settings before changing a reward weight. Generated plots must be rebuilt from records, while raw data, credentials and checkpoints remain outside git. The final evaluation command must not be run simply to regenerate this report; that would be a new experiment with a different evidentiary status.
<!-- PAGE -->
# 10. Conclusion and Future Work
## 10.1 Conclusion
Noesis implements cache-aware memory management as a control problem around a frozen language-model agent. A hierarchical PPO policy chooses whether to edit and, when editing is permitted, which eligible items to keep, compress or prune. The memory engine enforces those choices, the serializer determines the exact model input and the cost simulator accounts for prefix reuse under an explicit pricing profile.

This separation is the project's main technical strength. A policy cannot claim a saving unless the memory operation succeeds. A diagnostic archive cannot silently re-enter the prompt. A smaller editable-memory block cannot be mistaken for a smaller full input. These choices turn the memory manager into something that can be inspected, tested and compared fairly.

The measured ALFWorld validation study contains 135 records across three methods and 15 distinct tasks. Every method attains 73.3% completion. The analysis reports a mean cumulative prompt volume of 47,772.3 tokens and a mean simulated cost of 0.0090607 normalized units. The shared retention behaviour explains the equal method-level results.

## 10.2 Future work
The immediate research priority is a broader, frozen evaluation with independently trained controllers and actual edit trajectories. A comparison against sliding windows, observation masking and cache-aware rules would reveal whether learned timing adds value beyond simple retention policies.

A second direction is pricing robustness. Training across read discounts, write premiums and cache modes could test whether one policy adapts its editing behaviour to the cost environment rather than specializing to one profile. Real provider-usage measurements would then connect the simulated objective to a deployment-specific bill.

A third direction is better compression. A stronger fixed compressor could expand the set of items for which COMPRESS is legal, but it would also introduce preprocessing cost and possible semantic loss. Those costs belong in the comparison rather than outside it.

The project closes with a concrete foundation: real interactive execution, a reusable controller interface, precise accounting and traceable results. Its next gains should come from stronger experiments on that foundation, not from changing the meaning of the measurements already obtained.
<!-- PAGE -->
# 11. References
The references below support the methods, benchmark and model used in this report. Noesis measurements are documented separately in Appendix A.

@references

## Bibliographic note
Entries [1]–[7] were checked against the corresponding arXiv bibliographic records. Entry [8] is the official model repository. Prior-work results are not reproduced as if they were measured in Noesis. Table 2.1 is a conceptual comparison, and Figures 8.1–8.3 use only the local evaluation records.
<!-- PAGE -->
# Appendix A. Artefact and Metric Guide
## A.1 Measured source files
@table Table A.1: Sources of the reported measurements and diagrams.
Artefact | Purpose
preliminary_full_history_valid15/records.jsonl | Full-history evaluation rows
preliminary_ppo_cache_valid15/records.jsonl | Cache-reward PPO evaluation rows
preliminary_ppo_token_valid15/records.jsonl | Token-reward PPO evaluation rows
detailed15/detailed_stats.json | Previously generated aggregate cross-check
Clearly panel P2 | Source of the print-adapted turn pipeline
Clearly panel P4 | Source of the print-adapted memory lifecycle
@end

The three record directories reside under results_from_vm. The aggregate file resides under comparison_artifacts. The document build reads the JSONL rows directly and checks the main totals against the aggregate before creating its result figures.

## A.2 Reading the metrics correctly
Success is the fraction of task attempts ending successfully. Prompt-token total is the sum of serialized input tokens across actual model calls. Cached-token total describes the simulator's input reuse, not measured hardware hits. Cost total is the sum of its components under the selected profile. Edits count executed memory changes; a KEEP recommendation is not an edit.

The 45 evaluations per method contain three repetitions of 15 tasks. They should be cited as 45 recorded evaluations over 15 distinct tasks, never as 45 independent task samples or three independently trained controllers. Timing values may vary even when action and token outcomes agree.

## A.3 Diagram adaptation and document use
Only Clearly P2 and P4 are used as architecture sources. Their print adaptations retain the turn sequence and item-operation boundaries but shorten small annotations for readability. Exact function signatures and feature dimensions are explained in the surrounding text rather than inferred from schematic labels.

Both documents use editable text, inline images and explicit figure captions. The report contents and figure/table lists correspond to the delivered pagination. If substantial text is added later, those page references should be checked again after export. Signature lines on the certificate are left blank for the authorized faculty and examiners.
