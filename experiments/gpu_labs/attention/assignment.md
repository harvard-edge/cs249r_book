# Should this encoder change its attention kernel?

You maintain an encoder that scores complete documents. A teammate proposes replacing explicit attention with PyTorch's automatic scaled dot-product attention (SDPA). Should the team adopt it for short documents, long documents, both, or neither? Recommend a policy for one device and identify the observation that would reverse it.

Start with the [attention notebook](attention_bottleneck.ipynb). Volume I explains how a query combines values across an entire sequence, why materializing an intermediate costs time, and which conclusions survive a change in measurement scope. Read [Network Architectures, “Attention: Dynamic Processing”](../../../books/vol1/06_nn_architectures/06_nn_architectures.qmd#sec-network-architectures-attention-mechanisms-dynamic-pattern-processing-22df), [ML Frameworks, “The memory wall and kernel fusion”](../../../books/vol1/07_frameworks/07_frameworks.qmd#sec-ml-frameworks-execution-strategy-matters-memory-wall-1ce8), and [Benchmarking, “Benchmarking Granularity”](../../../books/vol1/12_benchmarking/12_benchmarking.qmd#sec-benchmarking-benchmarking-granularity-3855).

## Before timing

Enter a dated prediction in `PREDICTION`. Name the sequence length at which you expect automatic SDPA to clear the notebook's practical gain threshold, or predict that none will. Name an alternative explanation for a gain, such as fewer host launches. Choose a query block size and predict the direction of the change in peak allocation **and** in elapsed time. These can move in different directions.

Run this worksheet after the device configuration cell. It models the bytes in one explicit score tensor and in the largest tile of your query-blocked implementation. An eager calculation can also allocate scaled scores, probabilities, and outputs. Cache reuse and repeated reads affect device traffic separately.

```python
query_rows = 32  # chosen experimental input; use the same value in query_blocked
bytes_per_element = torch.empty((), dtype=DTYPE).element_size()
for tokens in LENGTHS:
    row_bytes = BATCH * HEADS * tokens * bytes_per_element
    print(tokens, "tokens; modeled full score bytes", tokens * row_bytes,
          "modeled score bytes per query block", min(tokens, query_rows) * row_bytes)
```

## Implement and compare

Complete `query_blocked` and enable `INCLUDE_STUDENT_VARIANT`. Split the queries into row blocks, attend to **all** keys and values for each block, and restore the original row order. Add a correctness case whose length leaves a partial final block. As a second check, set all queries and keys to zero and give only the last value row a nonzero entry. Derive each output row before running it. Which indexing error would that input expose?

Run the existing sweep. All arms get identical projected inputs, strides, shape, scale, precision, and device, with dropout disabled and gradients off. Preserve the notebook's CPU FP32 oracle, output dtype checks, and preset tolerances. Confirm that the oracle passes for every arm you compare. Keep any rejected backend or skipped shape in the record.

| Comparison | Question to answer |
| --- | --- |
| Explicit vs. query-blocked | Does reducing the largest score tile help enough to cover repeated launches and possible rereads of keys and values? |
| Automatic SDPA vs. forced math | Did switching APIs change the executing backend on this shape? Find its operator in the trace. |
| Automatic vs. Flash-only on eligible CUDA hardware | Does the observed dispatch support attributing this result to FlashAttention? Retain the runtime's reason if it rejects the request. |

Use the notebook's randomized paired rounds and synchronized, unprofiled wall times. Recompute the primary paired ratio and interval from `raw.csv` using its `paired_summary` function. Compare the interval with the predeclared threshold at the longest requested length. A missed threshold is a result. FlashAttention tiles keys as well as queries and updates softmax statistics as tiles arrive. Explain which intermediate your implementation still materializes and why its memory behavior could differ. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [FlashAttention paper](https://arxiv.org/abs/2205.14135)

## Follow the bytes

Annotate one explicit trace and its matched automatic trace. Identify an operator, its device, and the kernels it launches if visible. Identify where softmax occurs in each path, or mark it unresolved. Report incremental CUDA allocator peak in bytes when available. A live allocation measures capacity. The traffic question is how many bytes crossed the device-memory interface during the call.

On a qualified NVIDIA host, make a separate profiling copy of the notebook. Keep its definitions and configuration, omit the collection and results cells, and export the code as a Python script. Append the capture below. Run the script once per arm with `ARM=explicit` and `ARM=auto`. Use the same GPU, sequence length and cache policy for both. Keep synchronization and Q/K/V construction outside the named range.

```python
with torch.inference_mode():
    arm = os.environ["ARM"]
    method = variants()[arm]
    inputs = new_inputs(max(LENGTHS))
    with policy(arm):
        for _ in range(WARMUPS):
            method(*inputs)
        sync_device()
        with torch.cuda.nvtx.range("attention_call"):
            output = method(*inputs)
        sync_device()
```

Query the target GPU with `ncu --query-metrics-mode all`. Where it exposes the metrics below, use a separate report name for each arm. Record the Nsight version, command, replay and cache settings, and GPU model alongside both raw reports.

```sh
for arm in explicit auto; do
  ATTENTION_LAB_DEVICE=cuda ARM="$arm" ncu --nvtx --nvtx-include 'attention_call/' \
    --cache-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum \
    -o "attention-$arm" python profile_attention.py
done
```

Sum read and write bytes separately across **every** kernel in one call, including explicit softmax and scaling. Save the reduction code and its kernel rows. Report whether read bytes, write bytes and unprofiled latency support the same explanation. Reduced bytes alone cannot establish bandwidth saturation. If kernel-launch gaps dominate, point to a gap in the timeline. If counters are unavailable, label device traffic unresolved and name the metric you need. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## Transfer and assessment

Carry the decision into the existing encoder-block run. Check the attention input hashes and strides against the isolated run. Use the paired block times and a named event for surrounding work to explain what happened to the gain. Before a second run, the instructor assigns an unfamiliar sequence length or head width. Predict which part of the original explanation will survive, then test it. State what else a service owner must measure before changing deployment.

Submit the edited notebook, original and transfer evidence ZIPs, counter reports or the access limitation, and a short recommendation citing filenames, arms, and trace events. The grader checks that the code passes the tail and distinctive-value cases, reruns the student's reduction from raw records, and asks the student to explain one event on the unfamiliar shape. A correct decision to keep the baseline earns full credit. A pasted implementation alone supplies neither the prediction nor the explanation.

**Access and pilot qualification.** A laptop can run the edit, oracle, paired sweep, and transfer. The [checked-in Metal archive](example-metal-traces.zip) also supports an independent exercise in attribution. Find `aten::_scaled_dot_product_attention_math_for_mps` in its automatic-dispatch trace and recompute the interval from the CSV. For equal access to the CUDA counter exercise, course staff must first capture a matched pair on the classroom GPU, check the range selects the complete call, and distribute the reports and kernel rows with a manifest. Students without a GPU analyze those same reports and identify their provenance. Until that capture exists, grade the local timing, correctness, trace interpretation and proposed counter test. Record CUDA traffic as unmeasured.
