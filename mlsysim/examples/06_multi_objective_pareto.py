"""Compare batch sizes by modeled request latency and saturation throughput.

The optimizer tests each integer batch size and selects the largest one that
meets the latency target. The table reports sampled operating points and the
selected size. A point is Pareto-efficient among these candidates if no other
candidate offers at least as much throughput at no greater latency, with a
strict improvement in at least one of those quantities.
"""
import mlsysim
from mlsysim.solvers import BatchingOptimizer, ServingModel, TailLatencyModel


def main():
    print("Building Pareto Front: Llama-3 8B Inference on A100\n")

    model = mlsysim.Models.Language.Llama3_8B
    hardware = mlsysim.Hardware.Cloud.A100

    seq_len = 128
    arrival_rate_qps = 10.0
    sla_latency_ms = 20_000.0  # 20 second budget
    precision = "fp16"

    serving = ServingModel()
    tail = TailLatencyModel()

    # Search the integer batch sizes before selecting the rows to display.
    optimizer = BatchingOptimizer()
    result = optimizer.solve(
        model=model,
        hardware=hardware,
        seq_len=seq_len,
        arrival_rate_qps=arrival_rate_qps,
        sla_latency_ms=sla_latency_ms,
        precision=precision,
    )

    # Include the chosen size even when it falls between the sampled powers of two.
    points = []
    samples = {1, 2, 4, 8, 16, 32, 64, 128, 256}
    if result.is_feasible:
        samples.add(result.best_batch_size)
    for b in sorted(samples):
        srv = serving.solve(
            model, hardware,
            seq_len=seq_len, batch_size=b,
            precision=precision,
        )
        if not srv.feasible:
            continue

        service_latency = srv.ttft + srv.itl * (seq_len - 1)
        # The replica finishes a request every T/b, but each request takes T.
        request_ms = service_latency.m_as("ms")
        tl = tail.solve(
            arrival_rate_qps=arrival_rate_qps,
            service_latency_ms=request_ms / b,
            num_replicas=1,
        )
        if not tl.is_stable:
            continue
        p99_ms = request_ms + tl.p99_latency.m_as("ms") - request_ms / b

        # Saturation throughput at this batch size: how many sequences/sec
        # one replica could serve back-to-back (batch size / batch service time).
        sat_throughput = b * 1000.0 / service_latency.m_as("ms")

        points.append({
            "batch_size": b,
            "p99_latency_ms": p99_ms,
            "throughput_seq_per_s": sat_throughput,
            "feasible_under_sla": p99_ms <= sla_latency_ms,
        })

    if not result.is_feasible:
        print("No batch meets the request rate and latency target.")
        return

    print(f"Optimal Batch Size (≤ {sla_latency_ms/1000:.0f}s SLA): {result.best_batch_size}")
    print(f"Offered token rate at optimum:         {result.max_throughput:.1f} tokens/s")
    print(f"P99 latency at optimum:                {result.p99_latency:~.1f}\n")

    print("--- Sampled operating points (* = Pareto-efficient in this table) ---")
    print(f"{'Batch':<6} | {'P99 latency (ms)':<18} | {'Throughput (seq/s)':<20} | SLA")
    print("-" * 70)
    for p in points:
        marker = " <-- OPTIMAL" if p["batch_size"] == result.best_batch_size else ""
        dominated = any(
            q["p99_latency_ms"] <= p["p99_latency_ms"]
            and q["throughput_seq_per_s"] >= p["throughput_seq_per_s"]
            and (q["p99_latency_ms"] < p["p99_latency_ms"]
                 or q["throughput_seq_per_s"] > p["throughput_seq_per_s"])
            for q in points
        )
        if not dominated:
            marker += " *"
        sla_flag = "OK" if p["feasible_under_sla"] else "violates"
        print(
            f"{p['batch_size']:<6} | {p['p99_latency_ms']:<18.1f} | "
            f"{p['throughput_seq_per_s']:<20.1f} | {sla_flag}{marker}"
        )


if __name__ == "__main__":
    main()
