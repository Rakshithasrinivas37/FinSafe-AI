
import math
import statistics
import time

from backend.app.services.indicator_service import (
    extract_sensitive_information_requests,
)

BENCHMARK_MESSAGES = [
    "Hello. Your account is secure.",
    "Send your OTP immediately.",
    "Do not send your OTP.",
    "Send your OTP or share your PIN or reveal your password.",
    "Your bank will never ask you to share your OTP.",
    "Do not hesitate to send your OTP.",
    "Send your OTP. Share your PIN.",
    "Welcome to our bank. Thank you for banking with us.",
    "Do not send your OTP, but share your password.",
    "Your account will be blocked unless you provide your PIN.",
]

WARMUP_ITERATIONS = 10
BENCHMARK_ITERATIONS = 100


def calculate_percentile(
    values: list[float],
    percentile: float,
) -> float:

    sorted_values = sorted(values)

    index = math.ceil(
        percentile / 100 * len(sorted_values)
    ) - 1

    return sorted_values[index]


def warmup() -> None:

    for _ in range(WARMUP_ITERATIONS):
        for message in BENCHMARK_MESSAGES:
            extract_sensitive_information_requests(message)


def run_benchmark() -> None:

    latencies = []

    print("Warming up NLP pipeline...")
    warmup()

    print("Running benchmark...")

    benchmark_start = time.perf_counter()

    for _ in range(BENCHMARK_ITERATIONS):

        for message in BENCHMARK_MESSAGES:

            start_time = time.perf_counter()

            extract_sensitive_information_requests(message)

            end_time = time.perf_counter()

            latency_ms = (end_time - start_time) * 1000

            latencies.append(latency_ms)

    total_time = time.perf_counter() - benchmark_start

    total_messages = len(latencies)

    throughput = total_messages / total_time

    print("\nNLP PERFORMANCE BENCHMARK")
    print("=" * 50)

    print(f"Total messages: {total_messages}")
    print(f"Total execution time: {total_time:.4f} s")
    print(f"Average latency: {statistics.mean(latencies):.4f} ms")
    print(f"P50 latency: {statistics.median(latencies):.4f} ms")
    print(f"P95 latency: {calculate_percentile(latencies, 95):.4f} ms")
    print(f"P99 latency: {calculate_percentile(latencies, 99):.4f} ms")
    print(f"Minimum latency: {min(latencies):.4f} ms")
    print(f"Maximum latency: {max(latencies):.4f} ms")
    print(f"Throughput: {throughput:.2f} messages/sec")


if __name__ == "__main__":
    run_benchmark()
