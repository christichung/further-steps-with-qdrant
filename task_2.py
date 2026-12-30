import json
import time

from qdrant_client import QdrantClient, models

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "arxiv_papers"
QUERIES_FILE = "dataset/queries_embeddings.json"
K = 10

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60)


def load_queries(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def print_collection_info():
    info = client.get_collection(COLLECTION_NAME)
    print(f"Status: {info.status}")
    print(f"Points: {info.points_count}")
    print(f"Indexed vectors: {info.indexed_vectors_count}")
    print(f"Quantization: {info.config.quantization_config}")


def search(embedding, k, hnsw_ef=100, exact=False):
    """Run one search and return the ids found and the time taken in seconds."""
    start_time = time.perf_counter()
    points = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=k,
        with_payload=False,
        search_params=models.SearchParams(hnsw_ef=hnsw_ef, exact=exact),
    ).points
    elapsed = time.perf_counter() - start_time
    return {point.id for point in points}, elapsed


def warm_up(test_dataset, k, hnsw_ef=100):
    """Run one untimed pass over all queries so one-off costs don't affect the averages."""
    for embedding in test_dataset.values():
        search(embedding, k, hnsw_ef=hnsw_ef)


def evaluate(test_dataset, k, hnsw_ef, ground_truth):
    """Run one pass and return the average precision@k and ANN time in seconds."""
    precisions = []
    ann_times = []

    for query, embedding in test_dataset.items():
        ann_ids, ann_time = search(embedding, k, hnsw_ef=hnsw_ef)
        ann_times.append(ann_time)
        precisions.append(len(ann_ids & ground_truth[query]) / k)

    count = len(test_dataset)
    return sum(precisions) / count, sum(ann_times) / count


def evaluate_hnsw_ef(k, hnsw_ef_values, test_dataset):
    """Measure average precision@k and query time for each hnsw_ef value."""
    ground_truth = {}
    for query, embedding in test_dataset.items():
        ids, _ = search(embedding, k, exact=True)
        ground_truth[query] = ids

    warm_up(test_dataset, k, hnsw_ef=max(hnsw_ef_values))

    results = []

    for hnsw_ef in hnsw_ef_values:
        avg_precision, _ = evaluate(test_dataset, k, hnsw_ef, ground_truth=ground_truth)

        avg_times = []
        for _ in range(2):
            _, avg_time = evaluate(test_dataset, k, hnsw_ef, ground_truth=ground_truth)
            avg_times.append(avg_time)
        avg_query_time_ms = sum(avg_times) / len(avg_times) * 1000

        results.append({"hnsw_ef": hnsw_ef, "avg_precision": avg_precision, "avg_query_time_ms": avg_query_time_ms})

    return results


def main():
    test_dataset = load_queries(QUERIES_FILE)
    hnsw_ef_values = [10, 20, 50, 100, 200]

    print_collection_info()
    results = evaluate_hnsw_ef(K, hnsw_ef_values, test_dataset)
    for result in results:
        print(
            f"hnsw_ef={result['hnsw_ef']}: "
            f"precision@{K}={result['avg_precision']:.4f}, "
            f"time={result['avg_query_time_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
