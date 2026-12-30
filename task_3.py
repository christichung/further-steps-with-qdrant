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


def enable_quantization():
    """Turn on scalar quantization if needed and wait until the collection is green."""
    info = client.get_collection(COLLECTION_NAME)
    if info.config.quantization_config is None:
        client.update_collection(
            collection_name=COLLECTION_NAME,
            optimizer_config=models.OptimizersConfigDiff(),
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=False,
                ),
            ),
        )
        time.sleep(5)

    while client.get_collection(COLLECTION_NAME).status != models.CollectionStatus.GREEN:
        time.sleep(5)


def search(embedding, k, search_params):
    start_time = time.perf_counter()
    points = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=k,
        with_payload=False,
        search_params=search_params,
    ).points
    elapsed = time.perf_counter() - start_time
    return {point.id for point in points}, elapsed


def build_ground_truth(test_dataset, k):
    """Return {query: set of ids} from exact search on the original vectors."""
    search_params = models.SearchParams(
        exact=True,
        quantization=models.QuantizationSearchParams(ignore=True),
    )

    ground_truth = {}
    for query, embedding in test_dataset.items():
        ids, _ = search(embedding, k, search_params)
        ground_truth[query] = ids

    return ground_truth


def warm_up(test_dataset, k):
    """Run one untimed pass over all queries so one-off costs don't affect the averages."""
    search_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)
    )
    for embedding in test_dataset.values():
        search(embedding, k, search_params)


def evaluate_rescore(test_dataset, k, rescore, ground_truth):
    """Return the average precision@k and query time in ms for one rescore setting."""
    search_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(
            rescore=rescore,
            oversampling=2.0,
        )
    )

    precisions = []
    times = []

    for pass_number in range(3):
        for query, embedding in test_dataset.items():
            ids, elapsed = search(embedding, k, search_params)
            if pass_number == 0:
                precisions.append(len(ids & ground_truth[query]) / k)
            else:
                times.append(elapsed)

    avg_precision = sum(precisions) / len(precisions)
    avg_query_time_ms = sum(times) / len(times) * 1000
    return avg_precision, avg_query_time_ms


def main():
    test_dataset = load_queries(QUERIES_FILE)

    enable_quantization()
    print_collection_info()

    ground_truth = build_ground_truth(test_dataset, K)
    warm_up(test_dataset, K)

    for rescore in [False, True]:
        precision, time_ms = evaluate_rescore(test_dataset, K, rescore, ground_truth)
        print(f"rescore={rescore}: precision@{K}={precision:.4f}, time={time_ms:.2f} ms")


if __name__ == "__main__":
    main()
