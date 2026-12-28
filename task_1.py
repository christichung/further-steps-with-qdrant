import json
import time

from qdrant_client import QdrantClient, models

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "arxiv_papers"
QUERIES_FILE = "dataset/queries_embeddings.json"
K = 10
WARMUP_QUERIES = 5

# The first searches after a quiet period can take longer than the default 5 s timeout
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


def search(embedding, k, exact):
    """Run one search and return the ids found and the time taken in seconds."""
    start_time = time.perf_counter()
    points = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=k,
        with_payload=False,
        search_params=models.SearchParams(exact=exact),
    ).points
    elapsed = time.perf_counter() - start_time
    return {point.id for point in points}, elapsed


def warm_up(test_dataset, k):
    """Run a few untimed searches so one-off costs don't affect the averages."""
    for embedding in list(test_dataset.values())[:WARMUP_QUERIES]:
        search(embedding, k, exact=True)
        search(embedding, k, exact=False)


def evaluate(test_dataset, k):
    """Return the average precision@k, ANN time and exact k-NN time."""
    precisions = []
    ann_times = []
    knn_times = []

    for embedding in test_dataset.values():
        knn_ids, knn_time = search(embedding, k, exact=True)
        ann_ids, ann_time = search(embedding, k, exact=False)

        knn_times.append(knn_time)
        ann_times.append(ann_time)
        precisions.append(len(ann_ids & knn_ids) / k)

    count = len(test_dataset)
    return sum(precisions) / count, sum(ann_times) / count, sum(knn_times) / count


def result_formatting(k, avg_precision, avg_ann_time, avg_knn_time):
    print(f'Average precision@{k}: {avg_precision:.4f}')
    print(f'Average ANN query time: {avg_ann_time * 1000:.2f} ms')
    print(f'Average exact k-NN query time: {avg_knn_time * 1000:.2f} ms')


def main():
    test_dataset = load_queries(QUERIES_FILE)
    print_collection_info()
    warm_up(test_dataset, K)
    avg_precision, avg_ann_time, avg_knn_time = evaluate(test_dataset, K)
    result_formatting(K, avg_precision, avg_ann_time, avg_knn_time)


if __name__ == "__main__":
    main()
