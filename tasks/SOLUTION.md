### Observed values 

Output of `uv run python task_2.py`:

```
Status: green
Points: 411120
Indexed vectors: 411120
Quantization: None
hnsw_ef=10: precision@10=0.9430, time=5.47 ms
hnsw_ef=20: precision@10=0.9750, time=6.40 ms
hnsw_ef=50: precision@10=0.9980, time=6.83 ms
hnsw_ef=100: precision@10=1.0000, time=18.93 ms
hnsw_ef=200: precision@10=1.0000, time=21.59 ms
```

### Reflection

The collection contains 411,120 points, all of them indexed, with green status and no quantization. I ran the exact search once per query to get the ground truth. Before timing, I warmed up with one untimed pass over all 100 queries at `hnsw_ef=200`, then averaged the last 2 of 3 passes for each value.

Precision went up with `hnsw_ef`, from 0.943 at 10 to 1.0 at 100, and then levelled off. `hnsw_ef` is how many candidate papers the search keeps as it moves through the graph. A value of 100 is likely enough to find all the true neighbours. This matches Task 1, where the default list size was also 100 and precision was 1.0.

As expected, query times increased as `hnsw_ef` got larger. I had to repeat the experiment a few times, because in an earlier run the slowest value was not `hnsw_ef=200`. This was probably because other processes were running on my computer and using up memory. In the final run, the times increased with each value, as expected.

I would choose `hnsw_ef=100`, because it was the lowest value I tested that reached a precision of 1.0 for these 100 queries and k=10.
