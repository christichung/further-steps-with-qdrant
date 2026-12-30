### Observed values 

Output of `uv run python task_2.py`:

```
Status: green
Points: 411120
Indexed vectors: 411120
Quantization: None
hnsw_ef=10: precision@10=0.9430, time=7.87 ms
hnsw_ef=20: precision@10=0.9750, time=14.71 ms
hnsw_ef=50: precision@10=0.9980, time=13.08 ms
hnsw_ef=100: precision@10=1.0000, time=9.65 ms
hnsw_ef=200: precision@10=1.0000, time=11.36 ms
```

The script was run three times. Precision was identical each time, but the timings were not:

| hnsw_ef | Precision@10 | Missed neighbours (of 1,000) | Time, run 1 | Time, run 2 | Time, run 3 (shown above) |
|---|---|---|---|---|---|
| 10 | 0.943 | 57 | 5.49 ms | 4.77 ms | 7.87 ms |
| 20 | 0.975 | 25 | 7.22 ms | 5.27 ms | 14.71 ms |
| 50 | 0.998 | 2 | 14.17 ms | 6.69 ms | 13.08 ms |
| 100 | 1.000 | 0 | 16.98 ms | 7.90 ms | 9.65 ms |
| 200 | 1.000 | 0 | 19.64 ms | 20.48 ms | 11.36 ms |

### Reflection

**Setup.** The collection contains 411,120 points, all of them indexed, with green status and no quantization. The exact search was run once per query to get the ground truth. Before timing, I ran one untimed pass over all 100 queries at `hnsw_ef=200`. Then, for each value, I ran 3 passes over all the queries, ignored the times from the first pass and averaged the other two. The client timeout was raised to 60 seconds.

**Precision.** Precision rose with `hnsw_ef`, quickly at first and then levelling off: 57 missed neighbours at 10, 25 at 20, 2 at 50 and none at 100 or 200. `hnsw_ef` is the number of candidate papers the search keeps while it moves through the graph. At `hnsw_ef=10` the list is only as long as the 10 results I asked for, so there is no spare room. A paper that looks unpromising is dropped straight away, even if it would have led to a true neighbour. A longer list keeps more of these paths open. Once the list is long enough to find all the true neighbours, making it longer cannot improve precision, which is why 200 was no better than 100.

**Speed.** I expected the time to rise with `hnsw_ef`, because a longer list means more papers to compare. Runs 1 and 2 show this, but in run 3 the slowest value was 20, and 100 was faster than 50. I do not think this peak is real. It did not appear in the other two runs, and a smaller list should not need more work than a larger one. The values are also timed one after another, so if the computer slows down for a few seconds, only the value being tested at that moment is affected. My Mac was low on memory and using a lot of swap, which is a likely cause.

To check this, the five values were timed again in a separate test (not part of `task_2.py`), in shuffled order for each query, so that slow moments would be spread across all of them. The peak disappeared, and the median times rose steadily: 5.63, 6.00, 7.00, 9.08 and 17.45 ms for 10, 20, 50, 100 and 200. Some single queries were still very slow, so I trust the order of these values more than the exact times.

**Takeaway.** I would choose `hnsw_ef=100`, which is also the default here. It was the lowest tested value that reached a precision of 1.0, and 200 added work without finding anything more. If speed mattered more, 50 would be a good option, since it missed only 2 of 1,000 neighbours. These results only cover these 100 queries, `k=10` and this collection.
