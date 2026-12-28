### Observed values 

Output of `uv run python task_1.py`:

```
Status: green
Points: 411120
Indexed vectors: 411120
Quantization: None
Average precision@10: 1.0000
Average ANN query time: 14.03 ms
Average exact k-NN query time: 373.83 ms
```

I ran the script three times in a row to see how much the timings vary:

| Run | Precision@10 | ANN | Exact k-NN | Exact / ANN |
|---|---|---|---|---|
| 1 (shown above) | 1.0000 | 14.03 ms | 373.83 ms | 26.6x |
| 2 | 1.0000 | 10.05 ms | 295.66 ms | 29.4x |
| 3 | 1.0000 | 19.75 ms | 440.55 ms | 22.3x |

### Reflection

**Setup.** The collection contains 411,120 points, all of them indexed, and its status was green. Quantization was not configured. Before timing, I ran 5 warm-up queries of each search type, then measured all 100 test queries. I repeated the whole script 3 times. I used the default search settings; the only thing I changed was the client timeout, which I raised to 60 seconds because the default of 5 seconds was causing timeouts.

**Results.** The exact k-NN search was about 22 to 29 times slower, as expected, because it compares the query with every vector in the collection, while ANN only checks a small part of it. Average precision@10 was 1.0 in every run, so ANN found all 1,000 of the 1,000 true neighbours. This is not surprising, because ANN keeps a list of about 100 candidate papers by default, so it has a high probability of including the correct 10. The times varied by up to about 2x between runs, probably because my Mac was low on memory, but precision did not change.

**Takeaway.** My takeaway from this experiment is that for a large collection like this one, I would use ANN, since it gave the same results with a much lower runtime. This only covers these 100 queries and k=10, so I would still use exact k-NN to check accuracy after changing any settings.
