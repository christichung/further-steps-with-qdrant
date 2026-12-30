### Observed values 

Output of `uv run python task_3.py`:

```
Status: green
Points: 411120
Indexed vectors: 411120
Quantization: scalar=ScalarQuantizationConfig(type=<ScalarType.INT8: 'int8'>, quantile=0.99, always_ram=False)
rescore=True: precision@10=0.9970, time=4.63 ms
rescore=False: precision@10=0.8370, time=5.20 ms
```

### Reflection

The collection contains 411,120 points, all of them indexed, with green status and with scalar quantization. I ran the exact search once per query to get the ground truth results for each query. 

Rescoring gave much higher precision: 0.997 compared with 0.837, an improvement of 0.16. rescore=True was also 0.57 ms (about 11%) faster, likely due to noise because it was the first configuration that ran. When I switched the order, rescoring ran for longer (8.71 ms vs. 6.07)

Memory usage: the original vectors take about 2.5 GB (411,120 papers × 1,536 cardinality × 4 bytes). For the quantized database, the compressed vectors uses 1 byte per dimension, so they take about 0.63 GB. However, Qdrant keeps both, which brings the total to about 3.2 GB.

I would use rescore=True, because it was much more precise with almost no time difference.
