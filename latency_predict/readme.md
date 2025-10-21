1. 合并两份csv并选择恰当的字段

`python make_router_csv.py   --task gsm8k   --weak ./data/local_gsm.csv   --strong ./data/remote_gsm.csv   --out ./data/gsm.csv`

2. 数据切分

`python prepare_samples.py   --input_csv ./data/gsm.csv   --out_csv data/gsm_toembed.csv   --seed 42 --sample_size 8337`

3. 文本embed(csv转npz)

`python embed_texts.py   --in_csv data/gsm_toembed.csv   --out_npz data/gsm.npz   --model sentence-transformers/all-MiniLM-L6-v2   --normalize`

3.1 optial 合并npz
```python data_gather.py --out merged.npz data/gsm.npz data/arceasy.npz data/mmlu.npz data/musr.npz```

4. 岭回归模型预测延迟，输出log1P等参数

`python latency_predictor_ridge.py --npz "data/gsm.npz"`

5. 训练后将pkl文件复制到`../router_lab/work`
