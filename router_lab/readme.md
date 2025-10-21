1. 不同router训练

`python train.py   --data_npz data/arceasy.npz   --router ffn   --hidden_list 256,512   --depth_list 2,3   --dropout_list 0.1   --lr_list 1e-3,3e-4   --wd_list 0.0,1e-4   --epochs 25 --batch_size 512 --patience 5   --out_dir work/ffn`

`python train.py   --data_npz data/gsm.npz   --router linear   --lr_list 1e-3,3e-4,1e-4   --wd_list 0.0,1e-4   --epochs 20 --batch_size 512 --patience 5   --out_dir work/linear`

`python train.py   --data_npz data/gsm.npz   --router gmm   --n_clusters_list 4,8,12   --out_dir work/gmm`

`python train.py   --data_npz data/arceasy.npz   --router kmeans   --n_clusters_list 4,8,12   --out_dir work/kmeans`

`python train.py   --data_npz data/gsm.npz   --router knn   --knn_k_list 5,10,20,25,30  --out_dir work/knn`

2. 自动扫描latency和准确率之间的关系并画图

`python auto_scan_router.py   --data_npz data/gsm.npz   --router_pkl work/knn/best_router_gsm.pkl   --splits valid,test   --router_overhead_ms 3.0   --reward_correct 10.0   --edge_tol 1e-5   --max_points 2500 --latency_predictor_pkl ./work/latency_pair_gsm.pkl  --out_dir work/knn/auto_scan/gsm_lp`

3. 选择sweet point

* 基于帕累托策略
`python auto_scan_router_select_ideal.py   --data_npz data/gsm.npz   --router_pkl work/knn/best_router_gsm.pkl   --splits valid,test   --out_dir work/scan_out`

* 基于f1分数
``python auto_scan_router_select_f1.py   --data_npz data/gsm.npz   --router_pkl work/knn/best_router_gsm.pkl   --splits valid,test   --out_dir work/scan_out``