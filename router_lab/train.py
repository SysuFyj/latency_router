import argparse, json, pickle
from pathlib import Path
import os
from data_utils import load_and_concat, get_split
from metrics import accuracy_from_choice, route_by_rule
from routers.kmeans_router import KMeansRouter
from routers.gmm_router import GMMRouter
from routers.knn_router import KNNRouter
from routers.nn_router import LinearRouter, FFNRouter  

ROUTER_MAP = {
    "kmeans": KMeansRouter,
    "gmm": GMMRouter,
    "knn": KNNRouter,
    "linear": LinearRouter,     
    "ffn": FFNRouter,          
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", type=str, required=True,
                    help="逗号分隔的 npz 路径，可传一个或多个，如: a.npz,b.npz")
    ap.add_argument("--router", type=str, choices=list(ROUTER_MAP.keys()), required=True)

    # 超参网格
    ap.add_argument("--n_clusters_list", type=str, default="4,8,12")
    ap.add_argument("--n_components_list", type=str, default="4,8,12")
    ap.add_argument("--covariance_type", type=str, default="full", choices=["full","tied","diag","spherical"])
    ap.add_argument("--knn_k_list", type=str, default="5,10,20")
    ap.add_argument("--metric", type=str, default="cosine")

    ap.add_argument("--out_dir", type=str, required=True)
    # ---- for linear/ffn ----
    ap.add_argument("--lr_list", type=str, default="1e-3,3e-4,1e-4")
    ap.add_argument("--wd_list", type=str, default="0.0,1e-4")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--patience", type=int, default=5)

    # ffn 架构网格
    ap.add_argument("--hidden_list", type=str, default="256,512")
    ap.add_argument("--depth_list", type=str, default="2,3")
    ap.add_argument("--dropout_list", type=str, default="0.1")

    return ap.parse_args()

def _plist(s, typ=float):
    return [typ(x.strip()) for x in s.split(",") if x.strip()]


def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # 1) 读取并拼接数据
    dat = load_and_concat([p.strip() for p in args.data_npz.split(",") if p.strip()])

    # 2) 拆分（注意：训练/选参阶段**不读取延迟**）
    X_tr, Y_tr, _ = get_split(dat, "train")
    X_va, Y_va, _ = get_split(dat, "valid")

    # 3) 生成候选配置
    configs = []
    if args.router == "kmeans":
        for k in _plist(args.n_clusters_list, int):
            configs.append(("kmeans", {"n_clusters": k}))
    elif args.router == "gmm":
        for k in _plist(args.n_components_list, int):
            configs.append(("gmm", {"n_components": k, "covariance_type": args.covariance_type}))
    elif args.router == "knn":
        for k in _plist(args.knn_k_list, int):
            configs.append(("knn", {"n_neighbors": k, "metric": args.metric}))
    elif args.router == "linear":
        for lr in _plist(args.lr_list, float):
            for wd in _plist(args.wd_list, float):
                conf = dict(lr=lr, weight_decay=wd,
                            epochs=args.epochs, batch_size=args.batch_size,
                            patience=args.patience)
                configs.append(("linear", conf))

    elif args.router == "ffn":
        for hid in _plist(args.hidden_list, int):
            for dep in _plist(args.depth_list, int):
                for dr in _plist(args.dropout_list, float):
                    for lr in _plist(args.lr_list, float):
                        for wd in _plist(args.wd_list, float):
                            conf = dict(hidden=hid, depth=dep, dropout=dr,
                                        lr=lr, weight_decay=wd,
                                        epochs=args.epochs, batch_size=args.batch_size,
                                        patience=args.patience)
                            configs.append(("ffn", conf))

    # 4) 在 valid 上用“概率路由（argmax_prob）”的**准确率**选参
    best_name, best_conf, best_acc = None, None, -1.0
    for name, conf in configs:
        RouterCls = ROUTER_MAP[name]
        router = RouterCls(**conf).fit(X_tr, Y_tr)
        P_va = router.predict_proba(X_va)  # (Nv,2)

        # 只看成功概率，按列取 argmax 进行路由 → 计算 valid 准确率
        choice, _ = route_by_rule(P_va, Lmat=None, rule="argmax_prob")
        acc = accuracy_from_choice(choice, Y_va)

        if acc > best_acc:
            best_name, best_conf, best_acc = name, conf, acc

    # 5) 用最佳配置在 train 上重训并保存
    best_router = ROUTER_MAP[best_name](**best_conf).fit(X_tr, Y_tr)

    with open(f"{args.out_dir}/best_router_{os.path.splitext(os.path.basename(args.data_npz))[0]}.pkl", "wb") as f:
        pickle.dump({"router_name": best_name, "router_conf": best_conf, "router": best_router}, f)

    with open(f"{args.out_dir}/train_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "router_name": best_name,
            "router_conf": best_conf,
            "selected_by": "valid_accuracy_argmax_prob",
            "val_accuracy": best_acc
        }, f, ensure_ascii=False, indent=2)

    print("[TRAIN] best:", best_name, best_conf, "val_acc:", best_acc)

if __name__ == "__main__":
    main()
