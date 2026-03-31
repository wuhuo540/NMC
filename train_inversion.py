from __future__ import annotations

import argparse
import importlib.util
import sys
import time

def ensure_torch_installed() -> None:
    if importlib.util.find_spec("torch") is not None:
        return
    print(
        "未检测到 PyTorch（torch）。\n"
        "请先安装依赖后再运行：\n"
        "  1) pip install -r requirements.txt\n"
        "  2) 如果仍失败，请访问 https://pytorch.org/get-started/locally/ 复制对应系统的安装命令。\n"
        "Windows CPU 示例：pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    )
    sys.exit(1)


def main() -> None:
    ensure_torch_installed()
    import torch

    from src.datasets import ParametricMatrixFamily, sample_params
    from src.neumatc import AdaptiveSamplingConfig, NeuMatC, adaptive_refine

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-u", type=float, default=0.5)
    parser.add_argument("--sup-size", type=int, default=32)
    parser.add_argument("--col-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    family = ParametricMatrixFamily(args.n, seed=0)

    model = NeuMatC(1, (args.n, args.n), latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    p_sup = sample_params(args.sup_size, device=device)
    with torch.no_grad():
        A_sup = family.matrix(p_sup)
        y_sup = torch.linalg.inv(A_sup)

    p_col = sample_params(args.col_size, device=device)
    cfg = AdaptiveSamplingConfig(threshold=2e-2, tolerance=0.2, add_topk=8, candidate_size=128)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        pred_sup = model(p_sup)
        sup_loss = torch.mean((pred_sup - y_sup) ** 2)

        A_col = family.matrix(p_col)
        pred_col = model(p_col)
        I = torch.eye(args.n, device=device).unsqueeze(0)
        res = A_col @ pred_col - I
        unsup_loss = torch.mean(res ** 2)

        loss = sup_loss + args.lambda_u * unsup_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 100 == 0:
            print(f"[inv] epoch={ep:04d} loss={loss.item():.4e} sup={sup_loss.item():.4e} unsup={unsup_loss.item():.4e}")

        if ep % 200 == 0:
            p_col = adaptive_refine(
                p_col,
                residual_fn=lambda p: torch.mean((family.matrix(p) @ model(p) - I) ** 2, dim=(1, 2)),
                sample_param_fn=lambda k: sample_params(k, device=device),
                cfg=cfg,
            )

    train_time = time.time() - t0

    model.eval()
    p_test = torch.linspace(0, 1, 256, device=device).view(-1, 1)
    A_test = family.matrix(p_test)
    with torch.no_grad():
        pred = model(p_test)
        gt = torch.linalg.inv(A_test)
        rel_err = torch.linalg.norm((pred - gt).reshape(256, -1), dim=1) / (
            torch.linalg.norm(gt.reshape(256, -1), dim=1) + 1e-12
        )

    # speed benchmark
    with torch.no_grad():
        t1 = time.time()
        _ = model(p_test)
        t_model = time.time() - t1

        t2 = time.time()
        _ = torch.linalg.inv(A_test)
        t_numpy_like = time.time() - t2

    print("\n=== Inversion Reproduction Summary ===")
    print(f"train_time: {train_time:.3f}s")
    print(f"mean_rel_error: {rel_err.mean().item():.4e}")
    print(f"inference_time_neumatc: {t_model:.6f}s")
    print(f"inference_time_direct_inv: {t_numpy_like:.6f}s")
    print(f"speedup (direct/neumatc): {t_numpy_like / max(t_model, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
