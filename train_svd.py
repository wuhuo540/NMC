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


def parse_svd_output(y: torch.Tensor, n: int):
    r = n
    b = y.shape[0]
    u_num = n * r
    s_num = r
    v_num = n * r
    U = y[:, :u_num].view(b, n, r)
    S = y[:, u_num : u_num + s_num]
    V = y[:, u_num + s_num : u_num + s_num + v_num].view(b, n, r)
    return U, S, V


def main() -> None:
    ensure_torch_installed()
    import torch

    from src.datasets import ParametricMatrixFamily, sample_params
    from src.neumatc import AdaptiveSamplingConfig, NeuMatC, adaptive_refine

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-u", type=float, default=1.0)
    parser.add_argument("--sup-size", type=int, default=48)
    parser.add_argument("--col-size", type=int, default=48)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    family = ParametricMatrixFamily(args.n, seed=1)

    out_dim = args.n * args.n + args.n + args.n * args.n
    model = NeuMatC(1, (out_dim,), latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    p_sup = sample_params(args.sup_size, device=device)
    with torch.no_grad():
        A_sup = family.matrix(p_sup)
        U0, S0, Vh0 = torch.linalg.svd(A_sup, full_matrices=True)
        y_sup = torch.cat([U0.reshape(args.sup_size, -1), S0, Vh0.transpose(-1, -2).reshape(args.sup_size, -1)], dim=1)

    p_col = sample_params(args.col_size, device=device)
    cfg = AdaptiveSamplingConfig(threshold=3e-2, tolerance=0.2, add_topk=8, candidate_size=128)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        pred_sup = model(p_sup).squeeze(1)
        sup_loss = torch.mean((pred_sup - y_sup) ** 2)

        A_col = family.matrix(p_col)
        pred_col = model(p_col).squeeze(1)
        U, S, V = parse_svd_output(pred_col, args.n)
        rec = U @ torch.diag_embed(S) @ V.transpose(-1, -2)

        I = torch.eye(args.n, device=device).unsqueeze(0)
        ortho_u = U.transpose(-1, -2) @ U - I
        ortho_v = V.transpose(-1, -2) @ V - I
        residual = torch.mean((rec - A_col) ** 2, dim=(1, 2)) + 0.1 * torch.mean(ortho_u ** 2, dim=(1, 2)) + 0.1 * torch.mean(ortho_v ** 2, dim=(1, 2))
        unsup_loss = residual.mean()

        loss = sup_loss + args.lambda_u * unsup_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 100 == 0:
            print(f"[svd] epoch={ep:04d} loss={loss.item():.4e} sup={sup_loss.item():.4e} unsup={unsup_loss.item():.4e}")

        if ep % 250 == 0:
            p_col = adaptive_refine(
                p_col,
                residual_fn=lambda p: (
                    lambda y, A: (
                        torch.mean((parse_svd_output(y.squeeze(1), args.n)[0] @ torch.diag_embed(parse_svd_output(y.squeeze(1), args.n)[1]) @ parse_svd_output(y.squeeze(1), args.n)[2].transpose(-1, -2) - A) ** 2, dim=(1, 2))
                    )
                )(model(p), family.matrix(p)),
                sample_param_fn=lambda k: sample_params(k, device=device),
                cfg=cfg,
            )

    train_time = time.time() - t0

    model.eval()
    p_test = torch.linspace(0, 1, 200, device=device).view(-1, 1)
    A_test = family.matrix(p_test)
    with torch.no_grad():
        y = model(p_test).squeeze(1)
        U, S, V = parse_svd_output(y, args.n)
        rec = U @ torch.diag_embed(S) @ V.transpose(-1, -2)
        rel_err = torch.linalg.norm((rec - A_test).reshape(200, -1), dim=1) / (
            torch.linalg.norm(A_test.reshape(200, -1), dim=1) + 1e-12
        )

        t1 = time.time()
        _ = model(p_test)
        t_model = time.time() - t1

        t2 = time.time()
        _ = torch.linalg.svd(A_test)
        t_direct = time.time() - t2

    print("\n=== SVD Reproduction Summary ===")
    print(f"train_time: {train_time:.3f}s")
    print(f"mean_reconstruction_rel_error: {rel_err.mean().item():.4e}")
    print(f"inference_time_neumatc: {t_model:.6f}s")
    print(f"inference_time_direct_svd: {t_direct:.6f}s")
    print(f"speedup (direct/neumatc): {t_direct / max(t_model, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
