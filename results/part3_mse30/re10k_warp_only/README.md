# Re10k-1 纯投影补充实验

三种条件共用 7,000 步 DA3-Large-1.1 起点、10 张训练图和 35 张留出图。每轮继续优化 3,000 步，两种投影条件均使用原 `warp_gated` 分支选出的 8 个目标相机和 0.4 的伪观测权重。第二轮各自使用本分支第一轮的检查点生成伪观测。指标基于留出相机的原始 3DGS 渲染，Sim(3) 对齐仅用训练视角拟合。

| 轮次 | 条件 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| 1 | `real_only` | 15.838685 | 0.507848 | 0.113368 |
| 1 | `warp_only` | 15.891303 | 0.511980 | 0.110593 |
| 1 | `warp_gated` | **15.896608** | **0.512370** | **0.110405** |
| 2 | `real_only` | 15.823204 | 0.507116 | 0.113948 |
| 2 | `warp_only` | 15.917125 | 0.513028 | 0.110024 |
| 2 | `warp_gated` | **15.918982** | **0.513214** | **0.109702** |

几何投影将有深度支持的训练图像纹理投到目标视角。相对仅真实图续训，纯投影两轮的 PSNR 分别提高 0.05262 和 0.09392 dB，第二轮 SSIM 提高 0.005911，LPIPS 降低 0.003924。Difix 在两个参考修复结果一致时补充缺少投影覆盖的邻近像素。相对于纯投影，投影加 Difix 两轮的 PSNR 分别高出 0.00530 和 0.00186 dB，第二轮的 SSIM 高出 0.000186，LPIPS 低 0.000322。本次单场景、单种子的对照中，纯投影已达到大部分观察到的收益。

`warp_only` 在 RTX 4090 上执行，两项原对照取自已有归档。4090 重评 M0 的 PSNR 和 SSIM 与归档相同，LPIPS 的绝对差小于 0.000000002。这次重评核对了起点评价的一致性。不同 GPU 分别执行的训练仍可能造成小差异。 [完整指标与检查点哈希](re10k_method_comparison.csv) · [原对照](../re10k_closed_loop.csv) · [归档协议](protocol.json) · [输入收据](replay_receipt.json) · [第一轮逐图指标](round1_metrics.json) · [第二轮逐图指标](round2_metrics.json)

## 输入校验与 GPU 重放

先准备原始 Re10k-1 稀疏预处理数据（含 `manifest.json`、`reference.npz` 和 45 张图像）、DA3-Large 的 `scene.npz` 和原始 7,000 步检查点。下例中的路径可替换为本机路径。两轮目标清单直接使用本目录归档的 JSON。

```bash
replay_dir=results/part3_mse30/re10k_warp_only
replay="$replay_dir/re10k.sh"
data=data/part2_sparse/Re10k-1
m0=runs/part3_mse30/Re10k-1/da3_large
args=(--dataset "$data" --initializer "$m0/init/scene.npz" \
      --checkpoint "$m0/train/checkpoints/step_007000.pt")
bash "$replay" "${args[@]}"
bash "$replay" "${args[@]}" --run --output runs/re10k_da3_warp_only_replay
```

输入校验可在 CPU 上执行。也可直接运行 [Python 入口](prepare_re10k.py)，并传入同样的参数。GPU 重放使用 [项目环境](../../../README.md#环境与权重)，并核验 PyTorch `2.6.0+cu124`、发布版闭环源码指纹和 PyTorch Hub 缓存中 `checkpoints/alexnet-owt-7be5be79.pth` 的 SHA-256。原实验使用 Python 3.10、torchvision `0.21.0+cu124`、CUDA 12.4、gsplat `1.5.3` 和 LPIPS `0.1.4`。

使用新的输出目录。运行时会记录 [第一轮](round1-plan.json) 和 [第二轮](round2-plan.json) 原目标清单的哈希，以及每轮实际使用的纯投影父模型。大型检查点和课程图像需在本地准备。
