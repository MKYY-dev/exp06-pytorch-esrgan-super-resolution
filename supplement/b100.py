from esrgan_sr import *
from pathlib import Path

torch.set_num_threads(1)
m = RRDBNet()
state = torch.load("rr.pth", map_location="cpu", weights_only=True)


def remap(k):
    return (
        k.replace("RRDB_trunk", "body")
        .replace("RDB", "rdb")
        .replace("trunk_conv", "conv_body")
        .replace("upconv", "conv_up")
        .replace("HRconv", "conv_hr")
    )


m.load_state_dict({remap(k): v for k, v in state.items()}, strict=True)
m.eval()
metrics = []
fig, axes = plt.subplots(2, 4, figsize=(13, 5))
with torch.inference_mode(), open("b100.csv", "w") as f:
    print("id,bic_psnr,bic_ssim,sr_psnr,sr_ssim", file=f)
    for i, path in enumerate(sorted(Path("B100").glob("*.png"))):
        hr = Image.open(path).convert("RGB")
        lr = hr.resize((hr.width // 4, hr.height // 4), Image.Resampling.BICUBIC)
        bic = lr.resize(hr.size, Image.Resampling.BICUBIC)
        sr = tensor_to_pil(m(pil_to_tensor(lr)))
        y, a, b = [rgb_to_y(np.array(t, float)) for t in [hr, bic, sr]]
        row = [calc_psnr(a, y), calc_ssim(a, y), calc_psnr(b, y), calc_ssim(b, y)]
        metrics.append(row)
        print(path.stem, *row, sep=",", file=f, flush=True)
        if i < 2:
            for ax, t, name in zip(
                axes[i], [lr, bic, sr, hr], ["Input", "Bicubic", "ESRGAN", "Reference"]
            ):
                ax.imshow(t)
                ax.axis("off")
                ax.set_title(name)
        if i % 10 == 0:
            print(i, np.mean(metrics, 0), flush=True)
assert len(metrics) == 100
print(np.mean(metrics, 0))
fig.tight_layout()
fig.savefig("b100.png", dpi=150)
