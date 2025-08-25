import json

import numpy as np
from super_image.data import EvalDataset

from torchmetrics.functional import peak_signal_noise_ratio as psnr
from pytorch_msssim import ssim
from tqdm import tqdm

from model import SRDeepSC
import wandb
import torch


def main():
    run = wandb.init(name="Eval", project="SRDeepSC")
    with open('southpole_val.json') as f:
        val_data = json.load(f)
    val_dataset = EvalDataset(val_data)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=20)

    model = SRDeepSC(img_size=(256, 256)).cuda()
    model.load_state_dict(torch.load("best_model.pth"), strict=False)
    model.eval()

    test_snr_range = np.arange(-6, 19, 3)

    for test_snr in test_snr_range:
        model.set_snr(test_snr)
        total_psnr = 0.0
        total_ssim = 0.0
        for batch in tqdm(val_loader, desc=f"SNR {test_snr}"):
            lr, hr = batch
            lr, hr = lr.cuda(), hr.cuda()
            with torch.no_grad(), torch.cuda.amp.autocast():
                sr = model(lr)
                total_psnr += psnr(sr, hr).item()
                total_ssim += ssim(sr, hr).item()
        avg_psnr = total_psnr / len(val_loader)
        avg_ssim = total_ssim / len(val_loader)
        print(f"PSNR: {avg_psnr}, SSIM: {avg_ssim}")
        wandb.log({"SNR": test_snr, "PSNR": avg_psnr, "SSIM": avg_ssim})
    run.finish()


if __name__ == '__main__':
    main()