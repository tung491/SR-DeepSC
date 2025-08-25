import json
import os

import wandb
import torch
from torch import nn
from tqdm import tqdm

from DVMSR.models.team07_DVMSR import PatchEmbed, PatchUnEmbed, RMMB, UpsampleOneStep, Upsample
from super_image.data import EvalDataset, TrainDataset

from torchmetrics.functional import peak_signal_noise_ratio as psnr
from pytorch_msssim import ssim


class AWGNChannel(nn.Module):
    def __init__(self, snr_db):
        super().__init__()
        self.snr_db = snr_db

    def forward(self, x):
        snr = 10 ** (self.snr_db / 10)
        noise = torch.randn_like(x) / torch.sqrt(torch.tensor(2 * snr))
        return x + noise


class SatelliteSRDeepSC(nn.Module):
    def __init__(self, img_size, embed_dim=60, patch_size=1):
        super().__init__()
        self.conv_first = nn.Conv2d(in_channels=3, out_channels=embed_dim, kernel_size=3, stride=1, padding=1)
        self.patch_embed = PatchEmbed(img_size=img_size, embed_dim=embed_dim, patch_size=patch_size)
        patch_resolution = self.patch_embed.patches_resolution
        self.sem_encoder = nn.ModuleList(
            [RMMB(embed_dim, input_resolution=(patch_resolution[0], patch_resolution[1]), drop_path=0.1,
                  device='cuda', resi_connection='1conv', depth=1) for _ in range(2)])
        self.channel_encoder = nn.Linear(60, 128)

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.conv_first(x)
        x = self.patch_embed(x)
        residual = x
        for layer in self.sem_encoder:
            x = layer(x, x_size)
        x += residual
        x = self.channel_encoder(x)
        return x


class GroundSRDeepSC(nn.Module):
    def __init__(self, embed_dim=60):
        super().__init__()
        patch_resolution = (265, 265)
        img_size = 265
        self.channel_decoder = nn.Linear(128, 60)
        self.sem_decoder = nn.ModuleList(
            [RMMB(embed_dim, input_resolution=(patch_resolution[0], patch_resolution[1]), drop_path=0.1,
                  device='cuda', resi_connection='1conv', depth=2) for _ in range(4)])
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=1, in_chans=60, embed_dim=60,
                                          norm_layer=nn.LayerNorm)
        self.conv_after_body = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))
        self.upsample = UpsampleOneStep(3, 60, 3, (patch_resolution[0], patch_resolution[1]))

    def forward(self, x):
        x_size = (265, 265)
        x = self.channel_decoder(x)
        for layer in self.sem_decoder:
            x = layer(x, x_size)
        x = self.patch_unembed(x, x_size)
        x = self.conv_after_body(x)
        x = self.upsample(x)
        return x


class SRDeepSC(nn.Module):
    def __init__(self, img_size, embed_dim=60, patch_size=1):
        super().__init__()
        self.conv_first = nn.Conv2d(in_channels=3, out_channels=embed_dim, kernel_size=3, stride=1, padding=1)
        self.patch_embed = PatchEmbed(img_size=img_size, embed_dim=embed_dim, patch_size=patch_size)
        patch_resolution = self.patch_embed.patches_resolution
        self.sem_encoder = nn.ModuleList(
            [RMMB(embed_dim, input_resolution=(patch_resolution[0], patch_resolution[1]), drop_path=0.1,
                  device='cuda', resi_connection='1conv', depth=1) for _ in range(2)])
        self.channel_encoder = nn.Sequential(
            nn.Linear(60, 16),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.noise_channel = AWGNChannel(snr_db=12)
        self.channel_decoder = nn.Linear(16, 60)
        self.sem_decoder = nn.ModuleList(
            [RMMB(embed_dim, input_resolution=(patch_resolution[0], patch_resolution[1]), drop_path=0.1,
                  device='cuda', resi_connection='1conv', depth=2) for _ in range(4)])
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=1, in_chans=60, embed_dim=60,
                                          norm_layer=nn.LayerNorm)
        self.conv_after_body = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))
        self.upsample = UpsampleOneStep(3, 60, 3, (patch_resolution[0], patch_resolution[1]))

    def forward(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.conv_first(x)
        x = self.patch_embed(x)
        residual = x
        for layer in self.sem_encoder:
            x = layer(x, x_size)
        x += residual
        x = self.channel_encoder(x)
        x = self.noise_channel(x)
        x = self.channel_decoder(x)
        for layer in self.sem_decoder:
            x = layer(x, x_size)
        x = self.patch_unembed(x, x_size)
        x = self.conv_after_body(x)
        x = self.upsample(x)
        return x

    def set_snr(self, snr):
        self.noise_channel = AWGNChannel(snr_db=snr)


def main():
    run = wandb.init(name="Train", project="SRDeepSC")
    model = SRDeepSC(img_size=265).cuda()
    with open('southpole_train.json') as f:
        train_data = json.load(f)
    with open('southpole_val.json') as f:
        val_data = json.load(f)
    train_dataset = TrainDataset(train_data)
    val_dataset = EvalDataset(val_data)
    batch_size = 4
    lr = 1e-3
    epochs = 300
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=20)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=20)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            lr, hr = batch
            lr, hr = lr.cuda(), hr.cuda()
            print(lr.shape, hr.shape)
            with torch.cuda.amp.autocast():
                optimizer.zero_grad()
                sr = model(lr)
                loss = criterion(sr, hr)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        test_loss = 0.0
        total_psnr = 0.0
        total_ssim = 0.0

        for batch in tqdm(val_loader, desc=f"Validation {epoch + 1}/{epochs}"):
            lr, hr = batch
            lr, hr = lr.cuda(), hr.cuda()
            with torch.no_grad(), torch.cuda.amp.autocast():
                sr = model(lr)
                loss = criterion(sr, hr)
                test_loss += loss.item()
                total_psnr += psnr(sr, hr).item()
                total_ssim += ssim(sr, hr).item()

        avg_test_loss = test_loss / len(val_loader)
        avg_psnr = total_psnr / len(val_loader)
        avg_ssim = total_ssim / len(val_loader)
        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            print(f"Saving model as best_model.pth with loss {best_loss}")
            torch.save(model.state_dict(), "best_model.pth")
            wandb.save("best_model.pth")
        print(
            f"Epoch {epoch + 1}/10, Train Loss: {train_loss:.4f}, Test Loss: {avg_test_loss:.4f}, PSNR: {avg_psnr:.4f}, SSIM: {avg_ssim:.4f}")
        run.log({'train_loss': train_loss, 'test_loss': avg_test_loss, 'psnr': avg_psnr, 'ssim': avg_ssim})

    run.finish()


if __name__ == '__main__':
    main()
