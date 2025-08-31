import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import numpy as np


# ----------------------
# Generator
# ----------------------
class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)

# ----------------------
# Discriminator
# ----------------------
class Discriminator(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input)

# ----------------------
# DCGAN Wrapper Class
# ----------------------
class DCGAN:
    def __init__(self, data_dir, output_dir, image_size=64, nz=100, lr=0.0002, beta1=0.5, batch_size=64, device=None):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.image_size = image_size
        self.nz = nz
        self.lr = lr
        self.beta1 = beta1
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load dataset
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        dataset = datasets.ImageFolder(root=data_dir, transform=transform)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

        # Models
        self.netG = Generator(nz=nz).to(self.device)
        self.netD = Discriminator().to(self.device)

        # Loss & Optimizers
        self.criterion = nn.BCELoss()
        self.optimizerD = optim.Adam(self.netD.parameters(), lr=lr/2, betas=(beta1, 0.999))
        self.optimizerG = optim.Adam(self.netG.parameters(), lr=lr, betas=(beta1, 0.999))

        # Fixed noise for progress visualization
        self.fixed_noise = torch.randn(64, nz, 1, 1, device=self.device)

    def train(self, num_epochs=50, display_interval=5):
        for epoch in range(num_epochs):
            loop = tqdm(enumerate(self.dataloader), total=len(self.dataloader), leave=False)
            
            running_loss_d, running_loss_g = 0.0, 0.0
            running_acc_d = 0.0
            count = 0
    
            for i, (data, _) in loop:
                # --- Train Discriminator ---
                self.netD.zero_grad()
                real_data = data.to(self.device)
                b_size = real_data.size(0)
                label_real = torch.full((b_size,), 0.8, dtype=torch.float, device=self.device)
                output_real = self.netD(real_data).view(-1)
                errD_real = self.criterion(output_real, label_real)
                errD_real.backward()
    
                noise = torch.randn(b_size, self.nz, 1, 1, device=self.device)
                fake_data = self.netG(noise)
                label_fake = torch.full((b_size,), 0.2, dtype=torch.float, device=self.device)
                output_fake = self.netD(fake_data.detach()).view(-1)
                errD_fake = self.criterion(output_fake, label_fake)
                errD_fake.backward()
                self.optimizerD.step()
    
                # --- Train Generator ---
                self.netG.zero_grad()
                label_gen = torch.full((b_size,), 1., dtype=torch.float, device=self.device)
                output_gen = self.netD(fake_data).view(-1)
                errG = self.criterion(output_gen, label_gen)
                errG.backward()
                self.optimizerG.step()
    
                # --- Tracking ---
                loss_d = errD_real.item() + errD_fake.item()
                loss_g = errG.item()
                acc_d = (torch.mean(((output_real > 0.5).float() == label_real).float()) +
                         torch.mean(((output_fake < 0.5).float() == label_fake).float())) / 2
    
                running_loss_d += loss_d
                running_loss_g += loss_g
                running_acc_d += acc_d.item()
                count += 1
    
                loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")
                loop.set_postfix({
                    'Loss_D': f"{loss_d:.4f}",
                    'Loss_G': f"{loss_g:.4f}",
                    'Acc_D': f"{acc_d:.2f}"
                })
    
            # Save generated samples every few epochs
            if (epoch + 1) % display_interval == 0 or epoch == 0:
                with torch.no_grad():
                    fake_images = self.netG(self.fixed_noise).detach().cpu()
                save_path = f"{self.output_dir}/epoch_{epoch+1:03d}.png"
                save_image(fake_images, save_path, normalize=True)
                
                # Show image in notebook
                grid = make_grid(fake_images[:16], nrow=4, normalize=True)
                plt.figure(figsize=(6, 6))
                plt.imshow(grid.permute(1, 2, 0))
                plt.axis('off')
                plt.title(f"Epoch {epoch+1}")
                plt.show()
    
            print(f"[Epoch {epoch+1}/{num_epochs}] "
                  f"Loss_D: {running_loss_d/count:.4f} "
                  f"Loss_G: {running_loss_g/count:.4f} "
                  f"Acc_D: {running_acc_d/count:.2f}")
    
        torch.save(self.netG.state_dict(), f"{self.output_dir}/generator.pth")
        print(f"Model saved at {self.output_dir}/generator.pth")

    def show_samples(self, num_images=16):
        self.netG.eval()
        noise = torch.randn(num_images, self.nz, 1, 1, device=self.device)
        with torch.no_grad():
            fake_images = self.netG(noise).detach().cpu()
        grid = make_grid(fake_images, nrow=4, normalize=True)
        plt.figure(figsize=(6, 6))
        plt.imshow(grid.permute(1, 2, 0))
        plt.axis('off')
        plt.show()
