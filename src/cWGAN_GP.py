# cWGAN_GP.py

import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt


# ----------------------
# Conditional Generator
# ----------------------
class Generator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3, num_classes=6, embed_size=50):
        super(Generator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, embed_size)
        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz + embed_size, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf*4),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf*2),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, z, labels):
        label_emb = self.label_emb(labels).unsqueeze(2).unsqueeze(3)
        x = torch.cat([z, label_emb], 1)
        return self.main(x)

# ----------------------
# Conditional Discriminator
# ----------------------
class Discriminator(nn.Module):
    def __init__(self, nc=3, ndf=64, num_classes=6, embed_size=50):
        super(Discriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, embed_size)
        self.main = nn.Sequential(
            nn.Conv2d(nc + embed_size, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False)
        )
    
    def forward(self, img, labels):
        label_emb = self.label_emb(labels).unsqueeze(2).unsqueeze(3)
        label_emb = label_emb.expand(-1, -1, img.size(2), img.size(3))
        x = torch.cat([img, label_emb], 1)
        return self.main(x).view(-1)

# ----------------------
# Gradient Penalty
# ----------------------
def gradient_penalty(D, real_samples, fake_samples, labels, device="cuda"):
    alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=device)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    d_interpolates = D(interpolates, labels)
    gradients = torch.autograd.grad(
        outputs=d_interpolates, inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

# ----------------------
# WGAN-GP Trainer Class
# ----------------------
class CWGAN_GP:
    def __init__(self, config_path, roi_dataset_key='roi_train', image_size=64, nz=100,
                 batch_size=64, lr=1e-4, beta1=0.0, beta2=0.9, lambda_gp=10, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.nz = nz
        self.batch_size = batch_size
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.lambda_gp = lambda_gp

        # Load YAML config
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        self.roi_train = cfg[roi_dataset_key]
        self.num_classes = len(cfg['names'])

        # Dataset
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        dataset = datasets.ImageFolder(root=self.roi_train, transform=transform)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

        # Models
        self.netG = Generator(nz=nz, num_classes=self.num_classes).to(self.device)
        self.netD = Discriminator(num_classes=self.num_classes).to(self.device)

        # Optimizers
        self.optimizerG = optim.Adam(self.netG.parameters(), lr=lr, betas=(beta1, beta2))
        self.optimizerD = optim.Adam(self.netD.parameters(), lr=lr, betas=(beta1, beta2))

    def train(self, num_epochs=50, save_dir="outputs"):
        os.makedirs(save_dir, exist_ok=True)
        fixed_noise = torch.randn(64, self.nz, 1, 1, device=self.device)
        fixed_labels = torch.randint(0, self.num_classes, (64,), device=self.device)

        for epoch in range(num_epochs):
            loop = tqdm(self.dataloader, leave=False)
            for imgs, labels in loop:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                b_size = imgs.size(0)

                # Train Discriminator
                z = torch.randn(b_size, self.nz, 1, 1, device=self.device)
                fake_imgs = self.netG(z, labels).detach()
                real_validity = self.netD(imgs, labels)
                fake_validity = self.netD(fake_imgs, labels)
                gp = gradient_penalty(self.netD, imgs, fake_imgs, labels, device=self.device)
                d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + self.lambda_gp * gp

                self.optimizerD.zero_grad()
                d_loss.backward()
                self.optimizerD.step()

                # Train Generator
                z = torch.randn(b_size, self.nz, 1, 1, device=self.device)
                gen_imgs = self.netG(z, labels)
                g_loss = -torch.mean(self.netD(gen_imgs, labels))

                self.optimizerG.zero_grad()
                g_loss.backward()
                self.optimizerG.step()

            # Save sample images
            with torch.no_grad():
                sample_imgs = self.netG(fixed_noise, fixed_labels).detach().cpu()
            save_image(sample_imgs, os.path.join(save_dir, f"epoch_{epoch+1}.png"), normalize=True)

            print(f"[Epoch {epoch+1}/{num_epochs}] D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f}")

    def generate_samples(self, num_samples=16, labels=None):
        self.netG.eval()
        labels = labels or torch.randint(0, self.num_classes, (num_samples,), device=self.device)
        noise = torch.randn(num_samples, self.nz, 1, 1, device=self.device)
        with torch.no_grad():
            samples = self.netG(noise, labels).detach().cpu()
        grid = make_grid(samples, nrow=4, normalize=True)
        plt.figure(figsize=(6,6))
        plt.imshow(grid.permute(1,2,0))
        plt.axis('off')
        plt.show()
        return samples

    def save_models(self, save_dir="models"):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.netG.state_dict(), os.path.join(save_dir, "generator.pth"))
        torch.save(self.netD.state_dict(), os.path.join(save_dir, "discriminator.pth"))

    def save_generated_dataset(self, output_dir="generated_data", num_per_class=500):
        os.makedirs(output_dir, exist_ok=True)
        self.netG.eval()
        with torch.no_grad():
            for class_id in range(self.num_classes):
                class_dir = os.path.join(output_dir, str(class_id))
                os.makedirs(class_dir, exist_ok=True)
    
                # generate multiple batches
                for i in range(num_per_class // self.batch_size + 1):
                    cur_batch = min(self.batch_size, num_per_class - i * self.batch_size)
                    if cur_batch <= 0:
                        break
                    noise = torch.randn(cur_batch, self.nz, 1, 1, device=self.device)
                    labels = torch.full((cur_batch,), class_id, dtype=torch.long, device=self.device)
                    samples = self.netG(noise, labels).detach().cpu()
    
                    for j, img in enumerate(samples):
                        save_path = os.path.join(class_dir, f"sample_{i*self.batch_size+j:04d}.png")
                        save_image(img, save_path, normalize=True)
