import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

class DDPM:
    def __init__(self, T=1000):
        self.T = T
        self.betas = torch.linspace(0.0001, 0.02, T)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)



    def add_noise(self, x0, t):
        noise = torch.randn_like(x0)

        alpha_bar = self.alpha_bars[t]

        xt = (
            torch.sqrt(alpha_bar) * x0
            + torch.sqrt(1 - alpha_bar) * noise
        )

        return xt, noise


ddpm = DDPM()

'''
print("T:", ddpm.T)
print("Beta:", ddpm.betas.shape)
print("Alpha:", ddpm.alphas.shape)
print("Alpha bars:", ddpm.alpha_bars.shape)

print("First alpha_bar:", ddpm.alpha_bars[0].item())
print("Last alpha_bar:", ddpm.alpha_bars[-1].item())

x0 = torch.randn(1, 28, 28)

xt_100, noise_100 = ddpm.add_noise(x0, 100)
xt_900, noise_900 = ddpm.add_noise(x0, 900)

print("Original:", x0.shape)
print("t=100:", xt_100.shape)
print("t=900:", xt_900.shape)

'''

transform = transforms.Compose([
    transforms.ToTensor()
])

dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

x0, label = dataset[0]

print("Image shape:", x0.shape)
print("Label:", label)

print(x0)