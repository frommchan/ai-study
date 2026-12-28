import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# DDPM class 생성
class DDPM:

    def __init__(self, T=1000):

        ''' 
        생성자

        alphas = 원본 데이터의 유지 정도, betas = 노이즈의 분산, 
        alpha_bars = 처음부터 지금까지 얼마나 원본 데이터가 유지되었는지
        cumprod = 누적 곱

        '''

        self.T = T
        self.betas = torch.linspace(0.0001, 0.02, T)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

       


    def add_noise(self, x0, t):

        ''' 
        x0에 임의로 지정된 노이즈를 추가해 리턴

        xₜ = √(ᾱₜ)x₀ + √(1 − ᾱₜ)ε = 노이즈가 추가된 이미지
        ε ~ 𝒩(0, I) = 노이즈

        '''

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

# 데이터 형변환 (-> 텐서)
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

# 노이즈 추가
xt_100, noise_100 = ddpm.add_noise(x0, 100)
xt_500, noise_500 = ddpm.add_noise(x0, 500)
xt_900, noise_900 = ddpm.add_noise(x0, 900)

#fig = 전체, axes = 개별, 12,3 사이즈에 그림이 4개 (1,4) 들어가게 생성
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
images = [x0, xt_100, xt_500, xt_900]
titles = ["Original", "t=100", "t=500", "t=900"]

#zip으로 묶어 반복해서 플롯 
for ax, img, title in zip(axes, images, titles):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()
