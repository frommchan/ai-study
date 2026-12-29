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

        noise = torch.randn_like(x0) #같은 shape 의 정규분포

        t = torch.as_tensor(t, device=x0.device)
        t = t.long().view(-1) #스칼라를 1차원 백터로

        alpha_bar = self.alpha_bars.to(t.device)[t] #shape 32
        alpha_bar = alpha_bar.view(-1, *((1,) * (x0.ndim - 1))) # shape 32 1 1 1

        xt = (
            torch.sqrt(alpha_bar) * x0
            + torch.sqrt(1 - alpha_bar) * noise
        )

        return xt, noise


# 노이즈 학습 클래스 생성
class NoisePredictor(nn.Module):

    def __init__(self):

        '''
        합성곱 연산 후 Relu 함수 반복
        Conv2d(입력층, 출력층, 필터 크기(n*n), 패딩)
        노이즈는 음수도 되지만 Relu 함수는 출력이 양수로만 되기에 마지막엔 생략

        exampl1 = nn.Sequential(
            obj1
            obj2
            obj3
        )
        a = example1(t)
        Sequential 내부에서 obj 들을 t를 넣어 차례대로 실행


        '''

        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 1, kernel_size=3, padding=1)
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

    def forward(self, x, t):

        '''
        Linear, Relu 객체에 t를 넣음 (안에 call def)
        => y = wt+b (t를 (1,32) 로 변형, w, b 자동 생성) <- Linear(1,32)
           Relu(y) <- Relu()
           y' = wy+b 

        '''
        t = t.float().unsqueeze(-1)

        time_embedding = self.time_mlp(t) 

        time_embedding = time_embedding[:, :, None, None]

        x = self.network[0](x)
        x = self.network[1](x)

        '''
        시간 정보를 추가 (추가는 임의로 하였고, 나중에 해도 되고 여러번 해도 되고 상관없음)
        지금은 처음 Relu 적용 후 추가
        
        '''
        x = x + time_embedding

        x = self.network[2:](x)

        return x


ddpm = DDPM()
model = NoisePredictor()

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

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)


images, labels = next(iter(dataloader))

'''
print(images.shape)
print(labels.shape)

'''

t = torch.randint(0, ddpm.T, (images.shape[0],))
xt, noise = ddpm.add_noise(images, t)

predicted_noise = model(images, t)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()


'''
loss = criterion(predicted_noise, noise)
optimizer.zero_grad() #기울기 초기화
loss.backward() #기울기 계산
optimizer.step() #파라미터 업데이트

'''


epochs = 5

for epoch in range(epochs):

    for images, labels in dataloader:

        #이미지마다 무작위 timestep 생성
        t = torch.randint(0, ddpm.T, (images.shape[0],))

        #이미지에 노이즈 추가
        xt, noise = ddpm.add_noise(images, t)

        #노이즈 예측
        predicted_noise = model(xt, t)

        #실제 노이즈와 예측 노이즈 비교
        loss = criterion(predicted_noise, noise)

        #역전파 및 가중치 업데이트
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    #마지막 epoch 에서 loss 가 출력이 안 됐는데 확인하기




'''
x0, label = dataset[0]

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
'''