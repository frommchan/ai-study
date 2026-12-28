import torch
import torch.nn as nn
import math

### Attetion 구현 ###

## 기초 ##

X = torch.randn(8, 10)
X = X.reshape(2,5,8)
W_T = nn.Linear(8, 16)
T = W_T(X)

print("X shape:", X.shape)
print("Weight shape:", W_T.weight.shape)
print("Bias shape:", W_T.bias.shape)
print("Weight : ", W_T.weight, "Bias : ", W_T.bias)

## end ##


## 미니 Q K V 구현

X = torch.randn(8,2,4)

W_Q = nn.Linear(8, 16)
W_K = nn.Linear(8, 16)
W_V = nn.Linear(8, 16)

Q = W_Q(X)
K = W_K(X)
V = W_V(X)

scores = Q @ K.transpose(-2, -1)
scores = scores / math.sqrt(Q.size(1)) #차원이 커지는 걸 막고자 sqrt(dim_key) 으로 나눔

attention_weights = torch.softmax(scores, dim=-1) #-1, 즉 key 로 softmax 진행
output = attention_weights @ V
print(output.shape)


#attention 함수로 만들기
def attention(Q, K, V): #Q, K, V 를 매개변수로 받는 이유는 값이 유지되며 모델이 학습해야 하기에
    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(Q.size(1)) 
    attention_weights = torch.softmax(scores, dim=-1) 
    output = attention_weights @ V
    return output

X = torch.randn(2,4,8)

num_heads = 2
d_model = 8
d_k = d_model/num_heads #물리적으로 쪼개는 게 아니라 그냥 다른 방향으로 봄, 일반적인 attention 에서의 식

W_Q = nn.Linear(8, 16)
W_K = nn.Linear(8, 16)
W_V = nn.Linear(8, 16)

Q = W_Q(X)
K = W_K(X)
V = W_V(X)

Q = Q.reshape(2, 3, 2, 4) #batch, sequence, head, heam_dim
K = K.reshape(2, 3, 2, 4)
V = V.reshape(2, 3, 2, 4)

Q = Q.transpose(1, 2)
K = K.transpose(1, 2)
V = V.transpose(1, 2)

scores = Q @ K.transpose(-2, -1)
scores = scores / math.sqrt(Q.size(1)) #scale, 값이 커지는 걸 막고자 sqrt(dim_key) 으로 나눔

attention_weights = torch.softmax(scores, dim=-1) #-1, 즉 key 로 softmax 진행
output = attention_weights @ V

ouput = output.transpose(1,2)

output = ouput.reshape(
    2,
    4,
    8
)

W_O = nn.Linear(8,8)
output = W_O(output)


## end ##

## Class 화 ##
class MultiHeadAttention(nn.Module):
    
    def __init__(self, d_model, num_heads):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = self.d_model // self.num_heads
        
        self.W_Q = nn.Linear(self.d_model, self.d_model)
        self.W_K = nn.Linear(self.d_model, self.d_model)
        self.W_V = nn.Linear(self.d_model, self.d_model)
        self.W_O = nn.Linear(self.d_model, self.d_model)


    
    def forward(self, X):
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        Q = Q.reshape(X.size(0), X.size(1), self.num_heads, self.head_dim)
        K = K.reshape(X.size(0), X.size(1), self.num_heads, self.head_dim)
        V = V.reshape(X.size(0), X.size(1), self.num_heads, self.head_dim)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim) #scale, 값이 커지는 걸 막고자 sqrt(dim_key) 으로 나눔

        attention_weights = torch.softmax(scores, dim=-1) #-1, 즉 key 로 softmax 진행
        output = attention_weights @ V

        output = output.transpose(1,2)

        output = output.reshape(
            X.size(0),
            X.size(1),
            self.d_model
        )

        output = self.W_O(output)

        return output



