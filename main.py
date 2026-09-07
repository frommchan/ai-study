import torch
import torch.nn as nn
import math

### Attetion 구현 ###

## 기초 ##

X = torch.randn(8, 10)
X = X.reshape(2,5,8)
W_T = nn.Linear(8,4)
T = W_T(X)

print("X shape:", X.shape)
print("Weight shape:", W_T.weight.shape)
print("Bias shape:", W_T.bias.shape)
print("Weight : ", W_T.weight, "Bias : ", W_T.bias)

## end ##


## 미니 Q K V 구현

X = torch.randn(8,2,4)

W_Q = nn.Linear(4,16)
W_K = nn.Linear(4,16)
W_V = nn.Linear(4,16)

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

