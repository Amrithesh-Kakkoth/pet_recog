import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ArcFaceHead(nn.Module):
    def __init__(self, in_features, num_classes, s= 30.0 , m = 0.5):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s
        self.m = m

        self.weight = nn.Parameter(torch.randn(num_classes,in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        embeddings = F.normalize(embeddings)
        weight = F.normalize(self.weight)

        cosine  = F.linear(embeddings, weight) #[B,C]
        
        #clamp for numerical steability
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        theta = torch.acos(cosine)
        cosine_m = torch.cos(theta + self.m)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1,1),1)

        logits = cosine * (1 - one_hot) + cosine_m * one_hot
        logits *= self.s

        return logits
