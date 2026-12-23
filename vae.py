import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from utils import *
set_seed(3256)

class VAE(nn.Module):
    def __init__(self, layers):
        super(VAE, self).__init__()
        self.layers = layers
        encoder = []
        decoder = []
        prev_layer = layers[0]
        size = len(layers)
        for i, layer in enumerate(layers[1:]):
            if(i < size-2):
                encoder.append(
                        nn.Linear(in_features=prev_layer, out_features=layer, dtype=torch.float64)
                )
            decoder.append(
                    nn.Linear(in_features=layer, out_features=prev_layer, dtype=torch.float64)
            )
            prev_layer = layer

        self.l_mu = nn.Linear(in_features=layers[size-2], out_features=layers[size-1], dtype=torch.float64)
        self.l_log_sigma2 = nn.Linear(in_features=layers[size-2], out_features=layers[size-1], dtype=torch.float64)
        self.encoders = nn.ModuleList(encoder)
        self.decoders = nn.ModuleList(reversed(decoder))
        self.latent = layers[size-1]
        self.dropout = nn.Dropout(0.2)
        
    def sample_z(self,z_mu, z_log_sigma2):
        latent_dim = self.latent
        batch_size = 1 if len(z_mu.shape) == 1 else z_mu.shape[0]
        std = torch.exp(0.5*z_log_sigma2)
        epsilon = torch.randn_like(std)
        return z_mu + std * epsilon

    def encode(self,x):
        n = nn.ReLU()
        s = nn.Sigmoid()
        for enc in self.encoders:
            x = n(enc(x))
        z_mu = s(self.l_mu(x))
        z_log_sigma2 = self.l_log_sigma2(x)
        z = self.sample_z(z_mu, z_log_sigma2)
        return z_mu, z_log_sigma2, z 

    def decode(self, x):
        n = nn.ReLU()
        s = nn.Sigmoid()
        for i,dec in enumerate(self.decoders):
            if i== len(self.decoders) -1 :
                x = s(dec(x))
            else:
                x = s(dec(x))
        return x 

    def forward(self, x):
        z_mu, z_log_sigma2, z = self.encode(x)
        decoded = self.decode(z)
        return z_mu, z_log_sigma2, decoded


class ELBO(nn.Module):
    def __init__(self):
        super(ELBO, self).__init__()
    
    def forward(self, pred, target, zmu, zlogsigma2):
        logP =  F.binary_cross_entropy(pred, target,reduction='sum')    
        Dkl = 0.5 * torch.sum(zlogsigma2.exp()+ zmu.pow(2) - 1.0 - zlogsigma2)
        return logP + Dkl
