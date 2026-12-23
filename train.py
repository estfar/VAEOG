import torch
from torch.optim import Adam, SGD
from utils import *
import numpy as np
import matplotlib.pyplot as plt
set_seed(3256)

def train(kind, model, x_train, x_test, batch_size, loss, lr, n_epochs):
    s = len(x_train)
    if (s < batch_size):
        raise Exception("Batch size is bigger than size of x_train")
    id = 0
    batch = []
    for i in range(1,int(s/batch_size)+1):
        batch.append(x_train[id:i*batch_size])
        id = i*batch_size

    
    optim = Adam(model.parameters(), lr)
    l_f = []
    l_f_val = []
    for epoch in range(n_epochs):
        l = []
        l_val = []
        for b in batch:
            if kind == 'vae':
                z_mu, z_log_sigma2, b_pred = model(b)
                b_loss = loss(b_pred, b, z_mu, z_log_sigma2)
                l.append(b_loss.item())
            elif kind == 'ae':
                b_pred = model(b)
                b_loss = loss(b_pred, b)
                l.append(b_loss.item())
            else:
                raise ValueError('Not a type of autoencoder')
            optim.zero_grad()
            b_loss.backward()
            optim.step()
        rl = np.mean(l)

    torch.save(model.state_dict(), "it-6.pt")

    return rl

