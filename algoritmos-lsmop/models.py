import torch.nn as nn
import torch

torch.manual_seed(12345)

class Model(nn.Module):
    def __init__(self, layers):
        super(Model, self).__init__()
        model = []
        prev_layer = layers[0]
        for layer in layers[1:]:
            model.append(
                nn.Linear(in_features=prev_layer, out_features=layer)
            )
            prev_layer = layer
        self.layers = nn.ModuleList(model)
    
    def forward(self,x):
        act = nn.Sigmoid()
        for layer in self.layers:
            x = act(layer(x))
        return x
