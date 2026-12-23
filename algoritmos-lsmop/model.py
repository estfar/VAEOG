"""
python implementation of MLP from ALMOEA (2023)
"""
import numpy as np
from scipy.special import expit, logit


class MLP:
    def __init__(self, n_inputs, n_outputs, n_hidden_units, learning_rate, momentum, random_state=None):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.random_state = np.random.default_rng() if random_state is None else random_state
        
        self.output_weights = self.random_state.uniform(low=0.0, high=1.0, size=(n_hidden_units, n_outputs))
        self.hidden_weights = self.random_state.uniform(low=0.0, high=1.0, size=(n_inputs, n_hidden_units))

        self.prev_hidden_weight_delta = np.zeros((n_inputs, n_hidden_units))
        self.prev_output_weight_delta = np.zeros((n_hidden_units, n_outputs))

    def forward(self, input):
        hidden_output = self.sigmoid(input @ self.hidden_weights)
        output = self.sigmoid(hidden_output @ self.output_weights)
        
        return hidden_output, output
    
    def train(self, inputs, targets):
        inputs = inputs.reshape(1,-1)
        targets = targets.reshape(1,-1)
        hidden_output, output = self.forward(inputs)

        output_error = (output - targets) * self.sigmoid_derivative(output) # loss function
        hidden_error = (output_error @ self.output_weights.T) * self.sigmoid_derivative(hidden_output) # transpuesta?
        
        self.prev_output_weight_delta = self.momentum * self.prev_output_weight_delta - self.learning_rate*hidden_output.T @ output_error
        self.output_weights = self.output_weights + self.prev_output_weight_delta

        self.prev_hidden_weight_delta = self.momentum * self.prev_hidden_weight_delta - self.learning_rate*inputs.T @ hidden_error
        self.hidden_weights = self.hidden_weights + self.prev_hidden_weight_delta
        
        return (output - targets)
    
    def sigmoid(self, x):
        return 1.0/(1.0+expit(-x))
    
    def sigmoid_derivative(self, x):
        return self.sigmoid(x) * (1-self.sigmoid(x))

    def set_weights(self, w1, w2):
        self.hidden_weights = w1
        self.output_weights = w2
    
    def get_weights(self):
        return self.hidden_weights, self.output_weights

