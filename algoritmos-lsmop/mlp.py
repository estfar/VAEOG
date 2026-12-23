from model import *

model = MLP(1000,1000,10, 0.1, 0.0 )

rng = np.random.default_rng()
data = rng.random((10,1000))
target  = rng.random((10,1000))

for epoch in range(1):
	error = model.train(data, target)
	print(f'Avg error: {np.mean(error)}')
