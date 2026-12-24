# Physics-Informed Neural Networks (Chapter 14)

## NumPy implementation

[`pinn.py`](pinn.py) holds a small PINN that needs only NumPy. It follows Chapter 14 of the book:

- a tanh network;
- central finite differences for the derivatives of `u` with respect to `x` and `t`;
- total loss = data loss + `lambda_physics` * physics loss.

One thing differs from the book's listing: the gradient with respect to the weights comes from
backpropagation, not from finite differences. The numbers are the same, and training is much faster.

| Class | Equation | Inputs |
|---|---|---|
| `PoissonEquation1D(source=None)` | u'' = f, by default f = -pi^2 sin(pi x) | x |
| `HeatEquation1D(alpha=1.0)` | u_t = alpha u_xx | x, t |
| `WaveEquation1D(c=1.0)` | u_tt = c^2 u_xx | x, t |
| `BurgersEquation1D(nu=0.01)` | u_t + u u_x = nu u_xx | x, t |

For another equation, subclass `PINNBase` and implement `_residual`. `create_pinn_data` samples
training points from an exact solution of each equation.

The first experiment of the chapter:

```python
import numpy as np
from ml_from_scratch import PoissonEquation1D

X_boundary, u_boundary = np.array([[0.0], [1.0]]), np.zeros((2, 1))
X_physics = np.random.default_rng(42).uniform(0, 1, (20, 1))

model = PoissonEquation1D(
    hidden_layer_sizes=(8,), solver="gd", learning_rate_init=0.005, max_iter=1500, random_state=42
).fit(X_boundary, u_boundary, X_physics, lambda_physics=1.0)

x = np.linspace(0, 1, 100).reshape(-1, 1)
print(np.mean((model.predict(x) - np.sin(np.pi * x)) ** 2))
```

This prints a mean squared error of 0.000071. With `lambda_physics=0` (boundary data only) it is
0.555771. With `learning_rate_init=0.05` the training stalls at 0.494716.

`notebooks/01_pinn_basics.ipynb` runs this example and a heat equation. The rest of this page
describes a separate PyTorch experiment.

---

# PyTorch example: Physics-Informed Neural Network (PINN) vs. Traditional Neural Network (ANN)

## Introduction

In this experiment, we compare **Physics-Informed Neural Networks (PINNs)** and **Artificial Neural Networks (ANNs)** for solving the **1D Heat Equation**:

$$
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}
$$

where $u(x, t)$ represents the heat distribution, and $\alpha$ is the diffusion coefficient.

### What is PINN?
PINNs use **both data and physics constraints** (e.g., differential equations) to improve learning.

### What is ANN?
A traditional ANN learns purely from **data without any physics knowledge**.

### Goal
- Train both **PINN and ANN** on noisy data.
- Compare their ability to **recover the underlying solution**.

---
## Implementation

### **Step 1: Define PINN and ANN Models**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Define the PINN network
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x, t):
        input_tensor = torch.cat((x, t), dim=1)
        return self.net(input_tensor)

# Define the traditional ANN network
class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, t):
        input_tensor = torch.cat((x, t), dim=1)
        return self.net(input_tensor)
```

---
### **Step 2: Define the Physics Loss for PINN**
```python
def physics_loss(model, x, t, alpha=0.01):
    x.requires_grad = True
    t.requires_grad = True
    
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    
    residual = u_t - alpha * u_xx  # Heat equation residual
    return torch.mean(residual**2)
```

---
### **Step 3: Generate Noisy Training Data**
```python
N = 1000  # Number of training points
x_train = torch.rand((N, 1)) * 2 - 1  # x in [-1, 1]
t_train = torch.rand((N, 1)) * 2 - 1  # t in [-1, 1]

noise_level = 0.1
u_exact = torch.sin(torch.pi * x_train)  # True function
u_noisy = u_exact + noise_level * torch.randn_like(u_exact)  # Noisy data
```

---
### **Step 4: Train Both Models**
```python
pinn_model = PINN()
ann_model = ANN()
optimizer_pinn = optim.Adam(pinn_model.parameters(), lr=0.01)
optimizer_ann = optim.Adam(ann_model.parameters(), lr=0.01)

epochs = 5000
for epoch in range(epochs):
    optimizer_pinn.zero_grad()
    u_pred = pinn_model(x_train, torch.zeros_like(t_train))
    loss_data = torch.mean((u_pred - u_noisy) ** 2)
    loss_physics = physics_loss(pinn_model, x_train, t_train)
    loss = loss_data + loss_physics
    loss.backward()
    optimizer_pinn.step()
    
    optimizer_ann.zero_grad()
    u_ann_pred = ann_model(x_train, torch.zeros_like(t_train))
    loss_ann = torch.mean((u_ann_pred - u_noisy) ** 2)
    loss_ann.backward()
    optimizer_ann.step()
    
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, PINN Loss: {loss.item():.6f}, ANN Loss: {loss_ann.item():.6f}")
```

---
### **Step 5: Visualizing Results**
```python
x_test = torch.linspace(-1, 1, 100).view(-1, 1)
t_test = torch.zeros_like(x_test)

u_true = torch.sin(torch.pi * x_test).detach().numpy()
u_noisy_sample = u_noisy[:100].detach().numpy()
u_pinn_pred = pinn_model(x_test, t_test).detach().numpy()
u_ann_pred = ann_model(x_test, t_test).detach().numpy()

plt.figure(figsize=(10, 5))
plt.plot(x_test, u_true, label="True Solution", linestyle="dashed", color="blue")
plt.scatter(x_train[:100], u_noisy_sample, label="Noisy Data", color="gray", alpha=0.5)
plt.plot(x_test, u_pinn_pred, label="PINN Prediction", color="red")
plt.plot(x_test, u_ann_pred, label="ANN Prediction", color="green")
plt.xlabel("x")
plt.ylabel("u(x, 0)")
plt.title("Comparison of PINN, ANN, and Noisy Data")
plt.legend()
plt.grid()
plt.show()
```

---
## Results and Observations

Mean squared error against the noise-free curve `sin(pi x)` at `t = 0`, with 2,000 epochs instead
of 5,000 to save time (the noise itself has variance 0.01):

| Seed (`torch.manual_seed`) | PINN | ANN |
|---|---|---|
| 0 | 0.000048 | 0.000520 |
| 1 | 0.000037 | 0.000191 |

Both networks recover the curve well: their errors are far below the noise. The PINN was 5 to 11
times closer in these two runs. That gap is not due to the physics loss alone, because the PINN also
uses the smooth tanh activation while the ANN uses ReLU.

---
## Ideas to Try

None of these is in the repository:

- extend the PINN to the 2D heat equation;
- apply a PINN to the Navier-Stokes equations of fluid dynamics;
- fit a PINN to measurements from a real physical system.
