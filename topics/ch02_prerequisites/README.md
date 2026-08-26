# Chapter 2: Prerequisites

This directory contains comprehensive Jupyter notebooks covering all the prerequisite knowledge needed for implementing machine learning algorithms from scratch.

## Notebooks

| Notebook | Description | Topics Covered |
|----------|-------------|----------------|
| `01_python_basics.ipynb` | Python fundamentals for ML | Variables, data structures, functions, OOP, type hints, error handling, context managers, modules, testing, virtual environments, Jupyter best practices |
| `02_numpy.ipynb` | NumPy for numerical computing | Array creation, indexing, broadcasting, vectorization, linear algebra, SVD, eigendecomposition, random generation, ML patterns, performance tips |
| `03_math_linear_algebra.ipynb` | Mathematics & Linear Algebra | Vectors, norms, projections, matrices, eigendecomposition, SVD, PCA from scratch, linear systems, gradients, Jacobians, Hessians, convexity, Taylor series |
| `04_probability_statistics.ipynb` | Probability & Statistics | Probability axioms, Bayes' theorem, distributions (discrete/continuous), MLE/MAP, EM algorithm, bias-variance tradeoff, cross-validation, information theory, hypothesis testing |

## Learning Path

```
01_python_basics.ipynb
       ↓
02_numpy.ipynb
       ↓
03_math_linear_algebra.ipynb
       ↓
04_probability_statistics.ipynb
       ↓
Chapter 3: Gradient Descent
```

## Running the Notebooks

```bash
# Start Jupyter
jupyter lab

# Or start notebook server
jupyter notebook
```

## Prerequisites

- Python 3.8+
- NumPy
- Matplotlib
- SciPy (for some statistical functions)

```bash
pip install numpy matplotlib scipy jupyter
```

## Key Features

Each notebook includes:
- **Executable code cells** with detailed explanations
- **Mathematical derivations** alongside implementations
- **Practical ML patterns** used throughout the book
- **Visualizations** for geometric intuition
- **Numerical verification** of analytical results
- **Common pitfalls** and how to avoid them

## Relationship to Book Chapters

These notebooks provide the foundation for:
- **Chapter 3 (Gradient Descent)**: Calculus, gradients, Taylor series, convexity
- **Chapter 4-6 (Linear Regression)**: Linear algebra, least squares, SVD, regularization
- **Chapter 7 (Logistic Regression)**: Probability, MLE, cross-entropy, gradient descent
- **Chapter 8 (Naive Bayes)**: Bayes' theorem, categorical distributions
- **Chapter 9 (SVM)**: Convex optimization, duality, kernel methods
- **Chapter 10 (Decision Trees)**: Information theory, entropy, mutual information
- **Chapter 11-12 (Clustering)**: Gaussian distributions, EM algorithm, likelihood
- **Chapter 13-14 (Neural Networks)**: Backpropagation (chain rule), matrix calculus
- **Chapter 15 (PINNs)**: Differential equations, automatic differentiation
- **Chapter 16-17 (Production)**: Statistical evaluation, confidence intervals