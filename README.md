# Newton Method ML Optimizer (Python Web App)

This project is an interactive Streamlit web page that demonstrates **Newton's method** for machine learning optimization using **scikit-learn** logistic regression solvers.

## Features
- Synthetic binary classification dataset generation
- Logistic regression trained with scikit-learn Newton solvers (`newton-cg`, `newton-cholesky`)
- Adjustable regularization, tolerance, and max iterations
- Live loss curve and decision boundary visualization
- Optimization trace table (loss, gradient norm, step norm)

## Quick Start (Windows PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the app:

```powershell
streamlit run app.py
```

4. Open the local URL shown in the terminal (typically `http://localhost:8501`).

## Newton Optimization in scikit-learn
The app uses `sklearn.linear_model.LogisticRegression` with a Newton solver.

For objective intuition:

\[
\mathcal{L}(w) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\log p_i + (1-y_i)\log(1-p_i)\right] + \frac{\lambda}{2}\|w\|_2^2
\]

Newton-style methods solve:

\[
H(w)\,\Delta w = \nabla \mathcal{L}(w)
\]

where \(H(w)\) is the Hessian.

The underlying step size and line-search details are managed internally by scikit-learn's solver implementation.
