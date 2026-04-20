import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


st.set_page_config(page_title="Newton ML Optimizer", layout="wide")


def make_synthetic_data(
    n_samples: int,
    separation: float,
    noise: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    n0 = n_samples // 2
    n1 = n_samples - n0

    mean0 = np.array([-separation / 2.0, -separation / 2.0])
    mean1 = np.array([separation / 2.0, separation / 2.0])

    cov = np.array([[1.0 + noise, 0.2], [0.2, 1.0 + noise]])

    x0 = rng.multivariate_normal(mean0, cov, n0)
    x1 = rng.multivariate_normal(mean1, cov, n1)

    x = np.vstack([x0, x1])
    y = np.hstack([np.zeros(n0), np.ones(n1)])

    indices = rng.permutation(n_samples)
    return x[indices], y[indices]


def train_with_sklearn_newton(
    x: np.ndarray,
    y: np.ndarray,
    max_iter: int,
    tol: float,
    reg_lambda: float,
    solver: str,
    seed: int,
) -> tuple[LogisticRegression, list[dict[str, float]]]:
    c_value = 1.0 / reg_lambda if reg_lambda > 0 else 1e9
    model = LogisticRegression(
        solver=solver,
        penalty="l2",
        C=c_value,
        fit_intercept=True,
        warm_start=True,
        max_iter=1,
        tol=tol,
        random_state=seed,
    )

    history = []
    previous_w_full = None

    for i in range(max_iter):
        model.fit(x, y)

        probs = model.predict_proba(x)[:, 1]
        ce_loss = log_loss(y, probs)
        coef = model.coef_.ravel()
        reg_term = 0.5 * reg_lambda * float(np.dot(coef, coef))
        total_loss = ce_loss + reg_term

        residual = probs - y
        grad_b = float(residual.mean())
        grad_w = (x.T @ residual) / x.shape[0] + reg_lambda * coef
        grad_norm = float(np.linalg.norm(np.hstack([grad_b, grad_w])))

        w_full = np.hstack([model.intercept_, coef])
        if previous_w_full is None:
            step_norm = float(np.linalg.norm(w_full))
        else:
            step_norm = float(np.linalg.norm(w_full - previous_w_full))
        previous_w_full = w_full

        history.append(
            {
                "iter": float(i + 1),
                "loss": float(total_loss),
                "grad_norm": grad_norm,
                "step_norm": step_norm,
            }
        )

        if grad_norm < tol:
            break

    return model, history


def decision_boundary_grid(x: np.ndarray, model: LogisticRegression) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pad = 1.5
    x_min, x_max = x[:, 0].min() - pad, x[:, 0].max() + pad
    y_min, y_max = x[:, 1].min() - pad, x[:, 1].max() + pad

    gx, gy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )

    grid_points = np.c_[gx.ravel(), gy.ravel()]
    probs = model.predict_proba(grid_points)[:, 1].reshape(gx.shape)

    return gx, gy, probs


st.title("Machine Learning Optimization with Newton's Method")
st.caption("Interactive logistic regression training using second-order optimization")

with st.sidebar:
    st.header("Controls")
    n_samples = st.slider("Samples", 100, 2000, 600, step=50)
    separation = st.slider("Class separation", 0.5, 6.0, 2.5, step=0.1)
    noise = st.slider("Noise", 0.0, 2.0, 0.4, step=0.1)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

    st.subheader("Optimization")
    solver = st.selectbox(
        "scikit-learn Newton solver",
        options=["newton-cg", "newton-cholesky"],
        index=0,
    )
    reg_lambda = st.slider("L2 regularization (lambda)", 0.0, 2.0, 0.1, step=0.05)
    tol = st.select_slider("Gradient tolerance", options=[1e-2, 1e-3, 1e-4, 1e-5], value=1e-4)
    max_iter = st.slider("Max iterations", 1, 50, 15, step=1)

    run = st.button("Run scikit-learn Newton Optimization", type="primary")

if "result" not in st.session_state:
    st.session_state.result = None

if run or st.session_state.result is None:
    x, y = make_synthetic_data(
        n_samples=n_samples,
        separation=separation,
        noise=noise,
        seed=int(seed),
    )

    try:
        model, history = train_with_sklearn_newton(
            x=x,
            y=y,
            max_iter=max_iter,
            tol=tol,
            reg_lambda=reg_lambda,
            solver=solver,
            seed=int(seed),
        )
    except ValueError:
        # Fallback for environments where newton-cholesky is not available.
        model, history = train_with_sklearn_newton(
            x=x,
            y=y,
            max_iter=max_iter,
            tol=tol,
            reg_lambda=reg_lambda,
            solver="newton-cg",
            seed=int(seed),
        )
        solver = "newton-cg"

    st.session_state.result = {
        "x": x,
        "y": y,
        "model": model,
        "history": history,
        "solver": solver,
    }

result = st.session_state.result
x = result["x"]
y = result["y"]
model = result["model"]
history = result["history"]
solver = result["solver"]

acc = float(model.score(x, y))
final_loss = history[-1]["loss"] if history else float("nan")
iters = len(history)

col1, col2, col3 = st.columns(3)
col1.metric("Final loss", f"{final_loss:.5f}")
col2.metric("Accuracy", f"{acc * 100:.2f}%")
col3.metric("Solver / iterations", f"{solver} / {iters}")

left, right = st.columns([1.2, 1.0])

with left:
    st.subheader("Decision Surface")
    fig, ax = plt.subplots(figsize=(8, 6))

    gx, gy, probs = decision_boundary_grid(x, model)
    contour = ax.contourf(gx, gy, probs, levels=30, alpha=0.35, cmap="RdYlBu")
    fig.colorbar(contour, ax=ax, label="P(y=1)")

    ax.scatter(x[y == 0, 0], x[y == 0, 1], s=18, alpha=0.8, label="Class 0")
    ax.scatter(x[y == 1, 0], x[y == 1, 1], s=18, alpha=0.8, label="Class 1")
    ax.contour(gx, gy, probs, levels=[0.5], colors="black", linewidths=2)

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend(loc="best")
    ax.set_title("Logistic Decision Boundary via scikit-learn Newton Solver")
    st.pyplot(fig)

with right:
    st.subheader("Optimization Trace")
    losses = [h["loss"] for h in history]
    grads = [h["grad_norm"] for h in history]

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.plot(range(1, len(losses) + 1), losses, marker="o", label="Loss")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Loss")
    ax2.set_title("Loss by Newton Iteration")
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.plot(range(1, len(grads) + 1), grads, marker="o", color="tab:red", label="||grad||")
    ax3.set_yscale("log")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Gradient norm (log)")
    ax3.set_title("Convergence Signal")
    ax3.grid(True, alpha=0.3)
    st.pyplot(fig3)

    st.dataframe(history, use_container_width=True)

st.markdown(
    """
### Why this is useful for ML
This page uses scikit-learn's Newton-based solvers for logistic regression.
Newton methods use curvature (the Hessian), which can converge in fewer iterations than first-order methods.
You can compare solver behavior by changing regularization, tolerance, and the solver itself.
"""
)
