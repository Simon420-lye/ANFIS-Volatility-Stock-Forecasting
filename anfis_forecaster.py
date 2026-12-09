"""Forecasting S&P 500 volatility with an ANFIS, ACIT4620 Group 9.

One script for the whole project: data checks, features, chronological split, baselines, MLP,
ANFIS (from scratch, NumPy only), gradient check, test comparison (MAE, RMSE and R^2), robustness
checks, extra analyses (ablation, QLIKE, Mincer-Zarnowitz, sub-periods) and rule interpretation.

Usage:   python anfis_forecaster.py [figure_directory]        (default: figures)
Input:   sp500_daily.csv with the columns Date,Open,High,Low,Close,Volume in the working
         directory. If it is missing and the yfinance package is installed, it is downloaded.
Output:  numbers printed to the terminal, features.csv, and the figures of the report as PNG
         files in the figure directory. Run time: about 10 seconds on a laptop.
"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                     # no window: figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
FIG = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
FIG.mkdir(parents=True, exist_ok=True)
INPUTS = ["abs_r", "vol5", "vol20"]


def save(fig_name, dpi=200):
    plt.tight_layout()
    plt.savefig(FIG / fig_name, dpi=dpi)
    plt.close()


# ------------------------------------------------------------------ ANFIS model
class ANFIS:
    """First-order Takagi-Sugeno ANFIS: Gaussian MFs, full grid of rules, hybrid learning
    (least squares for the rule coefficients, gradient descent for centres and widths)."""

    def __init__(self, n_mfs=2, learning_rate=0.05, epochs=100, ridge=1e-6,
                 init="quantile", seed=0, sigma_floor=0.05):
        self.n_mfs, self.learning_rate, self.epochs = n_mfs, learning_rate, epochs
        self.ridge, self.init, self.seed, self.sigma_floor = ridge, init, seed, sigma_floor

    @staticmethod
    def gaussian(x, center, sigma):                       # layer 1
        sigma = np.maximum(sigma, 1e-3)
        return np.exp(-0.5 * ((x - center) / sigma) ** 2)

    def memberships(self, X):
        return np.stack([self.gaussian(X[:, f][:, None], self.centers[f][None, :],
                                       self.sigmas[f][None, :]) for f in range(X.shape[1])], axis=1)

    def init_antecedent(self, X):
        F, K = X.shape[1], self.n_mfs
        if self.init == "quantile":                       # Low = 25th, High = 75th percentile
            centers = np.quantile(X, np.linspace(0.25, 0.75, K), axis=0).T
        else:
            rng = np.random.default_rng(self.seed)
            centers = np.sort(np.stack([rng.choice(X[:, f], K, replace=False) for f in range(F)]), axis=1)
        spread = (centers[:, -1] - centers[:, 0]) / (2 * (K - 1))
        self.centers = centers.copy()
        self.sigmas = np.repeat(np.maximum(spread, 0.2)[:, None], K, axis=1)
        self.centers0, self.sigmas0 = self.centers.copy(), self.sigmas.copy()
        self.rules = np.array(list(itertools.product(range(K), repeat=F)))

    def firing(self, X):                                  # layer 2 (raw, for walkthroughs only)
        mu = self.memberships(X)
        return np.prod(mu[:, np.arange(X.shape[1]), self.rules], axis=2)

    def wbar(self, X):                                    # layers 2-3 in log-space (softmax form)
        z2 = ((X[:, :, None] - self.centers[None]) / self.sigmas[None]) ** 2
        logw = -0.5 * z2[:, np.arange(X.shape[1]), self.rules].sum(axis=2)
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=1, keepdims=True)

    def rule_outputs(self, X):                            # layer 4
        X1 = np.hstack([X, np.ones((len(X), 1))])
        return X1 @ self.theta.reshape(len(self.rules), -1).T

    def predict(self, X):                                 # layer 5
        return (self.wbar(X) * self.rule_outputs(X)).sum(axis=1)

    def solve_consequents(self, X, y):                    # forward pass: ridge least squares
        wbar = self.wbar(X)
        X1 = np.hstack([X, np.ones((len(X), 1))])
        A = (wbar[:, :, None] * X1[:, None, :]).reshape(len(X), -1)
        self.theta = np.linalg.solve(A.T @ A + self.ridge * np.eye(A.shape[1]), A.T @ y)

    def antecedent_grad(self, X, y):                      # backward pass: dMSE/dcentre, dMSE/dsigma
        n = len(X)
        wbar, f = self.wbar(X), self.rule_outputs(X)
        yhat = (wbar * f).sum(axis=1)
        g = (y - yhat)[:, None] * wbar * (f - yhat[:, None])
        dC, dS = np.zeros_like(self.centers), np.zeros_like(self.sigmas)
        for feat in range(X.shape[1]):
            for k in range(self.n_mfs):
                gk = g[:, self.rules[:, feat] == k].sum(axis=1)
                d, s = X[:, feat] - self.centers[feat, k], self.sigmas[feat, k]
                dC[feat, k] = -2 / n * np.sum(gk * d / s ** 2)
                dS[feat, k] = -2 / n * np.sum(gk * d ** 2 / s ** 3)
        return dC, dS

    def fit(self, X, y, X_val=None, y_val=None):
        self.init_antecedent(X)
        self.history, best = {"train_rmse": [], "val_rmse": []}, {"val": np.inf}
        for epoch in range(self.epochs):
            self.solve_consequents(X, y)
            self.history["train_rmse"].append(np.sqrt(np.mean((y - self.predict(X)) ** 2)))
            if X_val is not None:
                va = np.sqrt(np.mean((y_val - self.predict(X_val)) ** 2))
                self.history["val_rmse"].append(va)
                if va < best["val"]:                      # early stopping on validation RMSE
                    best = dict(val=va, epoch=epoch, centers=self.centers.copy(),
                                sigmas=self.sigmas.copy(), theta=self.theta.copy())
            dC, dS = self.antecedent_grad(X, y)
            self.centers -= self.learning_rate * dC
            self.sigmas = np.maximum(self.sigmas - self.learning_rate * dS, self.sigma_floor)
        if X_val is not None:
            self.best_epoch = best["epoch"]
            self.centers, self.sigmas, self.theta = best["centers"], best["sigmas"], best["theta"]
        else:
            self.solve_consequents(X, y)
        return self


# ------------------------------------------------------------------ helpers
def evaluate(y_true, y_pred):
    """MAE and RMSE as plain numbers in percentage points of daily volatility (y is a fraction, so x 100)."""
    e = np.asarray(y_true) - np.asarray(y_pred)
    return np.mean(np.abs(e)) * 100, np.sqrt(np.mean(e ** 2)) * 100


def r_squared(y_true, y_pred):
    """Out-of-sample R^2 = 1 - SSE/SST, with SST taken around the mean of the period being scored.
    1 is a perfect forecast, 0 is no better than predicting that period's mean, below 0 is worse.
    It is a rescaling of the RMSE (R^2 = 1 - RMSE^2 / Var(y)), so it ranks models like the RMSE.
    Weekly volatility is expected to give a low R^2: the target is the RMS of only five daily returns,
    a noisy proxy of true volatility (Andersen and Bollerslev, 1998), and lagged inputs cannot foresee shocks."""
    y_true = np.asarray(y_true)
    return 1 - np.sum((y_true - np.asarray(y_pred)) ** 2) / np.sum((y_true - y_true.mean()) ** 2)


def qlike(y_true_pct, y_pred_pct, floor=0.05):
    """QLIKE loss on the variance scale; forecasts are floored at 0.05 % per day."""
    h = np.maximum(y_pred_pct, floor) ** 2
    v = np.asarray(y_true_pct) ** 2
    return np.mean(v / h - np.log(v / h) - 1)


def mincer_zarnowitz(y_true, y_pred):
    """OLS of actual on forecast: y = a + b * yhat. Returns a, b and the regression R^2 (squared
    correlation). It differs from r_squared(): the forecast is first recalibrated by a and b."""
    b, a = np.polyfit(y_pred, y_true, 1)
    r2 = np.corrcoef(y_pred, y_true)[0, 1] ** 2
    return a, b, r2


def block_boot_ci(err_a, err_b, block=10, n_boot=3000, seed=0):
    rng = np.random.default_rng(seed)
    d, n = err_a - err_b, len(err_a)
    n_blocks = int(np.ceil(n / block))
    means = [np.concatenate([d[s:s + block] for s in rng.integers(0, n - block + 1, n_blocks)])[:n].mean()
             for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def acf(x, nlags):
    x = np.asarray(x) - np.mean(x)
    denom = np.sum(x ** 2)
    return np.array([np.sum(x[k:] * x[:len(x) - k]) / denom for k in range(1, nlags + 1)])


# ------------------------------------------------------------------ 1. data, checks and features
def load_prices(path="sp500_daily.csv"):
    """Read the SPY price file; download it with yfinance first if it does not exist."""
    if not Path(path).exists():
        try:
            import yfinance as yf
        except ImportError:
            sys.exit(f"{path} not found and yfinance is not installed (pip install yfinance), see README.")
        raw = yf.download("SPY", start="2015-01-01", end="2026-01-01", auto_adjust=True, progress=False)
        raw.columns = raw.columns.get_level_values(0)
        raw = raw[["Open", "High", "Low", "Close", "Volume"]]
        raw.index.name = "Date"
        raw.to_csv(path)
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date")


df = load_prices()
print("== Data checks ==")
print("rows:", len(df), "| first day:", df.index.min().date(), "| last day:", df.index.max().date())
print("missing values:", int(df.isna().sum().sum()), "| duplicate dates:", int(df.index.duplicated().sum()),
      "| dates in order:", df.index.is_monotonic_increasing)
print("any price <= 0:", bool((df[["Open", "High", "Low", "Close"]] <= 0).any().any()),
      "| any High < Low:", bool((df["High"] < df["Low"]).any()))
df["r"] = np.log(df["Close"]).diff()
r2 = df["r"] ** 2
df["abs_r"] = df["r"].abs()                               # input 1: today's move
df["vol5"] = np.sqrt(r2.rolling(5).mean())                # input 2: last 5 days
df["vol20"] = np.sqrt(r2.rolling(20).mean())              # input 3: last 20 days
df["target"] = df["vol5"].shift(-5)                       # target: RMS of the NEXT 5 returns
data = df[INPUTS + ["target"]].dropna()
data.to_csv("features.csv")
print(f"days: {len(df)}, samples: {len(data)}")
annual = (df["r"].groupby(df.index.year).std() * np.sqrt(252) * 100).round(1)
print("annualised volatility %: 2017 =", annual[2017], "| 2020 =", annual[2020])

# ---- Figures: log returns and target (Fig. data in the report)
fig, ax = plt.subplots(figsize=(7, 2.4))
ax.plot(df.index, df["r"] * 100, lw=0.6); ax.set_ylabel("Return (%)"); ax.set_title("SPY daily log returns (%)", fontsize=9)
ax.grid(alpha=0.3); save("returns.png")
fig, ax = plt.subplots(figsize=(7, 2.4))
ax.plot(data.index, data["target"] * 100, lw=0.8); ax.set_ylabel("Volatility (%)")
ax.set_title("Target: next 5-day volatility (%)", fontsize=9); ax.grid(alpha=0.3); save("target.png")

train, val, test = data.loc["2015":"2021"].iloc[:-5], data.loc["2022":"2023"].iloc[:-5], data.loc["2024":"2025"]
X_train, y_train = train[INPUTS], train["target"]
X_val, y_val = val[INPUTS], val["target"]
X_test, y_test = test[INPUTS], test["target"]
scaler = StandardScaler().fit(X_train)
X_train_s, X_val_s, X_test_s = (scaler.transform(a) for a in (X_train, X_val, X_test))
y_tr, y_va, y_te = y_train.values * 100, y_val.values * 100, y_test.values * 100
for name, part in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{name}: {len(part)} rows, {part.index[0].date()} -> {part.index[-1].date()}")

# ------------------------------------------------------------------ 2. descriptive statistics and stylised facts
print("\n== Descriptive statistics, % per day ==")
desc = pd.DataFrame({
    "daily return r": df["r"].dropna() * 100,
}).describe().T
print(desc.round(3))
ret = df["r"].dropna() * 100
print("skewness %.3f  excess kurtosis %.3f" % (ret.skew(), ret.kurt()))
for name, part in [("train", train), ("val", val), ("test", test), ("all", data)]:
    print(name, (part * 100).agg(["mean", "std", "min", "max"]).round(3).to_dict())
print("\nPearson correlation with target:")
print((data.corr()["target"]).round(3))
print("correlation matrix:\n", data.corr().round(3))
a = acf(ret.values ** 2, 40)
a1 = acf(ret.values, 40)
print("ACF squared returns lag 1,5,10,20,40:", a[[0, 4, 9, 19, 39]].round(3))
print("ACF returns lag 1,5:", a1[[0, 4]].round(3))

# ---- Figure: price with the three periods; ACF of returns and squared returns
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(df.index, df["Close"], c="k", lw=0.8)
for lo, hi, c, lab in [(train.index[0], train.index[-1], "C0", "Training"),
                       (val.index[0], val.index[-1], "C1", "Validation"),
                       (test.index[0], test.index[-1], "C3", "Test")]:
    ax.axvspan(lo, hi, color=c, alpha=0.15, label=lab)
ax.set_ylabel("SPY close (USD)"); ax.legend(loc="upper left"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "price_splits.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
lags = np.arange(1, 41)
ci = 1.96 / np.sqrt(len(ret))
for ax, series, title in [(axes[0], a1, "Returns $r_t$"), (axes[1], a, "Squared returns $r_t^2$")]:
    ax.bar(lags, series, color="C0"); ax.axhline(ci, ls="--", c="gray"); ax.axhline(-ci, ls="--", c="gray")
    ax.set_title(title, fontsize=9); ax.set_xlabel("lag (days)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("autocorrelation")
plt.tight_layout(); plt.savefig(FIG / "acf.png", dpi=200); plt.close()

# ------------------------------------------------------------------ 3. baselines and MLP
print("\n== Validation: baselines and MLP grid ==")
pred_persist_val = X_val["vol5"].values
print("persistence val", np.round(evaluate(y_val, pred_persist_val), 3))
print("training mean val", np.round(evaluate(y_val, np.full(len(y_val), y_train.mean())), 3))
rows = []
for h in [4, 8, 16, 32]:
    for alpha in [0.0001, 0.01, 1]:
        m = MLPRegressor(hidden_layer_sizes=(h,), alpha=alpha, max_iter=2000, random_state=42).fit(X_train_s, y_tr)
        rows.append((h, alpha, *evaluate(y_val, m.predict(X_val_s) / 100)))
grid = pd.DataFrame(rows, columns=["neurons", "alpha", "MAE", "RMSE"])
print(grid.sort_values("MAE").round(3).to_string(index=False))

mlp = MLPRegressor(hidden_layer_sizes=(8,), alpha=1, max_iter=2000, random_state=42).fit(X_train_s, y_tr)
for seed in range(5):
    m = MLPRegressor(hidden_layer_sizes=(8,), alpha=1, max_iter=2000, random_state=seed).fit(X_train_s, y_tr)
    print("MLP seed", seed, np.round(evaluate(y_val, m.predict(X_val_s) / 100), 3))

# ------------------------------------------------------------------ 4. ANFIS
print("\n== ANFIS ==")
m = ANFIS(); m.init_antecedent(X_train_s); m.solve_consequents(X_train_s, y_tr)
dC, dS = m.antecedent_grad(X_train_s, y_tr)
loss = lambda: np.mean((y_tr - m.predict(X_train_s)) ** 2)
max_gap = 0.0
for P, G in [(m.centers, dC), (m.sigmas, dS)]:
    for (f, k), analytic in np.ndenumerate(G):
        P[f, k] += 1e-5; lp = loss(); P[f, k] -= 2e-5; lm = loss(); P[f, k] += 1e-5
        max_gap = max(max_gap, abs(analytic - (lp - lm) / 2e-5))
print("max |analytic - numeric| gradient gap: %.2e" % max_gap)

anfis = ANFIS(n_mfs=2, learning_rate=0.05, epochs=100).fit(X_train_s, y_tr, X_val_s, y_va)
print("weights sum to 1:", np.allclose(anfis.wbar(X_train_s).sum(axis=1), 1), "| rules:", anfis.rules.shape)
print("ANFIS val", np.round(evaluate(y_val, anfis.predict(X_val_s) / 100), 3), "best epoch", anfis.best_epoch)
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(anfis.history["train_rmse"], label="train"); ax.plot(anfis.history["val_rmse"], label="validation")
ax.axhline(evaluate(y_val, pred_persist_val)[1], ls="--", c="gray", label="persistence (val)")
ax.axhline(evaluate(y_val, mlp.predict(X_val_s) / 100)[1], ls=":", c="k", label="MLP (val)")
ax.axvline(anfis.best_epoch, c="C3", alpha=0.3)
ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (%)"); ax.set_title("ANFIS learning curve", fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=0.3)
save("learning_curve.png")
anfis_long = ANFIS(epochs=300, learning_rate=0.05).fit(X_train_s, y_tr)
print("ANFIS after 300 epochs, no early stopping, val", np.round(evaluate(y_val, anfis_long.predict(X_val_s) / 100), 3))

print("\nlearning-rate check (validation):")
for lr in [0.001, 0.005, 0.01, 0.05]:
    m_lr = ANFIS(learning_rate=lr, epochs=150).fit(X_train_s, y_tr, X_val_s, y_va)
    print(lr, m_lr.best_epoch, np.round(evaluate(y_val, m_lr.predict(X_val_s) / 100), 3))
starts = []
for s in range(10):
    m_s = ANFIS(init="random", seed=s, learning_rate=0.05, epochs=150).fit(X_train_s, y_tr, X_val_s, y_va)
    starts.append(evaluate(y_val, m_s.predict(X_val_s) / 100))
starts = pd.DataFrame(starts, columns=["val MAE", "val RMSE"])
print("ten random starts:\n", starts.agg(["mean", "std", "min", "max"]).round(3))

print("\nrule-count experiment (validation):")
for K in [2, 3, 4]:
    mk = ANFIS(n_mfs=K, learning_rate=0.05, epochs=150).fit(X_train_s, y_tr, X_val_s, y_va)
    print(K, K ** 3, 6 * K + 4 * K ** 3, np.round(evaluate(y_val, mk.predict(X_val_s) / 100), 3), mk.best_epoch)

# ---- ablation on validation data only (the test set is kept for the final comparison)
print("\n== Input ablation (validation MAE / RMSE) ==")
subsets = {"abs_r, vol5, vol20 (full)": ["abs_r", "vol5", "vol20"], "vol5, vol20": ["vol5", "vol20"],
           "abs_r, vol5": ["abs_r", "vol5"], "abs_r, vol20": ["abs_r", "vol20"],
           "vol5": ["vol5"], "vol20": ["vol20"]}
for name, cols in subsets.items():
    sc = StandardScaler().fit(train[cols])
    Xt, Xv = sc.transform(train[cols]), sc.transform(val[cols])
    lin_s = LinearRegression().fit(Xt, y_tr)
    an_s = ANFIS(n_mfs=2, learning_rate=0.05, epochs=100).fit(Xt, y_tr, Xv, y_va)
    print(f"{name:28s} linear {np.round(evaluate(y_val, lin_s.predict(Xv) / 100), 3)}  "
          f"ANFIS {np.round(evaluate(y_val, an_s.predict(Xv) / 100), 3)} ({len(an_s.rules)} rules, epoch {an_s.best_epoch})")

# ------------------------------------------------------------------ 5. final test comparison (test set scored once)
lin = LinearRegression().fit(X_train_s, y_tr)
print("\nlinear coefficients (standardised inputs):", lin.coef_.round(3), lin.intercept_.round(3))
pred_val = {"Training mean": np.full(len(y_val), y_train.mean()), "Persistence": pred_persist_val,
            "HAR-style linear": lin.predict(X_val_s) / 100, "MLP (8 neurons)": mlp.predict(X_val_s) / 100,
            "ANFIS (8 rules)": anfis.predict(X_val_s) / 100}
val_results = pd.DataFrame({k: evaluate(y_val.values, v) for k, v in pred_val.items()}, index=["MAE", "RMSE"]).T
val_results["R2"] = [r_squared(y_val.values, v) for v in pred_val.values()]
# Reading R2 (validation): the training mean is below 0 because 2022-2023 is more volatile than 2015-2021;
# persistence is only about 0.07 (it copies the noise of last week); linear, MLP and ANFIS reach about 0.23-0.25.
print("\n== Validation results (MAE, RMSE in percentage points of daily volatility) ==")
print(val_results.round(3).to_string())

print("\n== Test results (MAE, RMSE in percentage points of daily volatility) ==")
pred_test = {"Training mean": np.full(len(y_test), y_train.mean()),
             "Persistence": X_test["vol5"].values,
             "HAR-style linear": lin.predict(X_test_s) / 100,
             "MLP (8 neurons)": mlp.predict(X_test_s) / 100,
             "ANFIS (8 rules)": anfis.predict(X_test_s) / 100}
test_results = pd.DataFrame({k: evaluate(y_test.values, v) for k, v in pred_test.items()}, index=["MAE", "RMSE"]).T
test_results["R2"] = [r_squared(y_test.values, v) for v in pred_test.values()]
# Reading R2 (test): the three learned models explain about a fifth of the variation (0.196-0.207), persistence is
# slightly below 0 and the training mean is about 0 (the test mean equals the training mean). The low level comes from
# the noisy target and unforeseeable shocks, not from the ANFIS; R2 ranks the models like the RMSE and adds no new evidence.
test_results["MAE vs persistence %"] = (1 - test_results["MAE"] / test_results.loc["Persistence", "MAE"]) * 100
test_results["RMSE vs persistence %"] = (1 - test_results["RMSE"] / test_results.loc["Persistence", "RMSE"]) * 100
print(test_results.round(3).to_string())

fig_models = ["Persistence", "HAR-style linear", "MLP (8 neurons)", "ANFIS (8 rules)"]

fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(y_test.index, y_te, c="k", lw=1.2, label="Actual")
for k, c in [("Persistence", "C0"), ("MLP (8 neurons)", "C2"), ("ANFIS (8 rules)", "C3")]:
    ax.plot(y_test.index, pred_test[k] * 100, c=c, lw=0.9, alpha=0.8, label=k)
ax.set_ylabel("Volatility (%)"); ax.set_title("Test period 2024-2025: actual vs forecasts", fontsize=9)
ax.legend(fontsize=7); ax.grid(alpha=0.3); save("test_forecasts.png")
print("\nnegative or tiny forecasts (<0.05 %):", {k: int((v * 100 < 0.05).sum()) for k, v in pred_test.items()})
print("\n== Additional forecast-quality measures (test) ==")
for k in fig_models:
    a_, b_, r2_ = mincer_zarnowitz(y_te, pred_test[k] * 100)
    print(f"{k:18s} QLIKE {qlike(y_te, pred_test[k] * 100):.4f}  MZ intercept {a_:+.3f}  slope {b_:.3f}  MZ R2 {r2_:.3f}")
# MZ R2 (about 0.24-0.25) is higher than the test R2 (about 0.20) because the regression first rescales the forecast by a and b.

print("\n== Error by calendar year and without the April 2025 shock (test MAE) ==")
for label, mask in [("2024", y_test.index.year == 2024), ("2025", y_test.index.year == 2025),
                    ("excl. 2025-03-31..2025-04-30", ~((y_test.index >= "2025-03-31") & (y_test.index <= "2025-04-30")))]:
    print(label, mask.sum(), {k: round(np.abs(y_te[mask] - v[mask] * 100).mean(), 3) for k, v in pred_test.items() if k in fig_models})

thr = y_train.quantile(0.75)
regime = np.where(y_test.values > thr, "turbulent", "calm")
print("\nregimes:", pd.Series(regime).value_counts().to_dict(), "threshold %.2f%%" % (thr * 100))
rows = []
for name, p in pred_test.items():
    e = (y_test.values - p) * 100
    rows.append({"model": name, "MAE calm": np.abs(e[regime == "calm"]).mean(), "MAE turbulent": np.abs(e[regime == "turbulent"]).mean(),
                 "bias calm": e[regime == "calm"].mean(), "bias turbulent": e[regime == "turbulent"].mean()})
print(pd.DataFrame(rows).set_index("model").round(3))

idx = np.arange(0, len(y_test), 5)
print("\nnon-overlapping origins n =", len(idx))
print(pd.DataFrame({k: evaluate(y_test.values[idx], v[idx]) for k, v in pred_test.items()}, index=["MAE", "RMSE"]).T.round(3))
abs_err = {k: np.abs(y_test.values - v) * 100 for k, v in pred_test.items()}
for a_, b_ in [("ANFIS (8 rules)", "Persistence"), ("MLP (8 neurons)", "Persistence"), ("ANFIS (8 rules)", "MLP (8 neurons)"),
               ("ANFIS (8 rules)", "HAR-style linear")]:
    lo, hi = block_boot_ci(abs_err[a_], abs_err[b_])
    print(f"{a_} - {b_}: {(abs_err[a_] - abs_err[b_]).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")

# ---- Figure: forecast vs actual scatter and residual distribution
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True, sharey=True)
for ax, k in zip(axes, ["HAR-style linear", "MLP (8 neurons)", "ANFIS (8 rules)"]):
    ax.scatter(pred_test[k] * 100, y_te, s=6, alpha=0.5)
    lim = [0, 6]; ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_title(k, fontsize=8); ax.set_xlabel("forecast (%)", fontsize=8); ax.grid(alpha=0.3)
axes[0].set_ylabel("actual (%)", fontsize=8); axes[0].set_xlim(0, 4.5); axes[0].set_ylim(0, 6)
plt.tight_layout(); plt.savefig(FIG / "scatter.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(3.4, 2.4))
for k, c in [("Persistence", "C0"), ("MLP (8 neurons)", "C2"), ("ANFIS (8 rules)", "C3")]:
    ax.hist((y_te - pred_test[k] * 100), bins=np.linspace(-1.5, 2.5, 41), histtype="step", lw=1.3, color=c, label=k)
ax.axvline(0, c="k", lw=0.6); ax.set_xlabel("actual - forecast (% per day)", fontsize=8); ax.set_ylabel("days", fontsize=8)
ax.legend(fontsize=6); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "residuals.png", dpi=200); plt.close()
print("residual skew ANFIS %.2f, persistence %.2f" % (pd.Series(y_te - pred_test["ANFIS (8 rules)"] * 100).skew(),
                                                     pd.Series(y_te - pred_test["Persistence"] * 100).skew()))

# ------------------------------------------------------------------ 6. interpretation: what did the ANFIS learn?
print("\n== Rules ==")
mean_, scale_ = scaler.mean_ * 100, scaler.scale_ * 100
centers_pct = anfis.centers * scale_[:, None] + mean_[:, None]
widths_pct = anfis.sigmas * scale_[:, None]
print("centres %:\n", pd.DataFrame(centers_pct, index=INPUTS, columns=["Low", "High"]).round(3))
print("widths %:\n", pd.DataFrame(widths_pct, index=INPUTS, columns=["Low", "High"]).round(3))
theta = anfis.theta.reshape(len(anfis.rules), 4)
slope = theta[:, :3] / scale_
icpt = theta[:, 3] - (theta[:, :3] * mean_ / scale_).sum(axis=1)
short = ["".join("LH"[k] for k in r) for r in anfis.rules]
W = anfis.wbar(X_test_s)
rule_table = pd.DataFrame({"IF": short, "w train": anfis.wbar(X_train_s).mean(axis=0), "w test": W.mean(axis=0),
                           **{f"slope {n}": slope[:, i] for i, n in enumerate(INPUTS)}, "const": icpt}
                          ).sort_values("w train", ascending=False)
print(rule_table.round(3).to_string(index=False))
print("weights by regime:\n", pd.DataFrame({"IF": short, "calm": W[regime == "calm"].mean(axis=0),
                                             "turbulent": W[regime == "turbulent"].mean(axis=0)}).round(3).to_string(index=False))
print("share of days where the largest weight exceeds 0.5 / 0.8:",
      (W.max(axis=1) > 0.5).mean().round(3), (W.max(axis=1) > 0.8).mean().round(3))
print("average effective number of rules (1/sum w^2):", (1 / (W ** 2).sum(axis=1)).mean().round(2))

# ---- how the five layers turn into a forecast: one calm and one turbulent validation day
labels = [" & ".join(f"{INPUTS[f]}={'LOW' if k == 0 else 'HIGH'}" for f, k in enumerate(r)) for r in anfis.rules]
for tag, date in [("calmest validation day", val["vol20"].idxmin()), ("most turbulent validation day", val["vol20"].idxmax())]:
    day = X_val_s[[val.index.get_loc(date)]]
    walk = pd.DataFrame({"rule (IF)": labels, "raw firing w": [f"{v:.1e}" for v in anfis.firing(day)[0]],
                         "normalised w": anfis.wbar(day)[0], "rule forecast %": anfis.rule_outputs(day)[0]})
    walk["contribution %"] = walk["normalised w"] * walk["rule forecast %"]
    print(f"\n{tag}: {date.date()} -> ANFIS forecast {walk['contribution %'].sum():.3f}% | actual {val.loc[date, 'target'] * 100:.3f}%")
    print(walk.round(4).to_string(index=False))

# ---- figure: membership functions (solid = start = final model, dotted = 300 epochs without early stopping)
to_pct = lambda z, f: z * scale_[f] + mean_[f]
fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.6), sharex=True)   # one panel per input, stacked to fit one column of the report
for f, ax in enumerate(axes):
    lo_pct = X_train[INPUTS[f]].min() * 100
    x_pct = np.linspace(0, 3, 500)
    z = (x_pct - mean_[f]) / scale_[f]
    ax.axvspan(0, lo_pct, color="grey", alpha=0.15, label="below smallest training value")
    for k, (name, col) in enumerate([("Low", "C0"), ("High", "C1")]):
        ax.plot(x_pct, ANFIS.gaussian(z, anfis.centers0[f, k], anfis.sigmas0[f, k]), c=col, lw=2, label=f"{name}: start (25% / 75% mark)")
        ax.plot(x_pct, ANFIS.gaussian(z, anfis_long.centers[f, k], anfis_long.sigmas[f, k]), c=col, ls=":", label=f"{name}: after 300 epochs")
        ax.plot(to_pct(anfis.centers0[f, k], f), 1, "o", c=col)
    ax.set_title(INPUTS[f], fontsize=9); ax.set_xlim(0, 3); ax.set_ylabel("membership degree", fontsize=7); ax.grid(alpha=0.3)
axes[-1].set_xlabel("% per day")
axes[0].legend(fontsize=5.5, loc="upper right")
save("membership_functions.png")

# ---- figure: rule weights over the test period (10-day average, for readability only)
W_smooth = pd.DataFrame(W, index=y_test.index).rolling(10, min_periods=1).mean().values
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
a1.plot(y_test.index, y_te, c="k", lw=1); a1.set_ylabel("actual vol %"); a1.grid(alpha=0.3)
a2.stackplot(y_test.index, W_smooth.T, labels=short, alpha=0.9)
a2.set_ylabel("rule weight (10-day avg.)"); a2.set_ylim(0, 1)
a2.legend(title="abs_r, vol5, vol20", ncol=1, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
save("rule_weights.png")
print("\nfigures written to", FIG.resolve())
