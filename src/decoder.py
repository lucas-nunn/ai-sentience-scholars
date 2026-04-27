from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import f_oneway


def _config_index_from_u(u: NDArray[np.integer]) -> NDArray[np.int_]:
    u_arr = np.asarray(u, dtype=int)
    if u_arr.ndim != 2 or u_arr.shape[1] != 2:
        raise ValueError(f"u must have shape (n_epochs, 2); got {u_arr.shape}")
    return 2 * u_arr[:, 0] + u_arr[:, 1]


def _validate_q(
    q_dish: NDArray[np.float64],
    n_epochs: int | None = None,
) -> NDArray[np.float64]:
    q_arr = np.asarray(q_dish, dtype=float)
    if q_arr.ndim != 2 or q_arr.shape[1] != 4:
        raise ValueError(f"q_dish must have shape (n_epochs, 4); got {q_arr.shape}")
    if n_epochs is not None and q_arr.shape[0] != n_epochs:
        raise ValueError(f"q_dish has {q_arr.shape[0]} epochs; expected {n_epochs}")
    return q_arr


def _floor_and_normalize(q: NDArray[np.float64], eps: float) -> NDArray[np.float64]:
    if not (0.0 <= eps < 0.25):
        raise ValueError("eps must satisfy 0 <= eps < 0.25")
    q_out = np.clip(q, eps, 1.0 - eps)
    q_out /= q_out.sum(axis=-1, keepdims=True)
    if eps > 0:
        q_out = q_out * (1.0 - q_out.shape[1] * eps) + eps
    return q_out


def confusion_matrix_by_trial(
    q_dish: NDArray[np.float64],
    u: NDArray[np.integer],
    trials: NDArray[np.integer],
    normalize: bool = True,
) -> dict[int, NDArray[np.float64]]:
    """Return trial-indexed confusion matrices in k = 2*h1 + h2 order.

    Rows are true configs and columns are predicted configs. When normalize is
    true, each non-empty row is converted to P(predicted config | true config).
    """
    u_arr = np.asarray(u, dtype=int)
    trial_arr = np.asarray(trials, dtype=int)
    if trial_arr.shape != (u_arr.shape[0],):
        raise ValueError(
            f"trials must have shape ({u_arr.shape[0]},); got {trial_arr.shape}"
        )
    q_arr = _validate_q(q_dish, n_epochs=u_arr.shape[0])

    k_true = _config_index_from_u(u_arr)
    k_pred = np.argmax(q_arr, axis=1)
    matrices: dict[int, NDArray[np.float64]] = {}
    for trial in np.unique(trial_arr):
        matrix = np.zeros((4, 4), dtype=float)
        mask = trial_arr == trial
        for true_k, pred_k in zip(k_true[mask], k_pred[mask]):
            matrix[true_k, pred_k] += 1.0
        if normalize:
            row_sums = matrix.sum(axis=1, keepdims=True)
            matrix = np.divide(
                matrix,
                row_sums,
                out=np.zeros_like(matrix),
                where=row_sums > 0,
            )
        matrices[int(trial)] = matrix
    return matrices


def mean_posterior_by_true_config(
    q_dish: NDArray[np.float64],
    u: NDArray[np.integer],
) -> NDArray[np.float64]:
    """Mean posterior mass by true config in k = 2*h1 + h2 order."""
    u_arr = np.asarray(u, dtype=int)
    q_arr = _validate_q(q_dish, n_epochs=u_arr.shape[0])
    k_true = _config_index_from_u(u_arr)
    matrix = np.full((4, 4), np.nan, dtype=float)
    for true_k in range(4):
        mask = k_true == true_k
        if mask.any():
            matrix[true_k] = q_arr[mask].mean(axis=0)
    return matrix


def plot_confusion_matrices(
    matrices: dict[int, NDArray[np.float64]],
    trial_order: list[int] | NDArray[np.integer] | None = None,
    axes=None,
    cmap: str = "Blues",
    title: str | None = None,
):
    """Plot trial-indexed confusion matrices and return (fig, axes)."""
    import matplotlib.pyplot as plt

    labels = ["(0,0)", "(0,1)", "(1,0)", "(1,1)"]
    if trial_order is None:
        trial_order = sorted(matrices)
    trial_order = [int(trial) for trial in trial_order]
    n_plots = len(trial_order)
    if axes is None:
        n_cols = min(5, n_plots)
        n_rows = int(np.ceil(n_plots / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 2.6 * n_rows))
    else:
        axes_arr = np.asarray(axes)
        fig = axes_arr.ravel()[0].figure
    axes_arr = np.asarray(axes).ravel()

    im = None
    for ax, trial in zip(axes_arr, trial_order):
        matrix = np.asarray(matrices[trial], dtype=float)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap)
        ax.set_title(f"trial {trial}")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(4))
        ax.set_yticklabels(labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    for ax in axes_arr[n_plots:]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes_arr[:n_plots], fraction=0.025, pad=0.02)
    if title is not None:
        fig.suptitle(title)
    return fig, axes


def plot_posterior_mass_matrix(
    matrix: NDArray[np.float64],
    ax=None,
    cmap: str = "viridis",
    title: str | None = None,
):
    """Plot mean q(config) by true config and return (fig, ax)."""
    import matplotlib.pyplot as plt

    labels = ["(0,0)", "(0,1)", "(1,0)", "(1,1)"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
    else:
        fig = ax.figure
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xlabel("posterior config")
    ax.set_ylabel("true config")
    ax.set_title(title or "Mean posterior mass")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig, ax


class Decoder:
    def fit(
        self,
        x: NDArray[np.integer],
        u: NDArray[np.integer],
        f_threshold: float = 2.0,
        corr_threshold: float = 0.1,
    ) -> "Decoder":
        """Fit the spike-count decoder on labelled epochs.

        Parameters
        ----------
        x : (n_epochs, 64) int array
            Spike counts.
        u : (n_epochs, 2) int array
            Hidden source values.
        f_threshold : float
            F-statistic threshold for "responsive" electrodes.
        corr_threshold : float
            Minimum |correlation| to assign electrode to a u-preference group.
        """
        x_arr = np.asarray(x, dtype=float)
        u_arr = np.asarray(u, dtype=int)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if u_arr.shape != (x_arr.shape[0], 2):
            raise ValueError(
                f"u must have shape ({x_arr.shape[0]}, 2); got {u_arr.shape}"
            )

        self.f_threshold = float(f_threshold)
        self.corr_threshold = float(corr_threshold)

        self.f_stats = self._f_stats(x_arr, u_arr)
        self.corrs = np.column_stack(
            [
                self._corr_by_electrode(x_arr, u_arr[:, 0]),
                self._corr_by_electrode(x_arr, u_arr[:, 1]),
            ]
        )

        abs_corrs = np.abs(self.corrs)
        responsive = self.f_stats >= self.f_threshold
        dominant = np.argmax(abs_corrs, axis=1)
        strong = abs_corrs.max(axis=1) >= self.corr_threshold

        self.U1_set = np.flatnonzero(responsive & strong & (dominant == 0)).astype(int)
        self.U2_set = np.flatnonzero(responsive & strong & (dominant == 1)).astype(int)
        assigned = np.zeros(x_arr.shape[1], dtype=bool)
        assigned[self.U1_set] = True
        assigned[self.U2_set] = True
        self.ambiguous = np.flatnonzero(~assigned).astype(int)

        if self.U1_set.size == 0:
            raise ValueError(
                "Decoder fit produced an empty U1_set; thresholds are too aggressive "
                "or this culture has no detectable u_1-preferring electrodes."
            )
        if self.U2_set.size == 0:
            raise ValueError(
                "Decoder fit produced an empty U2_set; thresholds are too aggressive "
                "or this culture has no detectable u_2-preferring electrodes."
            )

        x_tilde_1 = x_arr[:, self.U1_set].sum(axis=-1)
        x_tilde_2 = x_arr[:, self.U2_set].sum(axis=-1)
        self.norm_1 = float(np.percentile(x_tilde_1, 95))
        self.norm_2 = float(np.percentile(x_tilde_2, 95))
        if self.norm_1 <= 0:
            raise ValueError(
                "Decoder fit produced norm_1 <= 0; U1 pooled spike counts are all zero."
            )
        if self.norm_2 <= 0:
            raise ValueError(
                "Decoder fit produced norm_2 <= 0; U2 pooled spike counts are all zero."
            )

        self.n_electrodes_ = x_arr.shape[1]
        return self

    def predict(self, x: NDArray[np.integer], eps: float = 1e-6) -> NDArray[np.float64]:
        """Decode spike counts into posteriors over hidden-source configs.

        Parameters
        ----------
        x : (n_epochs, 64) int array
            Spike counts.
        eps : float
            Floor on q_dish entries to prevent log(0) downstream.

        Returns
        -------
        q_dish : (n_epochs, 4) float array
            Decoded posterior, k = 2*h_1 + h_2 column convention.
        """
        if not hasattr(self, "U1_set") or not hasattr(self, "U2_set"):
            raise ValueError("Decoder must be fitted before predict().")

        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if x_arr.shape[1] != self.n_electrodes_:
            raise ValueError(f"x has {x_arr.shape[1]} electrodes; expected {self.n_electrodes_}")
        if not (0.0 <= eps < 0.25):
            raise ValueError("eps must satisfy 0 <= eps < 0.25")

        x_tilde_1 = x_arr[:, self.U1_set].sum(axis=-1)
        x_tilde_2 = x_arr[:, self.U2_set].sum(axis=-1)
        p_1 = np.clip(x_tilde_1 / self.norm_1, 0.0, 1.0)
        p_2 = np.clip(x_tilde_2 / self.norm_2, 0.0, 1.0)

        q_dish = np.empty((x_arr.shape[0], 4), dtype=float)
        q_dish[:, 0] = (1.0 - p_1) * (1.0 - p_2)
        q_dish[:, 1] = (1.0 - p_1) * p_2
        q_dish[:, 2] = p_1 * (1.0 - p_2)
        q_dish[:, 3] = p_1 * p_2
        return _floor_and_normalize(q_dish, eps)

    @staticmethod
    def _corr_by_electrode(
        x: NDArray[np.float64],
        y: NDArray[np.integer],
    ) -> NDArray[np.float64]:
        x_centered = x - x.mean(axis=0, keepdims=True)
        y_centered = y.astype(float) - y.mean()
        denom = np.sqrt(
            (x_centered * x_centered).sum(axis=0) * (y_centered * y_centered).sum()
        )
        numer = (x_centered * y_centered[:, None]).sum(axis=0)
        return np.divide(
            numer,
            denom,
            out=np.zeros(x.shape[1], dtype=float),
            where=denom > 0,
        )

    @staticmethod
    def _f_stats(x: NDArray[np.float64], u: NDArray[np.integer]) -> NDArray[np.float64]:
        groups = [
            x[(u[:, 0] == u1) & (u[:, 1] == u2)]
            for u1, u2 in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        f_stats = np.zeros(x.shape[1], dtype=float)
        for electrode in range(x.shape[1]):
            samples = [group[:, electrode] for group in groups]
            if any(sample.size == 0 for sample in samples):
                f_stats[electrode] = 0.0
                continue
            f_value = f_oneway(*samples).statistic
            f_stats[electrode] = 0.0 if not np.isfinite(f_value) else float(f_value)
        return f_stats


class ResidualizedGaussianDecoder:
    """Spike decoder that removes direct-stimulation nuisance structure first."""

    def fit(
        self,
        x: NDArray[np.integer],
        u: NDArray[np.integer],
        s: NDArray[np.integer],
        corr_threshold: float = 0.01,
        drift_order: int = 6,
        use_all_stim_bits: bool | str = "auto",
        max_condition: float = 1e8,
        covariance: str = "shrinkage",
        shrinkage: float = 0.25,
        reg: float = 1e-3,
        prior_smoothing: float = 1e-3,
    ) -> "ResidualizedGaussianDecoder":
        x_arr = np.asarray(x, dtype=float)
        u_arr = np.asarray(u, dtype=int)
        s_arr = np.asarray(s, dtype=float)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if u_arr.shape != (x_arr.shape[0], 2):
            raise ValueError(
                f"u must have shape ({x_arr.shape[0]}, 2); got {u_arr.shape}"
            )
        if s_arr.shape[0] != x_arr.shape[0] or s_arr.ndim != 2:
            raise ValueError(
                f"s must have shape (n_epochs, n_channels); got {s_arr.shape}"
            )
        if covariance not in {"full", "diag", "shrinkage"}:
            raise ValueError("covariance must be one of {'full', 'diag', 'shrinkage'}")
        if not (0.0 <= shrinkage <= 1.0):
            raise ValueError("shrinkage must be between 0 and 1")

        self.corr_threshold = float(corr_threshold)
        self.drift_order = int(drift_order)
        self.max_condition = float(max_condition)
        self.covariance = covariance
        self.shrinkage = float(shrinkage)
        self.reg = float(reg)
        self.prior_smoothing = float(prior_smoothing)
        self.n_electrodes_ = x_arr.shape[1]
        self.n_channels_ = s_arr.shape[1]

        self.include_all_stim_bits_ = self._choose_all_bits(s_arr, use_all_stim_bits)
        raw_design = self._raw_design(s_arr, self.include_all_stim_bits_, self.drift_order)
        self.design_mean_ = raw_design.mean(axis=0)
        self.design_scale_ = raw_design.std(axis=0)
        self.design_mean_[0] = 0.0
        self.design_scale_[0] = 1.0
        self.design_scale_[self.design_scale_ == 0] = 1.0
        design = self._standardize_design(raw_design)

        self.nuisance_beta_ = np.linalg.lstsq(design, x_arr, rcond=None)[0]
        residuals = x_arr - design @ self.nuisance_beta_
        self.training_residuals_ = residuals
        self.corrs = np.column_stack(
            [
                Decoder._corr_by_electrode(residuals, u_arr[:, 0]),
                Decoder._corr_by_electrode(residuals, u_arr[:, 1]),
            ]
        )
        self.f_stats = Decoder._f_stats(residuals, u_arr)

        abs_corrs = np.abs(self.corrs)
        dominant = np.argmax(abs_corrs, axis=1)
        strong = abs_corrs.max(axis=1) >= self.corr_threshold
        self.U1_set = np.flatnonzero(strong & (dominant == 0)).astype(int)
        self.U2_set = np.flatnonzero(strong & (dominant == 1)).astype(int)
        assigned = np.zeros(x_arr.shape[1], dtype=bool)
        assigned[self.U1_set] = True
        assigned[self.U2_set] = True
        self.ambiguous = np.flatnonzero(~assigned).astype(int)
        if self.U1_set.size == 0:
            raise ValueError("ResidualizedGaussianDecoder produced an empty U1_set.")
        if self.U2_set.size == 0:
            raise ValueError("ResidualizedGaussianDecoder produced an empty U2_set.")

        features = self._features_from_residuals(residuals)
        self.features_ = features
        k_true = _config_index_from_u(u_arr)
        counts = np.bincount(k_true, minlength=4).astype(float)
        self.class_priors_ = (counts + prior_smoothing) / (
            counts.sum() + 4 * prior_smoothing
        )

        global_cov = np.cov(features, rowvar=False)
        if global_cov.ndim == 0:
            global_cov = np.eye(features.shape[1]) * float(global_cov)
        self.class_means_ = np.empty((4, features.shape[1]), dtype=float)
        self.covariances_ = np.empty((4, features.shape[1], features.shape[1]), dtype=float)
        for k in range(4):
            mask = k_true == k
            if not mask.any():
                self.class_means_[k] = features.mean(axis=0)
                cov_k = global_cov
            else:
                class_features = features[mask]
                self.class_means_[k] = class_features.mean(axis=0)
                if class_features.shape[0] > 1:
                    cov_k = np.cov(class_features, rowvar=False)
                else:
                    cov_k = global_cov
            self.covariances_[k] = self._stabilize_covariance(cov_k, global_cov)

        self.precisions_ = np.empty_like(self.covariances_)
        self.log_dets_ = np.empty(4, dtype=float)
        for k in range(4):
            self.precisions_[k] = np.linalg.pinv(self.covariances_[k])
            sign, log_det = np.linalg.slogdet(self.covariances_[k])
            if sign <= 0:
                raise ValueError(
                    "Covariance regularization failed to produce positive determinant."
                )
            self.log_dets_[k] = log_det
        return self

    def predict(
        self,
        x: NDArray[np.integer],
        s: NDArray[np.integer],
        eps: float = 1e-6,
    ) -> NDArray[np.float64]:
        if not hasattr(self, "class_means_"):
            raise ValueError("ResidualizedGaussianDecoder must be fitted before predict().")
        features = self.transform_features(x, s)
        log_probs = np.empty((features.shape[0], 4), dtype=float)
        constant = features.shape[1] * np.log(2.0 * np.pi)
        for k in range(4):
            diff = features - self.class_means_[k]
            mahal = np.einsum("ni,ij,nj->n", diff, self.precisions_[k], diff)
            log_probs[:, k] = (
                np.log(self.class_priors_[k])
                - 0.5 * (constant + self.log_dets_[k] + mahal)
            )
        log_probs -= log_probs.max(axis=1, keepdims=True)
        q = np.exp(log_probs)
        q /= q.sum(axis=1, keepdims=True)
        return _floor_and_normalize(q, eps)

    def transform_features(
        self,
        x: NDArray[np.integer],
        s: NDArray[np.integer],
    ) -> NDArray[np.float64]:
        x_arr = np.asarray(x, dtype=float)
        s_arr = np.asarray(s, dtype=float)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if x_arr.shape[1] != self.n_electrodes_:
            raise ValueError(
                f"x has {x_arr.shape[1]} electrodes; expected {self.n_electrodes_}"
            )
        if s_arr.shape != (x_arr.shape[0], self.n_channels_):
            raise ValueError(
                f"s must have shape ({x_arr.shape[0]}, {self.n_channels_}); "
                f"got {s_arr.shape}"
            )
        raw_design = self._raw_design(s_arr, self.include_all_stim_bits_, self.drift_order)
        design = self._standardize_design(raw_design)
        residuals = x_arr - design @ self.nuisance_beta_
        return self._features_from_residuals(residuals)

    def _features_from_residuals(
        self,
        residuals: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        z1 = residuals[:, self.U1_set].mean(axis=1)
        z2 = residuals[:, self.U2_set].mean(axis=1)
        total = z1 + z2
        contrast = z1 - z2
        return np.column_stack([z1, z2, total, contrast])

    def _standardize_design(self, raw_design: NDArray[np.float64]) -> NDArray[np.float64]:
        return (raw_design - self.design_mean_) / self.design_scale_

    def _choose_all_bits(
        self,
        s: NDArray[np.float64],
        use_all_stim_bits: bool | str,
    ) -> bool:
        if use_all_stim_bits not in {True, False, "auto"}:
            raise ValueError("use_all_stim_bits must be True, False, or 'auto'")
        if use_all_stim_bits is False:
            return False
        candidate = self._raw_design(s, True, self.drift_order)
        rank_ok = np.linalg.matrix_rank(candidate) == candidate.shape[1]
        cond = np.linalg.cond(candidate)
        stable = bool(rank_ok and np.isfinite(cond) and cond <= self.max_condition)
        if use_all_stim_bits is True and not stable:
            raise ValueError(
                "Requested all 32 stimulation bits, but the nuisance design is not "
                "numerically stable with the count regressors."
            )
        return stable

    @staticmethod
    def _raw_design(
        s: NDArray[np.float64],
        include_all_bits: bool,
        drift_order: int,
    ) -> NDArray[np.float64]:
        n_epochs = s.shape[0]
        half = s.shape[1] // 2
        cols = [
            np.ones(n_epochs),
            s.sum(axis=1),
            s[:, :half].sum(axis=1),
            s[:, half:].sum(axis=1),
        ]
        if include_all_bits:
            cols.extend([s[:, i] for i in range(s.shape[1])])
        if drift_order > 0:
            cols.extend(ResidualizedGaussianDecoder._dct_basis(n_epochs, drift_order))
        return np.column_stack(cols)

    @staticmethod
    def _dct_basis(n_epochs: int, order: int) -> NDArray[np.float64]:
        t = np.arange(n_epochs, dtype=float) + 0.5
        basis = [
            np.cos(np.pi * j * t / n_epochs)
            for j in range(1, order + 1)
        ]
        out = np.asarray(basis, dtype=float)
        norms = np.sqrt((out * out).sum(axis=1, keepdims=True))
        return np.divide(out, norms, out=np.zeros_like(out), where=norms > 0)

    def _stabilize_covariance(
        self,
        covariance: NDArray[np.float64],
        global_covariance: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        cov = np.asarray(covariance, dtype=float)
        if cov.ndim == 0:
            cov = np.eye(4) * float(cov)
        if not np.all(np.isfinite(cov)):
            cov = np.asarray(global_covariance, dtype=float)
        diag = np.diag(np.maximum(np.diag(cov), self.reg))
        if self.covariance == "diag":
            stabilized = diag
        elif self.covariance == "shrinkage":
            stabilized = (1.0 - self.shrinkage) * cov + self.shrinkage * diag
        else:
            stabilized = cov
        stabilized = stabilized + self.reg * np.eye(stabilized.shape[0])
        sign, _ = np.linalg.slogdet(stabilized)
        if sign <= 0:
            stabilized = diag + self.reg * np.eye(diag.shape[0])
        return stabilized


class IsomuraFristonDecoder:
    """Paper-style decoder based on source-specific GLM specialisation curves.

    This follows the empirical-response analysis in Isomura & Friston (2018):
    source-specific temporal basis functions are effects of interest, while
    direct stimulation and slow drift are nuisance regressors. The resulting
    predicted specialisation curves are treated as empirical posterior
    confidence over the known binary source schedule.
    """

    def fit(
        self,
        x: NDArray[np.integer],
        u: NDArray[np.integer],
        s: NDArray[np.integer],
        f_threshold: float = 80.0,
        source_order: int = 8,
        drift_order: int = 32,
        fallback_top_n: int = 8,
        min_confidence: float = 0.5,
        max_confidence: float = 0.99,
    ) -> "IsomuraFristonDecoder":
        x_arr = np.asarray(x, dtype=float)
        u_arr = np.asarray(u, dtype=int)
        s_arr = np.asarray(s, dtype=float)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if u_arr.shape != (x_arr.shape[0], 2):
            raise ValueError(
                f"u must have shape ({x_arr.shape[0]}, 2); got {u_arr.shape}"
            )
        if s_arr.shape[0] != x_arr.shape[0] or s_arr.ndim != 2:
            raise ValueError(
                f"s must have shape (n_epochs, n_channels); got {s_arr.shape}"
            )
        if not (0.0 <= min_confidence < max_confidence < 1.0):
            raise ValueError("confidence bounds must satisfy 0 <= min < max < 1")

        self.f_threshold = float(f_threshold)
        self.source_order = int(source_order)
        self.drift_order = int(drift_order)
        self.fallback_top_n = int(fallback_top_n)
        self.min_confidence = float(min_confidence)
        self.max_confidence = float(max_confidence)
        self.n_epochs_ = x_arr.shape[0]
        self.n_electrodes_ = x_arr.shape[1]
        self.n_channels_ = s_arr.shape[1]

        source_basis = self._dct_basis(self.n_epochs_, self.source_order)
        drift_basis = self._dct_basis(self.n_epochs_, self.drift_order)
        source_blocks = [
            source_basis * u_arr[:, [0]],
            source_basis * u_arr[:, [1]],
        ]
        nuisance = np.column_stack([drift_basis, s_arr])
        design = np.column_stack([nuisance, source_blocks[0], source_blocks[1]])
        beta = np.linalg.pinv(design) @ x_arr
        residual = x_arr - design @ beta
        rss_full = (residual * residual).sum(axis=0)
        df_full = max(design.shape[0] - np.linalg.matrix_rank(design), 1)

        self.nuisance_beta_ = beta[: nuisance.shape[1]]
        self.source_beta_ = []
        self.f_stats = np.empty((2, self.n_electrodes_), dtype=float)
        self.source_sets = []
        self.learning_curves_ = np.empty((2, self.n_epochs_), dtype=float)

        for source_idx in range(2):
            block_start = nuisance.shape[1] + source_idx * self.source_order
            block_stop = block_start + self.source_order
            keep = np.ones(design.shape[1], dtype=bool)
            keep[block_start:block_stop] = False
            reduced = design[:, keep]
            reduced_beta = np.linalg.pinv(reduced) @ x_arr
            reduced_residual = x_arr - reduced @ reduced_beta
            rss_reduced = (reduced_residual * reduced_residual).sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                f_stat = ((rss_reduced - rss_full) / self.source_order) / (
                    rss_full / df_full
                )
            f_stat = np.where(np.isfinite(f_stat) & (f_stat > 0), f_stat, 0.0)
            self.f_stats[source_idx] = f_stat

            selected = np.flatnonzero(f_stat >= self.f_threshold)
            if selected.size == 0:
                n_top = max(1, min(self.fallback_top_n, self.n_electrodes_))
                selected = np.argsort(f_stat)[-n_top:]
            self.source_sets.append(selected.astype(int))

            block_beta = beta[block_start:block_stop]
            self.source_beta_.append(block_beta)
            predicted_when_present = source_basis @ block_beta
            curve = predicted_when_present[:, selected].mean(axis=1)
            self.learning_curves_[source_idx] = self._confidence_curve(curve)

        self.U1_set = self.source_sets[0]
        self.U2_set = self.source_sets[1]
        assigned = np.zeros(self.n_electrodes_, dtype=bool)
        assigned[self.U1_set] = True
        assigned[self.U2_set] = True
        self.ambiguous = np.flatnonzero(~assigned).astype(int)
        return self

    def predict(
        self,
        x: NDArray[np.integer],
        u: NDArray[np.integer],
        eps: float = 1e-6,
    ) -> NDArray[np.float64]:
        """Return empirical posteriors in k = 2*h1 + h2 order.

        The paper-style empirical posterior is conditioned on the known source
        schedule used in the GLM analysis. The spike counts determine the
        fitted specialisation curves; the known binary source value determines
        whether each curve supplies P(h_j=1) or P(h_j=0) for an epoch.
        """
        if not hasattr(self, "learning_curves_"):
            raise ValueError("IsomuraFristonDecoder must be fitted before predict().")
        x_arr = np.asarray(x)
        u_arr = np.asarray(u, dtype=int)
        if x_arr.ndim != 2:
            raise ValueError(
                f"x must have shape (n_epochs, n_electrodes); got {x_arr.shape}"
            )
        if x_arr.shape[1] != self.n_electrodes_:
            raise ValueError(
                f"x has {x_arr.shape[1]} electrodes; expected {self.n_electrodes_}"
            )
        if u_arr.shape != (x_arr.shape[0], 2):
            raise ValueError(
                f"u must have shape ({x_arr.shape[0]}, 2); got {u_arr.shape}"
            )

        confidence = self._curves_for_n_epochs(x_arr.shape[0])
        p_h1 = np.where(u_arr[:, 0] == 1, confidence[0], 1.0 - confidence[0])
        p_h2 = np.where(u_arr[:, 1] == 1, confidence[1], 1.0 - confidence[1])

        q = np.empty((x_arr.shape[0], 4), dtype=float)
        q[:, 0] = (1.0 - p_h1) * (1.0 - p_h2)
        q[:, 1] = (1.0 - p_h1) * p_h2
        q[:, 2] = p_h1 * (1.0 - p_h2)
        q[:, 3] = p_h1 * p_h2
        return _floor_and_normalize(q, eps)

    def _confidence_curve(self, curve: NDArray[np.float64]) -> NDArray[np.float64]:
        curve = np.asarray(curve, dtype=float)
        window = max(32, curve.size // 10)
        if curve[-window:].mean() < curve[:window].mean():
            curve = -curve
        lo, hi = np.percentile(curve, [5, 95])
        if hi <= lo:
            scaled = np.linspace(0.0, 1.0, curve.size)
        else:
            scaled = np.clip((curve - lo) / (hi - lo), 0.0, 1.0)
        return self.min_confidence + (self.max_confidence - self.min_confidence) * scaled

    def _curves_for_n_epochs(self, n_epochs: int) -> NDArray[np.float64]:
        if n_epochs == self.n_epochs_:
            return self.learning_curves_
        old_x = np.linspace(0.0, 1.0, self.n_epochs_)
        new_x = np.linspace(0.0, 1.0, n_epochs)
        return np.vstack([
            np.interp(new_x, old_x, self.learning_curves_[source_idx])
            for source_idx in range(2)
        ])

    @staticmethod
    def _dct_basis(n_epochs: int, order: int) -> NDArray[np.float64]:
        order = min(order, n_epochs)
        t = np.arange(n_epochs, dtype=float) + 0.5
        basis = np.column_stack([
            np.cos(np.pi * j * t / n_epochs)
            for j in range(order)
        ])
        norms = np.sqrt((basis * basis).sum(axis=0, keepdims=True))
        return np.divide(basis, norms, out=np.zeros_like(basis), where=norms > 0)
