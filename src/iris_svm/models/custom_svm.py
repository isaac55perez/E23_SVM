"""Custom SVM implementation using quadprog QP solver"""
import logging
import numpy as np
import quadprog
from typing import Tuple
from .base_svm import BaseSVM


logger = logging.getLogger(__name__)


class CustomSVM(BaseSVM):
    """Custom SVM using quadprog to solve dual QP problem"""

    def __init__(self, C=1.0, kernel='linear', tol=1e-5):
        self.C = C
        self.kernel = kernel
        self.tol = tol
        self.w = None
        self.b = None
        self.support_vectors = None
        self.support_vector_indices = None
        self.alphas = None
        self.X_train = None
        self.y_train = None
        logger.info(f"Initialized CustomSVM: C={C}, kernel={kernel}")

    def _kernel_function(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute kernel matrix"""
        if self.kernel == 'linear':
            return X1 @ X2.T
        raise NotImplementedError(f"Kernel {self.kernel} not implemented")

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomSVM':
        """
        Train SVM by solving dual QP:
        min (1/2) α^T Q α - 1^T α
        s.t. y^T α = 0, 0 <= α_i <= C
        """
        logger.debug(f"Training on {X.shape[0]} samples")

        self.X_train = X
        self.y_train = y
        n = X.shape[0]

        K = self._kernel_function(X, X)
        Y = y.reshape(-1, 1)
        Q = (Y @ Y.T) * K

        G = Q + 1e-8 * np.eye(n)
        a = np.ones(n)

        C_eq = y.reshape(1, -1).astype(float)
        b_eq = np.array([0.0])

        C_ineq = np.vstack([np.eye(n), -np.eye(n)])
        b_ineq = np.hstack([np.zeros(n), -self.C * np.ones(n)])

        try:
            self.alphas = quadprog.solve_qp(
                G, a,
                np.hstack([C_eq.T, C_ineq.T]),
                np.hstack([b_eq, b_ineq]),
                meq=1
            )[0]
        except Exception as e:
            logger.error(f"QP solver failed: {e}")
            raise

        sv_mask = self.alphas > self.tol
        self.support_vector_indices = np.where(sv_mask)[0]
        self.support_vectors = X[sv_mask]

        if self.kernel == 'linear':
            self.w = np.sum(
                (self.alphas[sv_mask] * y[sv_mask]).reshape(-1, 1) * self.support_vectors,
                axis=0
            )

        margin_sv_mask = (self.alphas > self.tol) & (self.alphas < self.C - self.tol)
        if np.any(margin_sv_mask):
            margin_indices = np.where(margin_sv_mask)[0]
            b_values = []
            for idx in margin_indices:
                if self.kernel == 'linear':
                    b_values.append(y[idx] - np.dot(self.w, X[idx]))
                else:
                    k = self._kernel_function(X[sv_mask], X[idx:idx+1]).flatten()
                    b_values.append(
                        y[idx] - np.sum(self.alphas[sv_mask] * y[sv_mask] * k)
                    )
            self.b = np.mean(b_values)
        else:
            self.b = 0.0
            logger.warning("No margin support vectors found")

        logger.info(f"Training complete: {len(self.support_vector_indices)} SVs, "
                   f"w norm={np.linalg.norm(self.w):.4f}, b={self.b:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if self.w is None:
            raise ValueError("Model not trained")

        if self.kernel == 'linear':
            decision = X @ self.w + self.b
        else:
            sv_mask = self.alphas > self.tol
            K = self._kernel_function(X, self.support_vectors)
            decision = np.sum(
                (self.alphas[sv_mask] * self.y_train[sv_mask]) * K,
                axis=1
            ) + self.b

        return np.sign(decision)

    def get_support_vectors(self) -> np.ndarray:
        """Return support vectors"""
        if self.support_vectors is None:
            raise ValueError("Model not trained")
        return self.support_vectors

    def get_hyperplane_params(self) -> Tuple[np.ndarray, float]:
        """Return hyperplane parameters (w, b)"""
        if self.w is None:
            raise ValueError("Model not trained")
        return self.w, self.b

    def get_margin_width(self) -> float:
        """Return margin width (2/||w||)"""
        if self.w is None:
            raise ValueError("Model not trained")
        return 2.0 / np.linalg.norm(self.w)

    def get_num_support_vectors(self) -> int:
        """Return number of support vectors"""
        if self.support_vector_indices is None:
            raise ValueError("Model not trained")
        return len(self.support_vector_indices)
