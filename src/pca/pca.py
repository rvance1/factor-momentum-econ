import numpy as np
import polars as pl

class PCAObject:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None

    def fit_with_covariance_matrix(self, covariance_matrix):
        # Eigen decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Sort eigenvalues and eigenvectors in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        self.explained_variance_ = eigenvalues[sorted_indices]
        self.components_ = eigenvectors[:, sorted_indices]

        # Select the top n_components
        if self.n_components is not None:
            self.components_ = self.components_[:, :self.n_components]
            self.explained_variance_ = self.explained_variance_[:self.n_components]

    def transform(self, X):
        if self.components_ is None:
            raise ValueError("PCA has not been fitted yet.")
        
        # Center the data
        X_centered = X - np.mean(X, axis=0)
        
        # Project the data onto the principal components
        return np.dot(X_centered, self.components_)


class PCAEngine:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.pca_object = PCAObject(n_components)

    def fit(self, X):
        pass

    def transform(self, X):
        pass