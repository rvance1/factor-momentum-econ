import numpy as np
import polars as pl

from factor_momentum import construct_factor_covariance_matrix
from .convariance_matrix import construct_covariance_matrix
from scipy.linalg import orthogonal_procrustes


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

        # FIX: Enforce deterministic signs to prevent arbitrary eigenvector flipping
        for i in range(self.components_.shape[1]):
            max_idx = np.argmax(np.abs(self.components_[:, i]))
            if self.components_[max_idx, i] < 0:
                self.components_[:, i] *= -1

    @staticmethod
    def transform(components, X):
        # Center the data
        X_centered = X
        
        # Project the data onto the principal components
        return np.dot(X_centered, components)


class PCAEngine:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.pca_object = PCAObject(n_components)
        self.states = {}
        self.factor_names = None  # CRITICAL: Store exact factor order

    def fit_rolling(self, factor_returns: pl.DataFrame, window_size: int = 22, procrustes: bool = True):
        self.states = {}

        prev_components = None

        dates_raw = factor_returns.get_column("date").unique().sort()
        dates = [date for date, i in zip(dates_raw, np.arange(len(dates_raw))) if i % window_size == 0]
        
        for date in dates:
            #cov_df_raw = construct_covariance_matrix(factor_returns, 800, date)
            cov_df_raw = construct_factor_covariance_matrix(date)

            if cov_df_raw.is_empty():
                continue

            cov_df = cov_df_raw.drop("factor_1")
            
            # CRITICAL: Capture factor names exactly as they appear in the cov matrix
            if self.factor_names is None:
                self.factor_names = cov_df.columns 
                
            cov_mat = cov_df.to_numpy()
            self.pca_object.fit_with_covariance_matrix(cov_mat)

            # Extract the raw eigenvectors computed by np.linalg.eigh
            current_components = self.pca_object.components_

            # PROCRUSTES FIX 2: Align current components to previous ones
            if prev_components is not None and procrustes:
                # Find rotation matrix R that maps current to previous
                R, scale = orthogonal_procrustes(current_components, prev_components)
                
                # Apply the rotation
                current_components = current_components @ R
            
            # Update prev_components for the next date's loop
            prev_components = current_components

            # Save the ROTATED components into the state dictionary
            self.states[date] = {
                "components": current_components, 
                "explained_variance": self.pca_object.explained_variance_
            }

        dates_stack = pl.DataFrame({"date": list(self.states)}).with_columns(pl.col("date").alias("date_key"))

        return (
            factor_returns.join(dates_stack, on="date", how="left")
            .with_columns(
                pl.col("date_key").forward_fill().shift(1).over("factor")
            )
            .drop_nulls(subset=["date_key"])
        )

    def transform_all(self, fitted_factor_returns: pl.DataFrame) -> pl.DataFrame:
        date_keys = fitted_factor_returns.get_column("date_key").unique().sort()
        pc_return_chunks = []

        for date in date_keys:
            factor_returns_chunk = fitted_factor_returns.filter(pl.col("date_key").eq(date))
            
            # Pivot the dataframe
            pivoted_df = (
                factor_returns_chunk
                .drop(["date_key", "lag_ret"])
                .pivot(index="date", on="factor", values="ret")
                .sort("date")
            )
            
            # CRITICAL FIX: Select the columns in the EXACT order of the covariance matrix
            X = pivoted_df.select(self.factor_names).to_numpy()

            Y = self.pca_object.transform(self.states[date]["components"], X)

            dt_col = pivoted_df.get_column("date")
            renaming = {f"column_{i}": f"PC{i+1}" for i in range(Y.shape[1])}

            pc_return_chunks.append(
                pl.DataFrame(Y)
                .insert_column(0, dt_col.alias("date"))
                .rename(renaming)
            )

        return pl.concat(pc_return_chunks).sort("date")