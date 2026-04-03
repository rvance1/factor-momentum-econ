import numpy as np
import polars as pl

from factor_momentum import construct_factor_covariance_matrix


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

    @staticmethod
    def transform(components, X):
        # Center the data
        X_centered = X - np.mean(X, axis=0)
        
        # Project the data onto the principal components
        return np.dot(X_centered, components)


class PCAEngine:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.pca_object = PCAObject(n_components)
        self.states = {}

    def fit_rolling(self, factor_returns: pl.DataFrame, window_size: int = 22):
        """Fit the PCA model to the factor returns df. Adds a column for the fitted date as a key to the states dict."""

        dates_raw = factor_returns.get_column("date").unique().sort()
        dates = [date for date, i in zip(dates_raw, np.arange(len(dates_raw))) if i%window_size == 0]
        
        for date in dates:
            cov_mat = construct_factor_covariance_matrix(date_=date).drop("factor_1").to_numpy()
            self.pca_object.fit_with_covariance_matrix(cov_mat)
            self.states[date] = {"components": self.pca_object.components_, "explained_variance": self.pca_object.explained_variance_}

        # Package dates into new column
        dates_stack = pl.DataFrame({"date": dates}).with_columns(pl.col("date").alias("date_key"))

        return (
            factor_returns.join(dates_stack, on="date", how="left")
            .with_columns(
                pl.col("date_key").forward_fill().over("factor")
            )
        )

    def transform_all(self, fitted_factor_returns: pl.DataFrame) -> pl.DataFrame:
        date_keys = fitted_factor_returns.get_column("date_key").unique().sort()
        
        pc_return_chunks = []

        for date in date_keys:
            factor_returns_chunk = fitted_factor_returns.filter(pl.col("date_key").eq(date))
            
            X = (
                factor_returns_chunk
                .drop(["date_key", "lag_ret"])
                .pivot(index="date", on="factor", values="ret")
                .sort("date")
                .drop("date")
                .to_numpy()
            )

            Y = self.pca_object.transform(self.states[date]["components"], X)

            # Package
            dt_col = factor_returns_chunk.get_column("date").unique().sort()
            renaming = {f"column_{i}": f"PC{i+1}" for i in range(Y.shape[1])}

            pc_return_chunks.append(
                pl.DataFrame(Y)
                .insert_column(0, dt_col.alias("date"))
                .rename(renaming)
            )

        return pl.concat(pc_return_chunks).sort("date")