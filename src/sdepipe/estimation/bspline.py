import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer


def fit_bspline(x, y, n_knots=8, degree=3):
    model = make_pipeline(
        SplineTransformer(n_knots=n_knots, degree=degree, extrapolation="constant"),
        RidgeCV(alphas=np.logspace(-4, 2, 13)),
    )
    return model.fit(x, y)
