#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script processes the dataset specified via command-line flags, namely,
exactly one of "Car Evaluation," "Wine Quality," "Energy Efficiency," or
"Travel Review Ratings." The script dumps the results to disk in a file named,
dataset + ".out". The accompanying script table.py can generate LaTeX source
for tables that include relevant outputs from the present script, after running
the present script for all four datasets. The command-line flags required are
--cars, --car, or -c for "Car Evaluation,"
--wines, --wine, or -w for "Wine Quality,"
--efficiencies, --efficiency, or -e for "Energy Efficiency," and
--reviews, --review, or -r for "Travel Review Ratings."
The command-line must include flags to select exactly one of those datasets.
There are also command-line flags, --normalize, --norm, or -n, to normalize
covariates prior to processing. The script will automatically try to download
from the repository at the University of California Irvine if the download has
not yet happened and saved the dataset to the working directory. The point of
the present script is to evaluate calibration for non-binary ratings, such as
those in the four datasets mentioned above.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import argparse
import math
import numpy as np
import os
import pandas as pd
import pickle
from ucimlrepo import fetch_ucirepo
import ssl
from dataclasses import dataclass
from itertools import product
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import norm
from statsmodels.base.model import LikelihoodModel
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.api import OLS, add_constant

from nonbin import third_party


# Set some constants.
TRAIN_FRACTION = .75
RANDOM_SEED = 123454321
LOWER_LIMIT_OLS = .05


# Set up the choices for divergence or difference functions.


def absval(x):
    """
    Takes the absolute value of the input.

    Parameters
    ----------
    x : np.ndarray or built-in numerical type
        number(s) for which to take the absolute value

    Returns
    -------
    same type (np.ndarray or built-in numerical type) as the input x
        absolute value of the input (taken entry-wise for np.ndarrays)
    """
    if type(x) is np.ndarray:
        return np.abs(x)
    else:
        return abs(x)


def square(x):
    """
    Takes the square of the input.

    Parameters
    ----------
    x : any type supporting the squaring operation **2
        number(s) for which to take the square

    Returns
    -------
    same type as the input x
        square of the input (taken entry-wise for np.ndarrays)
    """
    return x**2


# Set up a data structure to store predictions.


@dataclass
class Predictions:
    """
    Stores predictions and standard errors from a fitted model.

    Attributes
    ----------
    test : ndarray
        predictions on the test set
    train : ndarray
        predictions on the training set
    test_transformed : ndarray
        argmax or standard normal's CDF of the predictions on the test set
    train_transformed : ndarray
        argmax or standard normal's CDF of the predictions on the training set
    se_test : ndarray
        standard errors on the test set
    se_train : ndarray
        standard errors on the training set
    """
    test: np.ndarray
    train: np.ndarray
    test_transformed: np.ndarray
    train_transformed: np.ndarray
    se_test: np.ndarray = None
    se_train: np.ndarray = None


# Set up a class hierarchy of methods for models from statsmodels.


class ModelMethods:
    """
    Gives the common class for DiscreteMethods and OLSMethods.

    Attributes
    ----------
    ModelClass : LikelihoodModel
        selects a class for the model

    Methods
    -------
    build_filename
        constructs the filename for the PDF file with the calibration plot
    """
    ModelClass: LikelihoodModel

    def build_filename(self, di, weighted, scaled, reweighted):
        """
        Constructs the filename for the PDF file with the calibration plot.

        Parameters
        ----------
        di : callable
            divergence or difference function
        weighted : bool
            flag for whether the scores are weighted averages
        scaled : bool
            flag for whether the scores are scaled
        reweighted : bool
            flag for whether to reweight for prevalence

        Returns
        -------
        str
            filename for the plot
        """
        filename = self.ModelClass.__name__
        filename += '_' + di.__name__
        filename += '_weighted' if weighted else '_unweighted'
        if scaled:
            filename += '_scaled'
        if reweighted:
            filename += '_reweighted'
        filename += '.pdf'
        return filename


class DiscreteMethods(ModelMethods):
    """
    Implements methods shared across OrderedModelMethods and MNLogitMethods.

    Methods
    -------
    calculate_accuracy
        calculates accuracy
    predict_no_constant
        makes predictions for a fitted model without adding an intercept
    responses
        constructs responses based on predictions
    scores
        constructs scores based on predictions
    """
    def calculate_accuracy(self, y_test, preds_test_transformed):
        """
        Calculates accuracy.

        Parameters
        ----------
        y_test : array_like
            targets from the test set
        preds_test_transformed : array_like
            predicted targets on the test set

        Returns
        -------
        float
            accuracy
        """
        return np.asarray(y_test == preds_test_transformed).mean()

    def predict_no_constant(self, results, X_train, X_test):
        """
        Makes predictions for a fitted model without adding an intercept.

        Parameters
        ----------
        results : Results
            fitted model
        X_train : array_like or DataFrame
            covariates from the training set
        X_test : array_like or DataFrame
            covariates from the test set

        Returns
        -------
        Predictions
            predictions for the fitted model from results
        """
        preds_test = results.model.predict(results.params, X_test)
        preds_train = results.model.predict(results.params, X_train)
        preds_test_transformed = preds_test.argmax(1)
        preds_train_transformed = preds_train.argmax(1)
        return Predictions(
            test=preds_test, train=preds_train,
            test_transformed=preds_test_transformed,
            train_transformed=preds_train_transformed)

    def responses(self, di, ya, preds, preds_transformed):
        """
        Constructs responses based on predictions.

        Parameters
        ----------
        di : callable
            divergence or difference function for calculating similarities
        ya : array_like
            targets
        preds : array_like
            predictions in the form of a distribution for each example
        preds_transformed : array_like
            argmax of each prediction's distribution

        Returns
        -------
        array_like
            responses
        """
        return 1 - di((ya - preds_transformed) / (preds.shape[1] - 1))

    def scores(self, di, weighted, ya, preds, preds_transformed):
        """
        Constructs scores based on predictions.

        Parameters
        ----------
        di : callable
            divergence or difference function for calculating similarities
        weighted : bool
            flag for whether the scores are to be weighted averages over preds
        ya : array_like
            targets
        preds : array_like
            predictions in the form of a distribution for each example
        preds_transformed : array_like
            argmax of each prediction's distribution

        Returns
        -------
        array_like
            scores
        """
        if weighted:
            return [
                sum(
                    preds[k][j] * (
                        1 - di(
                            (j - preds_transformed[k]) / (preds.shape[1] - 1)))
                    for j in range(preds.shape[1]))
                for k in range(len(preds_transformed))]
        else:
            return [
                preds[k][preds_transformed[k]]
                for k in range(len(preds_transformed))]


class OrderedModelMethods(DiscreteMethods):
    """
    Implements methods for ordinal logistic regression.

    Methods
    -------
    fit
        fits an OrderedModel
    predict
        makes predictions for a fitted model
    """
    ModelClass = OrderedModel

    def fit(self, X_train, y_train):
        """
        Fits an OrderedModel.

        Parameters
        ----------
        X_train : array_like or DataFrame
            covariates from the training set
        y_train : array_like or DataFrame
            targets from the training set

        Returns
        -------
        Results
            fitted model
        """
        model = self.ModelClass(y_train, X_train, distr='logit')
        return model.fit(method='bfgs', disp=False)

    def predict(self, results, X_train, X_test):
        """
        Makes predictions for a fitted model.

        Parameters
        ----------
        results : Results
            fitted model
        X_train : array_like or DataFrame
            covariates from the training set
        X_test : array_like or DataFrame
            covariates from the test set

        Returns
        -------
        Predictions
            predictions for the fitted model from results
        """
        return self.predict_no_constant(results, X_train, X_test)


class MNLogitMethods(DiscreteMethods):
    """
    Implements methods for multinomial logistic regression.

    _N.B._: This class adds a covariate which is constant in order to include
    a term for an intercept.

    Methods
    -------
    fit
        fits an MNLogit while adding a covariate that is constant
    predict
        makes predictions for a fitted model with adding a constant (intercept)
    """
    ModelClass = MNLogit

    def fit(self, X_train, y_train):
        """
        Fits an MNLogit while adding a covariate that is constant.

        Parameters
        ----------
        X_train : array_like or DataFrame
            covariates from the training set
        y_train : array_like or DataFrame
            targets from the training set

        Returns
        -------
        Results
            fitted model
        """
        X_trainc = add_constant(X_train.copy())
        model = self.ModelClass(y_train, X_trainc)
        return model.fit(method='bfgs', maxiter=10000, gtol=1e-8, disp=False)

    def predict(self, results, X_train, X_test):
        """
        Makes predictions for a fitted model with adding a constant/intercept.

        Parameters
        ----------
        results : Results
            fitted model
        X_train : array_like or DataFrame
            covariates from the training set
        X_test : array_like or DataFrame
            covariates from the test set

        Returns
        -------
        Predictions
            predictions for the fitted model from results
        """
        X_trainc = add_constant(X_train.copy())
        X_testc = add_constant(X_test.copy())
        return self.predict_no_constant(results, X_trainc, X_testc)


class OLSMethods(ModelMethods):
    """
    Implements methods for ordinary least-squares transformed with a probit.

    Methods
    -------
    fit
        fits an OLS
    predict
        makes predictions for a fitted model
    responses
        constructs responses based on predictions
    scores
        constructs scores based on predictions
    """
    ModelClass = OLS

    def fit(self, X_train, y_train):
        """
        Fits an OLS.

        Parameters
        ----------
        X_train : array_like or DataFrame
            covariates from the training set
        y_train : array_like or DataFrame
            targets from the training set

        Returns
        -------
        Results
            fitted model
        """
        shrink = LOWER_LIMIT_OLS
        transformed = y_train * (1 - 2 * shrink) + shrink
        transformed = ndtri(transformed)
        model = self.ModelClass(transformed, X_train)
        return model.fit(disp=False)

    def predict(self, results, X_train, X_test):
        """
        Makes predictions for a fitted model.

        Parameters
        ----------
        results : Results
            fitted model
        X_train : array_like or DataFrame
            covariates from the training set
        X_test : array_like or DataFrame
            covariates from the test set

        Returns
        -------
        Predictions
            predictions for the fitted model from results
        """
        preds_test = results.model.predict(results.params, X_test)
        preds_train = results.model.predict(results.params, X_train)
        se_test = np.array(results.get_prediction(X_test).se_obs)
        se_train = np.array(results.get_prediction(X_train).se_obs)
        preds_test2 = results.get_prediction(X_test).summary_frame()['mean']
        preds_train2 = results.get_prediction(X_train).summary_frame()['mean']
        assert np.linalg.norm(preds_test - preds_test2) == 0
        assert np.linalg.norm(preds_train - preds_train2) == 0
        return Predictions(
            test=preds_test, train=preds_train,
            test_transformed=ndtr(preds_test),
            train_transformed=ndtr(preds_train),
            se_test=se_test, se_train=se_train)

    def responses(self, di, ya, preds, preds_transformed):
        """
        Constructs responses based on predictions.

        Parameters
        ----------
        di : callable
            divergence or difference function for calculating similarities
        ya : array_like
            targets
        preds : array_like
            predictions in the form of a single scalar for each example
        preds_transformed : array_like
            CDF of the standard normal distribution applied to each prediction

        Returns
        -------
        array_like
            responses
        """
        return 1 - di(ya - preds_transformed)

    def scores(self, di, weighted, ya, preds, preds_transformed, se):
        """
        Constructs scores based on predictions.

        Parameters
        ----------
        di : callable
            divergence or difference function for calculating similarities
        weighted : bool
            flag for whether the scores are to be weighted averages over preds
        ya : array_like
            targets
        preds : array_like
            predictions in the form of a single scalar for each example
        preds_transformed : array_like
            CDF of the standard normal distribution applied to each prediction
        se : array_like
            standard errors of the predictions

        Returns
        -------
        array_like
            scores
        """
        if weighted:
            s = np.zeros((preds.size))
            for k in range(preds.size):
                if se[k] < 1e-6:
                    s[k] = 1
                else:
                    eps = 1e-10
                    if se[k] < 1:
                        eps /= se[k]
                    ulimit = math.sqrt(math.log(1 / eps) * 2) * se[k]
                    ulimit += abs(preds[k])
                    lims = [(-ulimit, preds[k]), (preds[k], ulimit)]
                    s[k] = 1
                    for (a, b) in lims:
                        c = 1 / math.sqrt(2 * math.pi * se[k]**2)
                        half, _ = quad(
                            lambda v, c=c, k=k:
                            c * di(ndtr(v) - ndtr(preds[k]))
                            * np.exp(-((v - preds[k])**2 / (2 * se[k]**2))),
                            a, b, epsabs=1e-6, epsrel=1)
                        s[k] -= half
            return s
        else:
            s = 1 / se / math.sqrt(2 * math.pi)
            s = np.minimum(s, 1)
            print(f'(s == 0).sum() = {(s == 0).sum()}')
            return s


# Construct dataset-specific initializations.


def _init_covars_cars(dataset):
    X = dataset.data.features
    X = X.replace({'low': 0, 'med': 1, 'high': 2, 'vhigh': 3})
    X = X.replace({'2': 2, '3': 3, '4': 4, '5more': 5})
    X = X.replace({'2': 2, '4': 4, 'more': 6})
    X = X.replace({'small': 0, 'med': 1, 'big': 2})
    X = X.replace({'low': 0, 'med': 1, 'high': 2})
    return X


def _init_targets_cars(dataset):
    y = dataset.data.targets
    y = y.replace({'unacc': 0, 'acc': 1, 'good': 2, 'vgood': 3})
    return y


def _init_covars_efficiencies(dataset):
    X = dataset.data.features
    # Adding a constant explicitly ensures that the goodness-of-fit statistics,
    # that are computed by default, use the right number of degrees of freedom.
    return add_constant(X)


def _init_targets_efficiencies(dataset):
    y = dataset.data.targets
    y = y.drop('Y2', axis=1)
    y = y - y.min()
    y = y / y.max()
    return y


def _init_covars_reviews(dataset):
    X = dataset.data.features
    # Work on a copy of the covariates, since we will use one as the targets.
    X = X.copy().drop('restaurants', axis=1)
    X = X.drop('burger/pizza shops', axis=1)
    X = X.drop('local services', axis=1)
    X = X.drop('gardens', axis=1)
    # Adding a constant explicitly ensures that the goodness-of-fit statistics,
    # that are computed by default, use the right number of degrees of freedom.
    return add_constant(X)


def _init_targets_reviews(dataset):
    # Override the default of using dataset.data.targets for these reviews.
    y = dataset.data.features['restaurants']
    y = y / y.max()
    return y


def _init_covars_wines(dataset):
    X = dataset.data.features
    # Drop the red wines.
    return X[1599:]


def _init_targets_wines(dataset):
    y = dataset.data.targets
    # Drop the red wines.
    y = y[1599:]
    y = y.replace({3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6})
    return y


DATASET_CONFIGS = {
    'Car Evaluation': {
        'cli_flags': ['--cars', '--car', '-c'],
        'cli_dest': 'cars',
        'methods': [OrderedModelMethods(), MNLogitMethods()],
        'init_covars': _init_covars_cars,
        'init_targets': _init_targets_cars},
    'Energy Efficiency': {
        'cli_flags': ['--efficiencies', '--efficiency', '-e'],
        'cli_dest': 'efficiencies',
        'methods': [OLSMethods()],
        'init_covars': _init_covars_efficiencies,
        'init_targets': _init_targets_efficiencies},
    'Travel Review Ratings': {
        'cli_flags': ['--reviews', '--review', '-r'],
        'cli_dest': 'reviews',
        'methods': [OLSMethods()],
        'init_covars': _init_covars_reviews,
        'init_targets': _init_targets_reviews},
    'Wine Quality': {
        'cli_flags': ['--wines', '--wine', '-w'],
        'cli_dest': 'wines',
        'methods': [OrderedModelMethods(), MNLogitMethods()],
        'init_covars': _init_covars_wines,
        'init_targets': _init_targets_wines}}


# Construct auxiliary, helper functions.


def assess_calibration(
        methods, di, scaled, reweighted, r_train, s_train, r_test, s_test,
        w_train, w_test, common):
    """
    Sorts scores, scaled if apropos, runs cumulative, and computes P-values.

    Parameters
    ----------
    methods : ModelMethods
        methods for one of the ModelMethods
    di : callable
        divergence or difference function for calculating similarities
    scaled : bool
        flag for whether to scale the scores so that the average of the scores
        on the training set is equal to the average of the responses there
    reweighted : bool
        flag for whether to downweight high similarities approximately
        proportionally to the observed prevalence of low similarities
    r_train : array_like
        responses on the training set
    s_train : array_like
        scores on the training set
    r_test : array_like
        responses on the test set
    s_test : array_like
        scores on the test set
    w_train : array_like
        weights on the training set (unused if reweighted or scaled is False)
    w_test : array_like
        weights on the test set (unused if reweighted is False)
    common : dict
        names of parameters (as keys) and their associated values (as values)
        being included when storing in the output list out

    Returns
    -------
    list of dicts
        measures of calibration
    """
    out = []
    if scaled:
        # Flatten the scores for the test set.
        s_test = np.array(s_test).flatten()
        # Normalize the scores for the test set based on the training set.
        if reweighted:
            s_test *= np.array(r_train * w_train).sum()
            s_test /= np.array(s_train * w_train).sum()
        else:
            s_test *= np.array(r_train).sum()
            s_test /= np.array(s_train).sum()
        # Clip scores above 1 down to 1.
        s_test = np.minimum(s_test, 1)
    # Sort the scores and rearrange the inputs for cumulative.
    s_test = np.array(s_test).flatten()
    p_test = np.argsort(s_test)
    r_test = np.array(r_test).flatten()[p_test]
    s_test = np.array(s_test).flatten()[p_test]
    if reweighted:
        w_test = np.array(w_test).flatten()[p_test]
    # Assess calibration.
    filename = methods.build_filename(
        di, common['weighted'], scaled, reweighted)
    majorticks = 8
    minorticks = 100
    kwargs = {'filename': filename}
    if reweighted:
        kwargs['weights'] = w_test
    if np.unique(s_test).size == 1:
        if w_test is None:
            kuiper = abs(np.average(r_test - s_test))
            scale = np.std(r_test) / math.sqrt(len(r_test))
        else:
            w = w_test / np.sum(w_test)
            diffs = r_test - s_test
            kuiper = abs(np.sum(diffs * w))
            scale = math.sqrt(np.sum((diffs - np.sum(diffs * w))**2 * w**2))
        kolmogorov_smirnov = kuiper
        # Calculate asymptotic P-values using the central limit theorem.
        p_kuiper = 2 - 2 * norm.cdf(kuiper / scale)
        p_kolmogorov_smirnov = 2 - 2 * norm.cdf(kolmogorov_smirnov / scale)
    else:
        kuiper, kolmogorov_smirnov, scale = third_party.cumulative(
            r_test, s_test, s_test, majorticks, minorticks, **kwargs)
        # Calculate P-values.
        p_kuiper = 1 - third_party.kuiper(kuiper / scale)
        p_kolmogorov_smirnov = 1 - third_party.kolmogorov_smirnov(
            kolmogorov_smirnov / scale)
    print(f'kuiper = {kuiper}')
    print(f'kolmogorov_smirnov = {kolmogorov_smirnov}')
    print(f'scale = {scale}')
    print(f'p_kuiper = {p_kuiper}')
    print('p_kolmogorov_smirnov = ' + f'{float(p_kolmogorov_smirnov)}')
    out.append({**common, 'kuiper': float(kuiper)})
    out.append({**common, 'kolmogorov_smirnov': float(kolmogorov_smirnov)})
    out.append({**common, 'scale': float(scale)})
    out.append({**common, 'p_kuiper': float(p_kuiper)})
    out.append({**common, 'p_kolmogorov_smirnov': float(p_kolmogorov_smirnov)})
    # Return the full list of results.
    return out


def fit_and_assess(
        methods, di, scaled, weighted, reweighted, X_train, X_test, y_train,
        y_test):
    """
    Fits a model, computes scores and responses, and assesses calibration.

    Parameters
    ----------
    methods : ModelMethods
        methods for one of the ModelMethods
    di : callable
        divergence or difference function for calculating similarities
    scaled : bool
        flag for whether to scale the scores so that the average of the scores
        on the training set is equal to the average of the responses there
    weighted : bool
        flag for whether the scores are weighted averages over the preds
    reweighted : bool
        flag for whether to downweight high similarities approximately
        proportionally to the observed prevalence of low similarities
    X_train : array_like
        covariates from the training set
    X_test : array_like
        covariates from the test set
    y_train : array_like
        targets from the training set
    y_test : array_like
        targets from the test set

    Returns
    -------
    list of dicts
        measures of calibration
    """
    out = []
    print()
    print(f'ModelClass = {methods.ModelClass.__name__}')
    print(f'scaled = {scaled}')
    print(f'weighted = {weighted}')
    print(f'reweighted = {reweighted}')
    print(f'di.__name__ = {di.__name__}')
    common = {
        'ModelClass': methods.ModelClass.__name__, 'scaled': scaled,
        'weighted': weighted, 'reweighted': reweighted, 'di_func': di.__name__}
    # Fit the model.
    results = methods.fit(X_train, y_train)
    # Make predictions.
    pred = methods.predict(results, X_train, X_test)
    # Convert the targets to numpy arrays.
    y_testa = np.asarray(y_test).flatten()
    y_traina = np.asarray(y_train).flatten()
    print(f'len(y_test) = {len(y_test)}')
    # Calculate accuracies and errors.
    if hasattr(methods, 'calculate_accuracy'):
        accuracy = methods.calculate_accuracy(y_testa, pred.test_transformed)
        print(f'accuracy = {accuracy}')
        out.append({**common, 'accuracy': float(accuracy)})
    rmse = np.linalg.norm(
        (y_testa - pred.test_transformed) / np.max(y_testa)
        / math.sqrt(len(y_testa)))
    print(f'rmse = {rmse}')
    out.append({**common, 'rmse': float(rmse)})
    # Compute scores and responses for the training and test sets.
    rs = {}
    ss = {}
    ws = {}
    train_pars = (
        'training', y_traina, pred.train, pred.train_transformed,
        pred.se_train)
    test_pars = (
        'test', y_testa, pred.test, pred.test_transformed, pred.se_test)
    for set_name, ya, preds, preds_transformed, se in [train_pars, test_pars]:
        r = methods.responses(di, ya, preds, preds_transformed)
        if se is None:
            s = methods.scores(di, weighted, ya, preds, preds_transformed)
        else:
            s = methods.scores(di, weighted, ya, preds, preds_transformed, se)
        if reweighted:
            # Construct the weights for reweighting.
            prevalence = (1 - r).sum() / r.size
            print(f'prevalence on the {set_name} set = {prevalence}')
            if set_name == 'test':
                out.append({**common, 'prevalence': float(prevalence)})
            w = 1 - r + r * prevalence
            ws[set_name] = w.copy()
        rs[set_name] = r.copy()
        ss[set_name] = s.copy()
    # Assess calibration.
    out.extend(assess_calibration(
        methods, di, scaled, reweighted,
        rs['training'], ss['training'], rs['test'], ss['test'],
        ws['training'] if reweighted else None,
        ws['test'] if reweighted else None, common))
    return out


def load_or_fetch_dataset(dataset_name):
    """
    Loads a dataset from a local cache or fetches it from UCI's ML Repository.

    Parameters
    ----------
    dataset_name : str
        name of the dataset to load

    Returns
    -------
    dotdict
        the fetched or loaded dataset object
    """
    filename = dataset_name + '.pkl'
    if not os.path.isfile(filename):
        # Download dataset.
        print(
            'retrieving data for ' + dataset_name
            + ' from the remote server...')
        try:
            # Retrieve the dataset.
            dataset = fetch_ucirepo(dataset_name)
        except Exception:
            # Disable verification of the SSL certificate.
            save_create_default_context = ssl.create_default_context
            save_create_default_https_context = \
                ssl._create_default_https_context
            ssl.create_default_context = ssl._create_unverified_context
            ssl._create_default_https_context = ssl._create_unverified_context
            try:
                # Retrieve the dataset.
                dataset = fetch_ucirepo(dataset_name)
            finally:
                # Enable verification of the SSL certificate again.
                ssl.create_default_context = save_create_default_context
                ssl._create_default_https_context = \
                    save_create_default_https_context
        # Serialize dataset to filename.
        with open(filename, 'wb') as f:
            pickle.dump(dataset, f)
    else:
        # Read dataset from filename.
        print(
            'reading data for ' + dataset_name
            + ' from a copy cached on disk...')
        with open(filename, 'rb') as f:
            dataset = pickle.load(f)
    return dataset


def check_array(name, arr):
    """
    Prints warnings if arr contains NaNs or infs.

    Parameters
    ----------
    name : str
        name of the array to print in any warning
    arr : np.ndarray
        array to check

    Returns
    -------
    None
    """
    if np.any(np.isnan(arr)):
        print(f'{name} contains {np.isnan(arr).sum()} NaNs')
    if np.any(np.isinf(arr)):
        print(f'{name} contains {np.isinf(arr).sum()} infs')


if __name__ == '__main__':
    # Parse the command-line arguments.
    parser = argparse.ArgumentParser()
    # Add arguments for the various datasets.
    for _, config in DATASET_CONFIGS.items():
        dest = config['cli_dest']
        parser.add_argument(
            *config['cli_flags'], dest=dest, action='store_true')
        parser.set_defaults(**{dest: False})
    # Add additional, optional arguments to normalize the covariates.
    parser.add_argument(
        '--normalize', '--norm', '-n', dest='normalize', action='store_true')
    parser.set_defaults(normalize=False)
    # Form clargs.
    clargs = parser.parse_args()
    # Check that exactly one dataset got flagged.
    flags = clargs.__dict__.copy()
    del flags['normalize']
    if np.sum(np.array(list(flags.values()))) != 1:
        raise ValueError(
            'The command-line input must flag exactly one dataset.')
    # Determine the name of the flagged dataset.
    for name, config in DATASET_CONFIGS.items():
        if flags[config['cli_dest']]:
            dataset_name = name

    # Avoid warnings about a deprecated feature.
    pd.set_option('future.no_silent_downcasting', True)

    # Set up the random number generator.
    rng = np.random.default_rng(seed=RANDOM_SEED)

    # Read the data, downloading from the Web if necessary.
    dataset = load_or_fetch_dataset(dataset_name)

    # Set the configs for the chosen dataset.
    config = DATASET_CONFIGS[dataset_name]

    # Set up the covariates.
    X = config['init_covars'](dataset)
    X = X.infer_objects()
    print(f'X.dtypes = \n{X.dtypes}\n')
    # Set up the targets.
    y = config['init_targets'](dataset)
    y = y.infer_objects()
    print(f'y.dtypes = {y.dtypes}\n')
    m = len(y)
    print(f'm = len(y) = {m}')

    # Randomly permute the rows.
    perm = rng.permutation(m)
    X = X.iloc[perm]
    y = y.iloc[perm]

    # Set the training fraction and size.
    train_frac = TRAIN_FRACTION
    n = round(train_frac * m)

    # Extract training and test sets.
    X_train = X.iloc[:n]
    X_test = X.iloc[n:]
    y_train = y.iloc[:n]
    y_test = y.iloc[n:]
    if clargs.normalize:
        # Convert the covariates to numpy arrays.
        X_train = np.asarray(X_train)
        X_test = np.asarray(X_test)
        # Be sure to normalize by the same factors from the training set.
        factors = np.max(np.abs(X_train), axis=0)
        X_train = X_train / factors
        X_test = X_test / factors
        for name in ['X_train', 'X_test']:
            check_array(name, locals()[name])
        # Convert the targets to numpy arrays.
        y_train = np.asarray(y_train).flatten()
        y_test = np.asarray(y_test).flatten()
        for name in ['y_train', 'y_test']:
            check_array(name, locals()[name])

    # Fit the data and assess calibration, recording results in the list out.
    out = []
    # scaled scales the scores such that (on the training set) the average
    # response equals the average score; note that the maximum score can
    # then exceed 1 on the test set, requiring clipping down to 1.
    # weighted takes a weighted average over the entire distribution
    # of likelihoods, not restricting to only the maximum likelihood.
    # reweighted downweights small differences so as not to
    # overwhelm large differences when the prevalence of the latter is low.
    # The distance or divergence di can be either absval or square.
    combos = product(
        config['methods'], [True, False], [True, False],
        [False, True], [absval, square])
    for methods, scaled, weighted, reweighted, di in combos:
        out.extend(fit_and_assess(
            methods, di, scaled, weighted, reweighted,
            X_train, X_test, y_train, y_test))

    # Dump the output to a pickle file.
    filename = dataset_name + '.out'
    with open(filename, 'wb') as f:
        pickle.dump(out, f)
