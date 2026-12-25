#ifndef LINREG_H
#define LINREG_H

#include <stddef.h>

typedef struct {
    double *weights;
    double bias;
    int epochs;
    double learning_rate;
    double *means;
    double *stds;
    size_t n_features;
} LinearRegression;


/* 
 * Initializes the model into memory with default values.
 */
LinearRegression *lr_create(void);


/*
 * Frees the model from memory.
 */
void lr_destroy(LinearRegression *model);

void lr_free(double *ptr);

/*
 * Fit the given model to the provided data using batch gradient descent.
 *
 * features: 1D row-major array of n_samples * n_features doubles.
 * n_features: Number of columns (features) per sample. Must be >= 1.
 * targets: 1D array of n_samples doubles.
 * n_samples: Number of rows (samples). Must be >= 1.
 *
 * Features are standardized internally; the means and standard deviations are
 * stored on the model. Calling lr_fit again replaces any previous fit.
 *
 * Returns 0 on sucess, -1 on failure.
 */
int lr_fit(LinearRegression *model, const double *features, size_t n_features, const double *targets, size_t n_samples);


/*
 * Invoke a fitted model on the provided features.
 *
 * features: 1D row-major array of model->n_features * n_samples doubles.
 * n_samples: Number of samples represented in features. Must be >= 1.
 *
 * Assumes lr_fit has already been called on the model; Fails otherwise. Features
 * are standardized internally.
 *
 * Returns an array of n_samples doubles on success, NULL on failure.
 */
double *lr_predict(const LinearRegression *model, const double *features, size_t n_samples);

#endif
