#include <stdio.h>
#include <stdlib.h>
#include "linreg.h"
#include <math.h>

typedef struct {
    double dw;
    double db;
} Gradient;

static LinearRegression *_lr_init(LinearRegression *model) {
    model->weight = 1;
    model->bias = 0;
    model->epochs = 5000;
    model->learning_rate = 0.01;

    return model;
}

static double _error(double pred, double target) {
    return pred - target;
}

LinearRegression *lr_create(void) {
    LinearRegression *model = malloc(sizeof(*model));
    if (model == NULL) {
        fprintf(stderr, "Failed to allocate memory for model.\n");
        return NULL;
    }

    return _lr_init(model);
}

void lr_destroy(LinearRegression *model) {
    free(model);
}

static double _mean(const double *nums, size_t length) {
    double total = 0;
    for (size_t i = 0; i < length; i++) {
        total += nums[i];
    }
    return total / length;
}

static double _std(const double *nums, size_t length) {
    double numerator = 0;
    double mean = _mean(nums, length);

    for (size_t i = 0; i < length; i++) {
        numerator += pow(nums[i] - mean, 2);
    }

    return sqrt(numerator / length);
}

static double *_standardize(const LinearRegression *model, const double *features, size_t n_samples) {
    double *scaled_features = malloc(n_samples * sizeof(double));
    if (scaled_features == NULL) {
        fprintf(stderr, "Failed to allocate memory for scaled features.");
        return NULL;
    }

    for (size_t i = 0; i < n_samples; i++) {
        scaled_features[i] = features[i] - model->mean;
        scaled_features[i] = scaled_features[i] / model->std;
    }

    return scaled_features;
}

static double _run(const LinearRegression *model, double x) {
    return (model->weight * x) + model->bias;
}

double *lr_predict(const LinearRegression *model, const double *x, size_t n_samples) {
    double *preds = malloc(n_samples * sizeof(double));
    if (preds == NULL) {
        fprintf(stderr, "Failed to allocate memory for predictions.\n");
        return NULL;
    }

    double *scaled_x = _standardize(model, x, n_samples);
    if (scaled_x == NULL) {
        return NULL;
    }

    for (size_t i = 0; i < n_samples; i++) {
        preds[i] = _run(model, scaled_x[i]);
    }

    free(scaled_x);
    return preds;
}

static Gradient _compute_gradient(const LinearRegression *model, const double *features, const double *targets, size_t n_samples) {
    Gradient g = { .dw = 0, .db = 0 };

    for (size_t i = 0; i < n_samples; i++) {
        double x_i = features[i];
        double y_target_i = targets[i];
        double loss_i = _error(_run(model, x_i), y_target_i);

        g.dw += x_i * loss_i;
        g.db += loss_i;
    }

    g.dw *= 2.0 / n_samples;
    g.db *= 2.0 / n_samples;

    return g;
}

int lr_fit(LinearRegression *model, const double *features, const double *targets, size_t n_samples) {
    if (model == NULL) {
        fprintf(stderr, "Model can't be null.\n");
        return -1;
    }
    if (features == NULL) {
        fprintf(stderr, "Features can't be null.\n");
        return -1;
    }
    if (targets == NULL) {
        fprintf(stderr, "Targets can't be null.\n");
        return -1;
    }
    if (n_samples == 0) {
        fprintf(stderr, "Number of samples must be at least 1.\n");
        return -1;
    }

    model->mean = _mean(features, n_samples);
    model->std = _std(features, n_samples);

    double *scaled_features = _standardize(model, features, n_samples);
    if (scaled_features == NULL) {
        return -1;
    }

    for (int i = 0; i < model->epochs; i++) {
        Gradient grad = _compute_gradient(model, scaled_features, targets, n_samples);

        model->weight -= model->learning_rate * grad.dw;
        model->bias -= model->learning_rate * grad.db;
    }

    free(scaled_features);
    return 0;
}
