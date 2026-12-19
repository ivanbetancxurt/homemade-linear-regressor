#include <stdio.h>
#include <stdlib.h>
#include "linreg.h"
#include <math.h>

typedef struct {
    double *dws;
    double db;
} Gradient;

static LinearRegression *_lr_init(LinearRegression *model) {
    model->weights = NULL;
    model->bias = 0;
    model->epochs = 5000;
    model->learning_rate = 0.01;
    model->means = NULL;
    model->stds = NULL;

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
    free(model->weights);
    free(model->means);
    free(model->stds);
    free(model);
}

static double *_means(const double *features, size_t n_features, size_t n_samples) {
    double *means = malloc(n_features * sizeof(double));
    if (means == NULL) {
        fprintf(stderr, "Failed to allocate memory for feature means.\n");
        return NULL;
    }

    for (size_t feature = 0; feature < n_features; feature++) {
        double feature_total = 0;
        for (size_t sample = 0; sample < n_samples; sample++) {
            feature_total += features[sample * n_features + feature];
        }
        means[feature] = feature_total / n_samples;
    }

    return means;
}

static double *_stds(LinearRegression *model, const double *features, size_t n_features, size_t n_samples) {
    double *stds = malloc(n_features * sizeof(double));
    if (stds == NULL) {
        fprintf(stderr, "Failed to allocate memory for feature standard deviations.\n");
        return NULL;
    }

    for (size_t feature = 0; feature < n_features; feature++) {
        double numerator = 0;
        for (size_t sample = 0; sample < n_samples; sample++) {
            numerator += pow(features[sample * n_features + feature] - model->means[feature], 2);
        }
        stds[feature] = sqrt(numerator / n_samples);
    }

    return stds;
}

static double *_standardize(const LinearRegression *model, const double *features, size_t n_features, size_t n_samples) {
    double *scaled_features = malloc((n_features * n_samples) * sizeof(double));
    if (scaled_features == NULL) {
        fprintf(stderr, "Failed to allocate memory for scaled features.\n");
        return NULL;
    }

    for (size_t feature = 0; feature < n_features; feature++) {
        for (size_t sample = 0; sample < n_samples; sample++) {
            size_t offset = sample * n_features + feature;
            scaled_features[offset] = features[offset] - model->means[feature];
            scaled_features[offset] = scaled_features[offset] / model->stds[feature];
        }
    }

    return scaled_features;
}

static double _run(const LinearRegression *model, const double *feature_row, size_t n_features) {
    /* A run of the model on a sinlge sample. */

    double weighted_features = 0;
    for (size_t feature = 0; feature < n_features; feature++) {
        weighted_features += model->weights[feature] * feature_row[feature];
    }

    return weighted_features + model->bias;
}

double *lr_predict(const LinearRegression *model, const double *features, size_t n_features, size_t n_samples) {
    double *preds = malloc(n_samples * sizeof(double));
    if (preds == NULL) {
        fprintf(stderr, "Failed to allocate memory for predictions.\n");
        return NULL;
    }

    double *scaled_features = _standardize(model, features, n_features, n_samples);
    if (scaled_features == NULL) {
        free(preds);
        return NULL;
    }

    for (size_t sample = 0; sample < n_samples; sample++) {
        const double *feature_row = scaled_features + (sample * n_features);
        preds[sample] = _run(model, feature_row, n_features);
    }

    free(scaled_features);
    return preds;
}

static Gradient _compute_gradient(const LinearRegression *model, const double *features, size_t n_features, const double *targets, size_t n_samples) {
    double *dws = calloc(n_features, sizeof(double));
    Gradient g = { .dws = dws, .db = 0 };

    for (size_t sample = 0; sample < n_samples; sample++) {
        const double *feature_row = features + (sample * n_features);
        double target = targets[sample];
        double loss = _error(_run(model, feature_row, n_features), target);

        for (size_t feature = 0; feature < n_features; feature++) {
            g.dws[feature] += feature_row[feature] * loss;
        }
        g.db += loss;
    }

    for (size_t dw = 0; dw < n_features; dw++) {
        g.dws[dw] *= 2.0 / n_samples;
    }
    g.db *= 2.0 / n_samples;

    return g;
}

int lr_fit(LinearRegression *model, const double *features, size_t n_features, const double *targets, size_t n_samples) {
    if (model == NULL) {
        fprintf(stderr, "Model can't be null.\n");
        return -1;
    }
    if (features == NULL) {
        fprintf(stderr, "Features can't be null.\n");
        return -1;
    }
    if (n_features == 0) {
        fprintf(stderr, "Number of features must be at least 1.\n");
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

    free(model->means);
    model->means = _means(features, n_features, n_samples);
    if (model->means == NULL) {
        return -1;
    }

    free(model->stds);
    model->stds = _stds(model, features, n_features, n_samples);
    if (model->stds == NULL) {
        return -1;
    }

    double *scaled_features = _standardize(model, features, n_features, n_samples);
    if (scaled_features == NULL) {
        return -1;
    }

    double *weights = calloc(n_features, sizeof(double));
    if (weights == NULL) {
        fprintf(stderr, "Failed to allocate memory for weights.\n");
        free(scaled_features);
        return -1;
    }

    model->weights = weights;
    for (int i = 0; i < model->epochs; i++) {
        Gradient grad = _compute_gradient(model, scaled_features, n_features, targets, n_samples);

        for (size_t weight = 0; weight < n_features; weight++) {
            model->weights[weight] -= model->learning_rate * grad.dws[weight];
        }
        model->bias -= model->learning_rate * grad.db;
        free(grad.dws);
    }

    free(scaled_features);
    return 0;
}
