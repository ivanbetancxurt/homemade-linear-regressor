#include <stdio.h>
#include <stdlib.h>
#include "linreg.h"
#include <math.h>

#define STD_TOLERANCE 1e-12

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
    model->n_features = 0;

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
    if (model == NULL) {
        return;
    }

    free(model->weights);
    free(model->means);
    free(model->stds);
    free(model);
}

void lr_free(double *ptr) {
    free(ptr);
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

static double *_stds(const double *features, const double *means, size_t n_features, size_t n_samples) {
    double *stds = malloc(n_features * sizeof(double));
    if (stds == NULL) {
        fprintf(stderr, "Failed to allocate memory for feature standard deviations.\n");
        return NULL;
    }

    for (size_t feature = 0; feature < n_features; feature++) {
        double numerator = 0;
        for (size_t sample = 0; sample < n_samples; sample++) {
            numerator += pow(features[sample * n_features + feature] - means[feature], 2);
        }

        double std = sqrt(numerator / n_samples);
        if (std <= STD_TOLERANCE * fabs(means[feature])) {
            // This means this feature very likely has the same value across all samples, so we neutralize with an std of 1 to avoid dividng by 0 
            std = 1;
        }

        stds[feature] = std;
    }

    return stds;
}

static double *_standardize(const double *features, const double *means, const double *stds, size_t n_features, size_t n_samples) {
    double *scaled_features = malloc((n_features * n_samples) * sizeof(double));
    if (scaled_features == NULL) {
        fprintf(stderr, "Failed to allocate memory for scaled features.\n");
        return NULL;
    }

    for (size_t feature = 0; feature < n_features; feature++) {
        for (size_t sample = 0; sample < n_samples; sample++) {
            size_t offset = sample * n_features + feature;
            scaled_features[offset] = features[offset] - means[feature];
            scaled_features[offset] = scaled_features[offset] / stds[feature];
        }
    }

    return scaled_features;
}

static double _run(const LinearRegression *model, const double *feature_row) {
    /* A run of the model on a sinlge sample. */

    double weighted_features = 0;
    for (size_t feature = 0; feature < model->n_features; feature++) {
        weighted_features += model->weights[feature] * feature_row[feature];
    }

    return weighted_features + model->bias;
}

double *lr_predict(const LinearRegression *model, const double *features, size_t n_samples) {
    if (model->weights == NULL) {
        fprintf(stderr, "Model must be trained before inference.\n");
        return NULL;
    }

    if (n_samples == 0) {
        fprintf(stderr, "Number of samples must be at least 1.\n");
        return NULL;
    }

    double *preds = malloc(n_samples * sizeof(double));
    if (preds == NULL) {
        fprintf(stderr, "Failed to allocate memory for predictions.\n");
        return NULL;
    }

    double *scaled_features = _standardize(features, model->means, model->stds, model->n_features, n_samples);
    if (scaled_features == NULL) {
        free(preds);
        return NULL;
    }

    for (size_t sample = 0; sample < n_samples; sample++) {
        const double *feature_row = scaled_features + (sample * model->n_features);
        preds[sample] = _run(model, feature_row);
    }

    free(scaled_features);
    return preds;
}

static int _compute_gradient(const LinearRegression *model, Gradient *grad, const double *features, const double *targets, size_t n_samples) {
    double *dws = calloc(model->n_features, sizeof(double));
    if (dws == NULL) {
        fprintf(stderr, "Failed to allocate memory for weight gradients.\n");
        return -1;
    }

    grad->dws = dws;
    grad->db = 0;

    for (size_t sample = 0; sample < n_samples; sample++) {
        const double *feature_row = features + (sample * model->n_features);
        double target = targets[sample];
        double loss = _error(_run(model, feature_row), target);

        for (size_t feature = 0; feature < model->n_features; feature++) {
            grad->dws[feature] += feature_row[feature] * loss;
        }
        grad->db += loss;
    }

    for (size_t dw = 0; dw < model->n_features; dw++) {
        grad->dws[dw] *= 2.0 / n_samples;
    }
    grad->db *= 2.0 / n_samples;

    return 0;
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

    double *means = NULL, *stds = NULL, *scaled_features = NULL, *weights = NULL;

    means = _means(features, n_features, n_samples);
    if (means == NULL) {
        goto fail;
    }

    stds = _stds(features, means, n_features, n_samples);
    if (stds == NULL) {
        goto fail;
    }

    scaled_features = _standardize(features, means, stds, n_features, n_samples);
    if (scaled_features == NULL) {
        goto fail;
    }

    weights = calloc(n_features, sizeof(double));
    if (weights == NULL) {
        fprintf(stderr, "Failed to allocate memory for weights.\n");
        goto fail;
    }

    model->bias = 0;
    model->n_features = n_features;

    free(model->means);
    model->means = means;

    free(model->stds);
    model->stds = stds;

    free(model->weights);
    model->weights = weights;

    for (int i = 0; i < model->epochs; i++) {
        Gradient grad;

        if (_compute_gradient(model, &grad, scaled_features, targets, n_samples) != 0) {
            free(scaled_features);
            return -1;
        }

        for (size_t weight = 0; weight < n_features; weight++) {
            model->weights[weight] -= model->learning_rate * grad.dws[weight];
        }
        model->bias -= model->learning_rate * grad.db;
        free(grad.dws);
    }

    free(scaled_features);
    return 0;

fail:
    free(means);
    free(stds);
    free(scaled_features);
    free(weights);
    return -1;
}
