#include <stdio.h>
#include <stdlib.h>
#include "linreg.h"

static LinearRegression *lr_init(LinearRegression *model, float *features, float *targets) {
    model->features = features;
    model->targets = targets;
    model->weight = 5;
    model->bias = 7;

    return model;
}

LinearRegression *lr_create(float *features, float *targets) {
    LinearRegression *model = malloc(sizeof(*model));
    float *X = NULL;
    float *Y = NULL;

    if (model == NULL) {
        fprintf(stderr, "Failed to allocate memory for model.");
        goto fail;
    }

    X = malloc(sizeof(*X));
    if (X == NULL) {
        fprintf(stderr, "Failed to allocate memory for features.");
        goto fail;
    }

    Y = malloc(sizeof(*Y));
    if (Y == NULL) {
        fprintf(stderr, "Failed to allocate memory for targets.");
        goto fail;
    }

    return lr_init(model, X, Y);

fail:
    free(Y);
    free(X);
    free(model);
    return NULL;
}

void lr_destroy(LinearRegression *model) {
    free(model->features);
    free(model->targets);
    free(model);
}

float mse(LinearRegression *model) {
    return model->weight + model->bias;
}
