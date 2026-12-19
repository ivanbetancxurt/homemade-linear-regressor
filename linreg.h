#include <stddef.h>

typedef struct {
    double *weights;
    double bias;
    int epochs;
    double learning_rate;
    double *means;
    double *stds;
} LinearRegression;

LinearRegression *lr_create(void);

void lr_destroy(LinearRegression *model);

int lr_fit(LinearRegression *model, const double *features, size_t n_features, const double *targets, size_t n_samples);

double *lr_predict(const LinearRegression *model, const double *features, size_t n_features, size_t n_samples);
