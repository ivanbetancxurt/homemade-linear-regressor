#include <stddef.h>

typedef struct {
    double weight;
    double bias;
    int epochs;
    double learning_rate;
    double mean;
    double std;
} LinearRegression;

LinearRegression *lr_create(void);

void lr_destroy(LinearRegression *model);

int lr_fit(LinearRegression *model, const double *features, const double *targets, size_t n_samples);

double *lr_predict(const LinearRegression *model, const double *x, size_t n_samples);
