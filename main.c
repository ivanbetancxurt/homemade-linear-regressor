#include <stdio.h>
#include "linreg.h" 

int main() {
      LinearRegression *m = lr_create();
      double features[] = {1.0, 2.0, 3.0};
      double targets[] = {2.0, 4.0, 6.0};

      lr_fit(m, features, targets, 3);

      double pred = lr_predict(m, 4.0);

      printf("Weight: %f\n", m->weight);
      printf("Bias: %f\n", m->bias);
      printf("Pred at x = 4: %f\n", pred);

      lr_destroy(m);
}
