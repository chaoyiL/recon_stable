/* Dynamic Jacobian rows for the bicubic surface objective.
   Arrays are C-order float64. Compile without floating-point contraction to
   preserve the stages of the corresponding NumPy operations. */
#include <stddef.h>

void fill_dynamic_rows(size_t n, size_t m, size_t p,
        const double *basis, const double *weights, const double *points, const double *depth,
        const double *dx, const double *dy, const double *u, const double *v,
        const double *sample_basis, const double *sample_depth, double sigma, double *out) {
    const size_t width = p * 3;
    for (size_t i = 0; i < n; ++i) {
        const double z = depth[i], z2 = z*z;
        for (size_t channel = 0; channel < 2; ++channel) {
            double *row = out + (i*2 + channel)*width;
            const double w = weights[i*2+channel];
            const double dz = (points[i*3+channel]/z2)*w;
            for (size_t j = 0; j < p; ++j) {
                const double b = basis[i*p+j];
                row[j*3+channel] = (b/z)*w;
                row[j*3+2] = (-b)*dz;
            }
        }
    }
    double *metric = out + 2*n*width;
    double *positive = metric + (3*m+width)*width;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < p; ++j) {
            const double a = dx[i*p+j], b = dy[i*p+j];
            const size_t col = i*width + j*3;
            for (size_t k = 0; k < 3; ++k) {
                const double du = u[i*3+k], dv = v[i*3+k];
                metric[col+k] = (a*du)/sigma;
                metric[m*width+col+k] = (b*dv)/sigma;
                metric[2*m*width+col+k] = (a*dv+b*du)/sigma;
            }
            positive[col+2] = (-10.0*sample_basis[i*p+j])*(sample_depth[i]<1.);
        }
    }
}
