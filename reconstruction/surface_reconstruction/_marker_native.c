#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define DEFINE_COMPONENT_STATS(NAME, LABEL_TYPE) \
void NAME(const LABEL_TYPE *labels, int crop_width, \
          const int32_t *stats, const uint8_t *contrast, int image_width, \
          int roi_x, int roi_y, const int64_t *ids, int count, \
          const int64_t *mask_offsets, const int64_t *point_offsets, \
          uint8_t *masks, int64_t *points, int64_t *summary) { \
    for (int i = 0; i < count; ++i) { \
        int label = (int)ids[i]; \
        const int32_t *s = stats + 5 * label; \
        int left = s[0], top = s[1], width = s[2], height = s[3]; \
        uint8_t *mask = masks + mask_offsets[i]; \
        int64_t *xy = points + 2 * point_offsets[i]; \
        int64_t weight = 0, sumx = 0, sumy = 0, peak = 0; \
        int k = 0; \
        for (int yy = 0; yy < height; ++yy) { \
            const LABEL_TYPE *label_row = labels + (size_t)(top + yy) * crop_width + left; \
            const uint8_t *contrast_row = contrast + (size_t)(roi_y + top + yy) * image_width + roi_x + left; \
            for (int xx = 0; xx < width; ++xx) { \
                int has_label = label_row[xx] == label; \
                *mask++ = (uint8_t)has_label; \
                if (has_label) { \
                    int value = contrast_row[xx]; \
                    if (value > peak) peak = value; \
                    weight += value; \
                    sumx += xx * value; \
                    sumy += yy * value; \
                    xy[2*k] = roi_x + left + xx; \
                    xy[2*k+1] = roi_y + top + yy; \
                    ++k; \
                } \
            } \
        } \
        summary[4*i] = peak; \
        summary[4*i+1] = weight; \
        summary[4*i+2] = sumx; \
        summary[4*i+3] = sumy; \
    } \
}

DEFINE_COMPONENT_STATS(component_stats, int32_t)
DEFINE_COMPONENT_STATS(component_stats16, uint16_t)

size_t cluster_offsets(const double *offsets, size_t n, double threshold,
                       double *centers, int64_t *counts) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = offsets[2*i], y = offsets[2*i+1];
        size_t nearest = 0;
        double best = INFINITY;
        for (size_t j = 0; j < count; ++j) {
            double dx = centers[2*j] - x;
            double dy = centers[2*j+1] - y;
            double distance = sqrt(dx*dx + dy*dy);
            if (distance < best) {
                best = distance;
                nearest = j;
            }
        }
        if (count && best < threshold) {
            int64_t next_count = ++counts[nearest];
            centers[2*nearest] += (x - centers[2*nearest]) / (double)next_count;
            centers[2*nearest+1] += (y - centers[2*nearest+1]) / (double)next_count;
        } else {
            centers[2*count] = x;
            centers[2*count+1] = y;
            counts[count] = 1;
            ++count;
        }
    }
    return count;
}
