#include <metal_stdlib>
using namespace metal;

kernel void downsample(device float *out, device const float *im,
                       constant int &w, constant int &h, uint i [[thread_position_in_grid]]) {
    int outWidth = (w + 1) / 2;
    int x = 2 * (i % outWidth), y = 2 * (i / outWidth);
    constexpr int weights[] = {1, 4, 6, 4, 1};
    float sum = 0;
    for (int v = -2; v <= 2; ++v)
        for (int u = -2; u <= 2; ++u)
            sum += weights[v+2] * weights[u+2] * im[clamp(y+v,0,h-1)*w+clamp(x+u,0,w-1)];
    out[i] = sum / 256;
}

inline float sampleGray(device const float *im, float2 p, int w) {
    int2 q = int2(floor(p));
    float2 f = fract(p);
    int k = q.y*w + q.x;
    return mix(mix(im[k], im[k+1], f.x), mix(im[k+w], im[k+w+1], f.x), f.y);
}

kernel void track(device float2 *shifts, device const float2 *points,
                  device const float *src, device const float *dst, constant int &w,
                  constant int &h, constant int &scale, uint i [[thread_position_in_grid]]) {
    float2 p = points[i] / float(scale);
    float2 d = shifts[i] / float(scale);
    float2 limit = float2(w-6, h-6);
    if (!all(isfinite(d)) || !all(isfinite(p)) || any(p < 5) || any(p >= limit)) {
        if (scale == 1) shifts[i] = float2(NAN);
        return;
    }
    // Fixed template gradients and inverse Hessian for a 7x7 patch.
    float2 gradients[49];
    float values[49], xx = 0, xy = 0, yy = 0;
    for (int j = 0; j < 49; ++j) {
        float2 q = p + float2(j%7-3, j/7-3);
        values[j] = sampleGray(src,q,w);
        float2 g = 0.5f * float2(sampleGray(src,q+float2(1,0),w)-sampleGray(src,q-float2(1,0),w),
                                 sampleGray(src,q+float2(0,1),w)-sampleGray(src,q-float2(0,1),w));
        gradients[j] = g;
        xx += g.x*g.x; xy += g.x*g.y; yy += g.y*g.y;
    }
    float det = xx*yy-xy*xy;
    if (det < 0.01f || det < 0.0001f*(xx+yy)*(xx+yy)) {
        if (scale == 1) shifts[i] = float2(NAN);
        return;
    }
    for (int iter = 0; iter < 12; ++iter) {
        float2 center = p+d;
        if (any(center < 5) || any(center >= limit)) {
            if (scale == 1) shifts[i] = float2(NAN);
            return;
        }
        float2 b(0);
        for (int j = 0; j < 49; ++j) {
            float2 q = center + float2(j%7-3,j/7-3);
            b += gradients[j] * (values[j]-sampleGray(dst,q,w));
        }
        float2 step = float2(yy*b.x-xy*b.y,xx*b.y-xy*b.x)/det;
        d += clamp(step, -3.0f, 3.0f);
        if (dot(step,step) < 0.0004f) break;
    }
    shifts[i] = d * float(scale);
}
