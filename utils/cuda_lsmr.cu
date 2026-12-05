#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include "xla/ffi/api/ffi.h"

namespace cg = cooperative_groups;
namespace ffi = xla::ffi;

struct Inputs {
  const float *gamma, *k, *hole_center, *hole_nbr, *prior;
  const bool *unknown;
  const int32_t *closure_rows, *closure_cols;
  const float *closure_coeff, *target;
  const int32_t *max_iterations;
  float *x, *residual, *workspace;
  int32_t *istop, *iterations;
  int rows, cols, n;
  float atol, btol, ctol;
};

// Bits 0–15 identify closure coefficients. Higher bits cache grid boundaries
// and the unknown mask for the center and its four neighbors.
enum GridFlags : uint32_t {
  kHasUp = 1u << 16,
  kHasDown = 1u << 17,
  kHasLeft = 1u << 18,
  kHasRight = 1u << 19,
  kUnknownCenter = 1u << 20,
  kUnknownUp = 1u << 21,
  kUnknownDown = 1u << 22,
  kUnknownLeft = 1u << 23,
  kUnknownRight = 1u << 24,
};
constexpr uint32_t kClosureMask = kHasUp - 1;

__device__ float block_sum(float value) {
  __shared__ float warp_sum[32];
  int lane = threadIdx.x % warpSize;
  int warp = threadIdx.x / warpSize;
  for (int offset = warpSize / 2; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffff, value, offset);
  if (lane == 0) warp_sum[warp] = value;
  __syncthreads();
  value = (threadIdx.x < blockDim.x / warpSize) ? warp_sum[lane] : 0.0f;
  if (warp == 0)
    for (int offset = warpSize / 2; offset; offset /= 2)
      value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

__device__ float grid_sum(float local, float *partial, int n, int &stage,
                          cg::grid_group grid) {
  float *current = partial + (stage++ % 2) * n;
  float sum = block_sum(local);
  if (threadIdx.x == 0) current[blockIdx.x] = sum;
  grid.sync();
  sum = 0.0f;
  for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) sum += current[i];
  sum = block_sum(sum);
  __shared__ float result;
  if (threadIdx.x == 0) result = sum;
  __syncthreads();
  return result;
}

__device__ int neighbor(int i, int dr, int dc, int rows, int cols) {
  int r = i / cols + dr, c = i % cols + dc;
  return r >= 0 && r < rows && c >= 0 && c < cols ? r * cols + c : -1;
}

__device__ float active_value(int i, const bool *mask, const float *v) {
  return i >= 0 && mask[i] ? v[i] : 0.0f;
}

__device__ float dot_column(const Inputs& a, const float *u, int i, int axis) {
  if (i < 0) return 0.0f;
  return 0.5f * (u[2*i] * a.k[4*i + axis] + u[2*i+1] * a.k[4*i+2+axis]);
}

__device__ float adjoint(const Inputs& a, const float *u, const uint32_t *grid_flags,
                         int i, float inv_beta) {
  uint32_t flags = grid_flags[i];
  if (!(flags & kUnknownCenter)) return 0.0f;
  int up = flags & kHasUp ? i-a.cols : -1;
  int down = flags & kHasDown ? i+a.cols : -1;
  int left = flags & kHasLeft ? i-1 : -1;
  int right = flags & kHasRight ? i+1 : -1;
  float value = u[2*i] * a.gamma[2*i] + u[2*i+1] * a.gamma[2*i+1];
  value += dot_column(a, u, left, 0) - dot_column(a, u, right, 0)
         + dot_column(a, u, up, 1) - dot_column(a, u, down, 1);
  value += a.hole_center[i] * u[2*a.n+i] + a.prior[i] * u[3*a.n+i];
  if (up >= 0) value += a.hole_nbr[a.n+up] * u[2*a.n+up];
  if (down >= 0) value += a.hole_nbr[down] * u[2*a.n+down];
  if (left >= 0) value += a.hole_nbr[3*a.n+left] * u[2*a.n+left];
  if (right >= 0) value += a.hole_nbr[2*a.n+right] * u[2*a.n+right];
  uint32_t bits = flags & kClosureMask;
  while (bits) {
    int j = __ffs(bits) - 1;
    value += a.closure_coeff[j] * u[4*a.n+j/4];
    bits &= bits-1;
  }
  return value * inv_beta;
}

__device__ void sym_ortho(float a, float b, float &c, float &s, float &r) {
  if (b == 0.0f) { c = copysignf(1.0f, a) * (a != 0.0f); s = 0.0f; r = fabsf(a); }
  else if (a == 0.0f) { c = 0.0f; s = copysignf(1.0f, b); r = fabsf(b); }
  else if (fabsf(b) > fabsf(a)) {
    float t = a / b; s = copysignf(1.0f, b) / sqrtf(1.0f+t*t); c=s*t; r=b/s;
  } else {
    float t = b / a; c = copysignf(1.0f, a) / sqrtf(1.0f+t*t); s=c*t; r=a/c;
  }
}

__global__ void solve_kernel(Inputs a) {
  cg::grid_group grid = cg::this_grid();
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  float *partial = a.workspace;
  float *u = partial + 2*a.n;
  float *v = u + 4*a.n + 4;
  float *h = v + a.n;
  float *hbar = h + a.n;
  uint32_t *grid_flags = reinterpret_cast<uint32_t *>(hbar + a.n);
  int reduction_stage = 0;

  float local = 0.0f, local_b = 0.0f;
  for (int i=tid; i<a.n; i+=stride) {
    uint32_t bits = 0;
    for (int j=0; j<16; ++j)
      if (a.closure_rows[j]*a.cols+a.closure_cols[j] == i) bits |= 1u << j;
    int up = neighbor(i, -1, 0, a.rows, a.cols);
    int down = neighbor(i, 1, 0, a.rows, a.cols);
    int left = neighbor(i, 0, -1, a.rows, a.cols);
    int right = neighbor(i, 0, 1, a.rows, a.cols);
    bits |= (up >= 0 ? kHasUp : 0u) | (down >= 0 ? kHasDown : 0u)
          | (left >= 0 ? kHasLeft : 0u) | (right >= 0 ? kHasRight : 0u);
    bits |= a.unknown[i] ? kUnknownCenter : 0u;
    bits |= up >= 0 && a.unknown[up] ? kUnknownUp : 0u;
    bits |= down >= 0 && a.unknown[down] ? kUnknownDown : 0u;
    bits |= left >= 0 && a.unknown[left] ? kUnknownLeft : 0u;
    bits |= right >= 0 && a.unknown[right] ? kUnknownRight : 0u;
    grid_flags[i] = bits;
    a.x[i]=h[i]=hbar[i]=0.0f;
    float b0=a.target[2*i], b1=a.target[2*i+1];
    float b2=a.target[2*a.n+i], b3=a.target[3*a.n+i];
    u[2*i]=b0; u[2*i+1]=b1; u[2*a.n+i]=b2; u[3*a.n+i]=b3;
    local += b0*b0 + b1*b1 + b2*b2 + b3*b3;
    local_b += b0*b0 + b1*b1 + b2*b2 + b3*b3;
  }
  if (tid < 4) {
    float z=a.target[4*a.n+tid];
    u[4*a.n+tid]=z; local+=z*z; local_b+=z*z;
  }
  float beta = sqrtf(grid_sum(local, partial, a.n, reduction_stage, grid));
  float norm_b = sqrtf(grid_sum(local_b, partial, a.n, reduction_stage, grid));
  if (!(norm_b > 0.0f) || !(beta > 0.0f)) {
    if (!(norm_b > 0.0f)) for (int i=tid; i<a.n; i+=stride) a.x[i]=0.0f;
    if (tid==0) { *a.iterations=0; *a.istop=0; *a.residual=beta; }
    return;
  }
  local=0.0f;
  for (int i=tid; i<a.n; i+=stride) {
    float vi=adjoint(a,u,grid_flags,i,1.0f/beta); v[i]=vi; local+=vi*vi;
  }
  float alpha=sqrtf(grid_sum(local,partial,a.n,reduction_stage,grid));
  if (!(alpha > 0.0f)) {
    if (tid==0) { *a.iterations=0; *a.istop=0; *a.residual=beta; }
    return;
  }
  for (int i=tid; i<a.n; i+=stride) {
    v[i]/=alpha; h[i]=v[i];
  }
  grid.sync();
  float zetabar=alpha*beta, alphabar=alpha, rho=1.0f, rhobar=1.0f;
  float cbar=1.0f, sbar=0.0f, betadd=beta, betad=0.0f, rhodold=1.0f;
  float tautildeold=0.0f, thetatilde=0.0f, zeta=0.0f, d=0.0f;
  float norm_a2=alpha*alpha, max_rbar=0.0f, min_rbar=1e30f;
  float norm_r=beta, norm_ar=alpha*beta, u_scale=1.0f/beta;
  int number=0, stop=0, max_iterations=*a.max_iterations;
  while (number < max_iterations && stop == 0 && norm_ar > 0.0f) {
    ++number;
    local=0.0f;
    for (int i=tid; i<a.n; i+=stride) {
      uint32_t flags=grid_flags[i];
      float center=flags & kUnknownCenter ? v[i] : 0.0f;
      float up=flags & kUnknownUp ? v[i-a.cols] : 0.0f;
      float down=flags & kUnknownDown ? v[i+a.cols] : 0.0f;
      float left=flags & kUnknownLeft ? v[i-1] : 0.0f;
      float right=flags & kUnknownRight ? v[i+1] : 0.0f;
      float g0=a.gamma[2*i]*center+0.5f*a.k[4*i]*(right-left)+0.5f*a.k[4*i+1]*(down-up)-alpha*u_scale*u[2*i];
      float g1=a.gamma[2*i+1]*center+0.5f*a.k[4*i+2]*(right-left)+0.5f*a.k[4*i+3]*(down-up)-alpha*u_scale*u[2*i+1];
      float hp=a.hole_center[i]*center+a.hole_nbr[i]*up+a.hole_nbr[a.n+i]*down
              +a.hole_nbr[2*a.n+i]*left+a.hole_nbr[3*a.n+i]*right-alpha*u_scale*u[2*a.n+i];
      float pr=a.prior[i]*center-alpha*u_scale*u[3*a.n+i];
      u[2*i]=g0; u[2*i+1]=g1; u[2*a.n+i]=hp; u[3*a.n+i]=pr;
      local+=g0*g0+g1*g1+hp*hp+pr*pr;
    }
    if (tid < 4) {
      float cv=0.0f;
      for (int j=0; j<4; ++j) {
        int p=4*tid+j, i=a.closure_rows[p]*a.cols+a.closure_cols[p];
        cv+=a.closure_coeff[p]*active_value(i,a.unknown,v);
      }
      cv-=alpha*u_scale*u[4*a.n+tid]; u[4*a.n+tid]=cv; local+=cv*cv;
    }
    float beta_new=sqrtf(grid_sum(local,partial,a.n,reduction_stage,grid));
    local=0.0f;
    if (beta_new > 0.0f) {
      for (int i=tid; i<a.n; i+=stride) {
        float vi=adjoint(a,u,grid_flags,i,1.0f/beta_new)-beta_new*v[i];
        v[i]=vi; local+=vi*vi;
      }
    }
    float alpha_new=beta_new > 0.0f ? sqrtf(grid_sum(local,partial,a.n,reduction_stage,grid)) : alpha;
    float chat, shat, alphahat, cosine, sine, rho_new;
    sym_ortho(alphabar,0.0f,chat,shat,alphahat);
    sym_ortho(alphahat,beta_new,cosine,sine,rho_new);
    float theta_new=sine*alpha_new, alphabar_new=cosine*alpha_new;
    float theta_bar=sbar*rho_new, rho_temp=cbar*rho_new;
    float cbar_new,sbar_new,rhobar_new;
    sym_ortho(rho_temp,theta_new,cbar_new,sbar_new,rhobar_new);
    float zeta_new=cbar_new*zetabar, zetabar_new=-sbar_new*zetabar;
    float hb_coeff=-theta_bar*rho_new/(rho*rhobar);
    float x_coeff=zeta_new/(rho_new*rhobar_new), h_coeff=-theta_new/rho_new;
    local=0.0f;
    for (int i=tid; i<a.n; i+=stride) {
      float vn=beta_new>0.0f ? (alpha_new>0.0f ? v[i]/alpha_new : v[i]) : v[i];
      float hb=hbar[i]*hb_coeff+h[i];
      float xi=a.x[i]+x_coeff*hb;
      hbar[i]=hb; a.x[i]=xi; h[i]=h[i]*h_coeff+vn; v[i]=vn; local+=xi*xi;
    }
    float norm_x=sqrtf(grid_sum(local,partial,a.n,reduction_stage,grid));
    float beta_acute=chat*betadd, beta_check=-shat*betadd;
    float beta_hat=cosine*beta_acute, betadd_new=-sine*beta_acute;
    float ctilde_old,stilde_old,rhotilde_old;
    sym_ortho(rhodold,theta_bar,ctilde_old,stilde_old,rhotilde_old);
    float theta_tilde_new=stilde_old*rhobar_new;
    float rhodold_new=ctilde_old*rhobar_new;
    float betad_new=-stilde_old*betad+ctilde_old*beta_hat;
    float tautilde_old_new=(zeta-thetatilde*tautildeold)/rhotilde_old;
    float tau_d=(zeta_new-theta_tilde_new*tautilde_old_new)/rhodold_new;
    float d_new=d+beta_check*beta_check;
    float norm_r_new=sqrtf(d_new+(betad_new-tau_d)*(betad_new-tau_d)+betadd_new*betadd_new);
    float norm_a2_mid=norm_a2+beta_new*beta_new, norm_a=sqrtf(norm_a2_mid);
    float norm_a2_new=norm_a2_mid+alpha_new*alpha_new;
    float max_rbar_new=fmaxf(max_rbar,rhobar);
    float min_rbar_new=number>1 ? fminf(min_rbar,rhobar) : min_rbar;
    float condition_a=fmaxf(max_rbar_new,rho_temp)/fminf(min_rbar_new,rho_temp);
    float norm_ar_new=fabsf(zetabar_new);
    float test1=norm_r_new/norm_b;
    float test2=norm_a*norm_r_new>0.0f ? norm_ar_new/(norm_a*norm_r_new) : INFINITY;
    float test3=1.0f/condition_a;
    float scaled=test1/(1.0f+norm_a*norm_x/norm_b);
    float relative_tolerance=a.btol+a.atol*norm_a*norm_x/norm_b;
    stop=0;
    if (number>=max_iterations) stop=7;
    if (1.0f+test3<=1.0f) stop=6;
    if (1.0f+test2<=1.0f) stop=5;
    if (1.0f+scaled<=1.0f) stop=4;
    if (test3<=a.ctol) stop=3;
    if (test2<=a.atol) stop=2;
    if (test1<=relative_tolerance) stop=1;
    alpha=alpha_new; beta=beta_new; u_scale=beta_new>0.0f ? 1.0f/beta_new : 1.0f;
    zetabar=zetabar_new; alphabar=alphabar_new;
    rho=rho_new; rhobar=rhobar_new; cbar=cbar_new; sbar=sbar_new;
    betadd=betadd_new; betad=betad_new; rhodold=rhodold_new;
    tautildeold=tautilde_old_new; thetatilde=theta_tilde_new; zeta=zeta_new;
    d=d_new; norm_a2=norm_a2_new; max_rbar=max_rbar_new; min_rbar=min_rbar_new;
    norm_r=norm_r_new; norm_ar=norm_ar_new;
  }
  if (tid==0) { *a.iterations=number; *a.istop=stop; *a.residual=norm_r; }
}

using F32 = ffi::Buffer<ffi::DataType::F32>;
using S32 = ffi::Buffer<ffi::DataType::S32>;
using Pred = ffi::Buffer<ffi::DataType::PRED>;
using OutF32 = ffi::ResultBuffer<ffi::DataType::F32>;
using OutS32 = ffi::ResultBuffer<ffi::DataType::S32>;

// The full-occupancy 128-thread launch outperformed 256 threads in the
// reconstruction-grid prototype benchmark.
constexpr int kBlockSize = 128;

extern "C" int recon_cuda_lsmr_available(int device) {
  int previous = 0, cooperative, active_blocks;
  cudaFuncAttributes attributes;
  cudaError_t err = cudaGetDevice(&previous);
  if (err != cudaSuccess) return static_cast<int>(err);
  if (err == cudaSuccess) err = cudaSetDevice(device);
  if (err == cudaSuccess)
    err = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
  if (err == cudaSuccess && !cooperative) err = cudaErrorNotSupported;
  if (err == cudaSuccess) err = cudaFuncGetAttributes(&attributes, solve_kernel);
  if (err == cudaSuccess)
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, solve_kernel, kBlockSize, 0);
  if (err == cudaSuccess && active_blocks <= 0) err = cudaErrorNotSupported;
  cudaSetDevice(previous);
  return static_cast<int>(err);
}

ffi::Error Lsmr(cudaStream_t stream, F32 gamma, F32 k, F32 hole_center,
                F32 hole_nbr, F32 prior, Pred unknown, S32 closure_rows,
                S32 closure_cols, F32 closure_coeff, F32 target, S32 max_iterations,
                OutF32 x, OutS32 istop, OutS32 iterations, OutF32 residual, OutF32 workspace,
                float atol, float btol) {
  auto dims=unknown.dimensions();
  if (dims.size()!=2 || dims[0]*dims[1]<=0)
    return ffi::Error::InvalidArgument("Invalid grid size");
  int n=dims[0]*dims[1];
  if (workspace->element_count()<static_cast<size_t>(10*n+4))
    return ffi::Error::InvalidArgument("Workspace is too small");
  int device, sm_count, active_blocks, cooperative;
  cudaError_t err=cudaGetDevice(&device);
  if (err==cudaSuccess) err=cudaDeviceGetAttribute(&cooperative,cudaDevAttrCooperativeLaunch,device);
  if (err==cudaSuccess && !cooperative) return ffi::Error::Internal("Cooperative launch unavailable");
  if (err==cudaSuccess) err=cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device);
  if (err==cudaSuccess) err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks,solve_kernel,kBlockSize,0);
  if (err!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  int blocks=std::min(n,sm_count*active_blocks);
  if (blocks<=0) return ffi::Error::Internal("Kernel occupancy is zero");
  Inputs args{gamma.typed_data(),k.typed_data(),hole_center.typed_data(),hole_nbr.typed_data(),
              prior.typed_data(),unknown.typed_data(),closure_rows.typed_data(),closure_cols.typed_data(),
              closure_coeff.typed_data(),target.typed_data(),max_iterations.typed_data(),
              x->typed_data(),residual->typed_data(),workspace->typed_data(),
              istop->typed_data(),iterations->typed_data(),static_cast<int>(dims[0]),
              static_cast<int>(dims[1]),n,atol,btol,1e-8f};
  void *parameters[]={&args};
  err=cudaLaunchCooperativeKernel(reinterpret_cast<void *>(solve_kernel),blocks,kBlockSize,parameters,0,stream);
  if (err!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(ffi_lsmr, Lsmr,
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<Pred>()
    .Arg<S32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<S32>()
    .Ret<F32>().Ret<S32>().Ret<S32>().Ret<F32>().Ret<F32>()
    .Attr<float>("atol").Attr<float>("btol"));
