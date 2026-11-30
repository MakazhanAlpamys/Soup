// Segmented BF16 expert GEMMs on cuBLASLt, with a forced algorithm per segment shape.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cstdint>
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
// Raw launchers of expert_gemm_lt.cu.
void launch_swiglu_fwd(const void* h, void* a, int64_t rows, int64_t inter, cudaStream_t stream);
void launch_swiglu_bwd(const void* h, const void* grad_a, void* grad_h, int64_t rows,
                       int64_t inter, cudaStream_t stream);
void launch_scale_fwd(const void* y, const float* w, int64_t w_stride, float* out, int64_t rows,
                      int64_t cols, cudaStream_t stream);
void launch_grad_scale(const void* g, bool g_is_bf16, const void* y, const float* w,
                       int64_t w_stride, void* grad_y, float* prod, int64_t rows, int64_t cols,
                       cudaStream_t stream);
bool launch_segment_row_sum(const float* prod, float* out, const int64_t* counts, int n,
                            int64_t hid, cudaStream_t stream);
void launch_copy_segments(const void* src, void* dst, const int64_t* src_row,
                          const int64_t* dst_row, const int64_t* rows, int n, int64_t row_bytes,
                          cudaStream_t stream);

#endif

namespace {

constexpr int64_t kMaxVisitRows = 128;
constexpr int64_t kRowAlignment = 128;
// Use the same workspace size for the algorithm probes and the expert visits.
constexpr size_t kWorkspaceBytes = 4096ull * 1024 * 2 + 16ull * 1024 * 8;
static_assert(sizeof(cublasLtMatmulAlgo_t) == 8 * sizeof(int64_t), "unexpected algo size");

#define LT_CHECK(expr)                                                                   \
  do {                                                                                   \
    cublasStatus_t status_ = (expr);                                                     \
    TORCH_CHECK(status_ == CUBLAS_STATUS_SUCCESS, #expr " failed with cuBLAS status ", \
                static_cast<int>(status_));                                              \
  } while (0)

struct Problem {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  int64_t m = 0;

  Problem(const at::Tensor& x, const at::Tensor& w, bool transposed) {
    check_inputs(x, w, transposed);
    init(x.size(0), x.size(1), transposed ? w.size(0) : w.size(1), transposed);
  }

  Problem(int64_t rows, int64_t k, int64_t out_cols, bool transposed) {
    init(rows, k, out_cols, transposed);
  }

  static void check_inputs(const at::Tensor& x, const at::Tensor& w, bool transposed) {
    TORCH_CHECK(x.is_cuda() && w.device() == x.device(),
                "x and w must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
                "x and w must be bf16");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2-D");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x and w must be contiguous");
    TORCH_CHECK((transposed ? w.size(1) : w.size(0)) == x.size(1), "inner dimensions differ");
  }

  void init(int64_t rows, int64_t k, int64_t out_cols, bool transposed) {
    m = out_cols;
    const cublasOperation_t ta = transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t tb = CUBLAS_OP_N;
    LT_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (transposed) {  // w [m, k] row-major is column-major [k, m], leading dimension k
      LT_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, m, k));
    } else {  // w [k, m] row-major is column-major [m, k], leading dimension m
      LT_CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, m, k, m));
    }
    LT_CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, rows, k));
    LT_CHECK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, rows, m));
  }

  Problem(const Problem&) = delete;
  Problem& operator=(const Problem&) = delete;

  ~Problem() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

at::Tensor heuristics(const at::Tensor& x, const at::Tensor& w, bool transposed, int64_t limit) {
  TORCH_CHECK(limit > 0, "limit must be positive");
  c10::cuda::CUDAGuard guard(x.device());
  Problem p(x, w, transposed);
  cublasLtMatmulPreference_t pref = nullptr;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t workspace = kWorkspaceBytes;
  cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace));
  std::vector<cublasLtMatmulHeuristicResult_t> results(static_cast<size_t>(limit));
  int found = 0;
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulAlgoGetHeuristic(at::cuda::getCurrentCUDABlasLtHandle(), p.op, p.a,
                                            p.b, p.c, p.c, pref, static_cast<int>(limit),
                                            results.data(), &found);
  }
  cublasLtMatmulPreferenceDestroy(pref);
  if (status != CUBLAS_STATUS_SUCCESS) found = 0;
  std::vector<const cublasLtMatmulHeuristicResult_t*> ok;
  for (int i = 0; i < found; ++i) {
    if (results[i].state == CUBLAS_STATUS_SUCCESS) ok.push_back(&results[i]);
  }
  at::Tensor out = at::empty({static_cast<int64_t>(ok.size()), 8}, at::kLong);
  for (size_t i = 0; i < ok.size(); ++i) {
    std::memcpy(out[static_cast<int64_t>(i)].data_ptr(), &ok[i]->algo,
                sizeof(cublasLtMatmulAlgo_t));
  }
  return out;
}

at::Tensor matmul(const at::Tensor& x, const at::Tensor& w, bool transposed,
                  const at::Tensor& algo_tensor) {
  Problem::check_inputs(x, w, transposed);
  TORCH_CHECK(algo_tensor.device().is_cpu() && algo_tensor.scalar_type() == at::kLong &&
                  algo_tensor.numel() == 8,
              "algo must be a CPU int64 tensor of 8 values");
  c10::cuda::CUDAGuard guard(x.device());
  Problem p(x, w, transposed);
  cublasLtMatmulAlgo_t algo;
  std::memcpy(&algo, algo_tensor.contiguous().data_ptr(), sizeof(algo));
  at::Tensor out = at::empty({x.size(0), p.m}, x.options());
  at::Tensor workspace =
      at::empty({static_cast<int64_t>(kWorkspaceBytes)}, x.options().dtype(at::kByte));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  LT_CHECK(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.op, &alpha, w.data_ptr(),
                          p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,
                          &algo, workspace.data_ptr(), kWorkspaceBytes,
                          at::cuda::getCurrentCUDAStream()));
  return out;
}

struct AlgoEntry {
  cublasLtMatmulAlgo_t algo;
  int64_t id = -1;
};
using FormKey = std::tuple<int64_t, int64_t, bool>;

// Per-model state. Pybind calls hold the GIL while submitting work. Scratch reuse on the same
// CUDA stream is ordered, and each other stream gets its own allocation.
enum Slot { kH, kA, kY, kGradA, kGradY, kGradH, kProd, kGatherIn, kGatherOut, kWorkspace, kSlots };
using RefusedKey = std::tuple<int64_t, int64_t, bool, int64_t>;
using StreamKey = std::pair<int, cudaStream_t>;

struct ScratchArena {
  at::Tensor buffer;
  std::array<int64_t, kSlots> offsets{};
  std::array<int64_t, kSlots> lengths{};
  std::array<at::Tensor, kSlots> overflow;
};

struct ExpertContext {
  std::map<FormKey, std::vector<AlgoEntry>> algorithms;
  std::map<std::vector<int64_t>, int64_t> algorithm_ids;
  std::map<RefusedKey, int64_t> refused;
  std::map<StreamKey, ScratchArena> arenas;
  std::map<std::tuple<int64_t, int64_t, int64_t, bool>, std::unique_ptr<Problem>> problems;

  void register_algo(int64_t out_cols, int64_t inner, bool transposed, int64_t rows,
                     const std::vector<int64_t>& algo) {
    TORCH_CHECK(algo.size() == 8, "an algorithm is 8 int64 values");
    TORCH_CHECK(rows > 0 && rows <= kMaxVisitRows, "invalid algorithm row count");
    const auto it = algorithm_ids.try_emplace(algo, static_cast<int64_t>(algorithm_ids.size()));
    auto& form = algorithms[std::make_tuple(out_cols, inner, transposed)];
    if (static_cast<int64_t>(form.size()) <= rows) form.resize(rows + 1);
    std::memcpy(&form[rows].algo, algo.data(), sizeof(cublasLtMatmulAlgo_t));
    form[rows].id = it.first->second;
  }

  void prepare_arena(const at::Tensor& like, int64_t hidden, int64_t intermediate) {
    const auto key = stream_key(like);
    if (arenas.count(key)) return;
    constexpr int64_t rows = kMaxVisitRows;
    const int64_t gather_bytes = rows * std::max(2 * hidden, 4 * intermediate);
    ScratchArena arena;
    arena.lengths = {rows * 4 * intermediate, rows * 2 * intermediate, rows * 2 * hidden,
                     rows * 2 * intermediate, rows * 2 * hidden, rows * 4 * intermediate,
                     rows * 4 * hidden, gather_bytes, gather_bytes,
                     static_cast<int64_t>(kWorkspaceBytes)};
    int64_t bytes = 0;
    constexpr int64_t alignment = kRowAlignment * 2;
    for (int slot = 0; slot < kSlots; ++slot) {
      arena.offsets[slot] = bytes;
      bytes += (arena.lengths[slot] + alignment - 1) / alignment * alignment;
    }
    arena.buffer = at::empty({bytes}, like.options().dtype(at::kByte));
    arenas.emplace(key, std::move(arena));
  }

  void* scratch(Slot slot, int64_t bytes, const at::Tensor& like) {
    ScratchArena& arena = arenas.at(stream_key(like));
    if (bytes <= arena.lengths[slot]) {
      return static_cast<char*>(arena.buffer.data_ptr()) + arena.offsets[slot];
    }
    // A later layer may have larger projection widths. Keep the existing arena and grow
    // only the slots that need more space.
    auto& overflow = arena.overflow[slot];
    if (!overflow.defined() || overflow.numel() < bytes) {
      overflow = at::empty({bytes}, like.options().dtype(at::kByte));
    }
    return overflow.data_ptr();
  }

  std::map<std::string, int64_t> scratch_stats() const {
    int64_t bytes = 0;
    for (const auto& entry : arenas) {
      bytes += entry.second.buffer.numel();
      for (const auto& slot : entry.second.overflow) {
        if (slot.defined()) bytes += slot.numel();
      }
    }
    return {{"arenas", static_cast<int64_t>(arenas.size())}, {"bytes", bytes}};
  }

  Problem& problem(int64_t rows, int64_t inner, int64_t out_cols, bool transposed) {
    const auto key = std::make_tuple(rows, inner, out_cols, transposed);
    auto it = problems.find(key);
    if (it == problems.end()) {
      auto problem = std::make_unique<Problem>(rows, inner, out_cols, transposed);
      it = problems.emplace(key, std::move(problem)).first;
    }
    return *it->second;
  }

  static StreamKey stream_key(const at::Tensor& tensor) {
    return {tensor.get_device(), at::cuda::getCurrentCUDAStream()};
  }
};

bool lt_raw(ExpertContext& context, const void* in, int64_t rows, int64_t inner,
            const at::Tensor& w, bool transposed, const cublasLtMatmulAlgo_t& algo, void* out,
            const at::Tensor& like, cudaStream_t stream) {
  const int64_t out_cols = transposed ? w.size(0) : w.size(1);
  Problem& problem = context.problem(rows, inner, out_cols, transposed);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  return cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), problem.op, &alpha, w.data_ptr(),
                        problem.a, in, problem.b, &beta, out, problem.c, out, problem.c, &algo,
                        context.scratch(kWorkspace, kWorkspaceBytes, like), kWorkspaceBytes,
                        stream) == CUBLAS_STATUS_SUCCESS;
}

void device_copy(void* dst, const void* src, size_t bytes) {
  C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                                 at::cuda::getCurrentCUDAStream()));
}

bool aligned_ptr(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 256 == 0; }

constexpr int kMaxCopySegs = 32;

// Row blocks of ``src`` laid out as ``dst``: one kernel launch (a raw device copy per segment
// without the kernels build).
void copy_segments(const void* src, void* dst, const std::vector<int64_t>& src_row,
                   const std::vector<int64_t>& dst_row, const std::vector<int64_t>& rows,
                   int64_t row_bytes) {
  const int n = static_cast<int>(rows.size());
#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
  if (n <= kMaxCopySegs && row_bytes % 16 == 0) {
    launch_copy_segments(src, dst, src_row.data(), dst_row.data(), rows.data(), n, row_bytes,
                         at::cuda::getCurrentCUDAStream());
    return;
  }
#endif
  for (int i = 0; i < n; ++i) {
    device_copy(static_cast<char*>(dst) + dst_row[i] * row_bytes,
                static_cast<const char*>(src) + src_row[i] * row_bytes, rows[i] * row_bytes);
  }
}

// Per-call planning buffers of seg_matmul_raw, kept per thread so a call allocates nothing for them
// (the vectors keep their capacity from call to call; the function is not re-entrant).
struct Plan {
  std::vector<const AlgoEntry*> entry;  // native-matching algorithm of each segment
  std::vector<int64_t> group_id;        // algo id of each group, in order of first appearance
  std::vector<int> group_of;            // group index of each segment
  std::vector<int> gstart, cursor;      // range of each group in ``order`` (size groups + 1)
  std::vector<int64_t> order;           // segments grouped by algo, index order inside a group
  std::vector<int64_t> pos;             // first row of each segment in the working layout
  std::vector<int64_t> src_row, dst_row, seg_rows;
};

Plan& plan() {
  static thread_local Plan p;
  return p;
}

// Multiply raw rows in groups that share a native-matching algorithm for their segment sizes.
void seg_matmul_raw(ExpertContext& context, const void* in, const at::Tensor& w, bool transposed,
                    const std::vector<int64_t>& counts, const std::vector<int64_t>& offset,
                    void* out, const at::Tensor& like) {
  const int64_t k = transposed ? w.size(1) : w.size(0);
  const int64_t out_cols = transposed ? w.size(0) : w.size(1);
  const size_t n = counts.size();
  auto form_it = context.algorithms.find(std::make_tuple(out_cols, k, transposed));
  TORCH_CHECK(form_it != context.algorithms.end(),
              "no native-matching algorithm registered for this GEMM form");
  const auto& form = form_it->second;
  Plan& P = plan();
  P.entry.resize(n);
  P.group_of.resize(n);
  P.group_id.clear();
  for (size_t i = 0; i < n; ++i) {
    TORCH_CHECK(counts[i] < static_cast<int64_t>(form.size()) && form[counts[i]].id >= 0,
                "no native-matching algorithm registered for ", counts[i], " rows");
    P.entry[i] = &form[counts[i]];
    size_t g = 0;
    while (g < P.group_id.size() && P.group_id[g] != P.entry[i]->id) ++g;
    if (g == P.group_id.size()) P.group_id.push_back(P.entry[i]->id);
    P.group_of[i] = static_cast<int>(g);
  }
  const size_t groups = P.group_id.size();
  P.gstart.assign(groups + 1, 0);
  for (size_t i = 0; i < n; ++i) ++P.gstart[P.group_of[i] + 1];
  for (size_t g = 0; g < groups; ++g) P.gstart[g + 1] += P.gstart[g];
  P.cursor.assign(P.gstart.begin(), P.gstart.end() - 1);
  P.order.resize(n);
  for (size_t i = 0; i < n; ++i) P.order[P.cursor[P.group_of[i]]++] = static_cast<int64_t>(i);
  const size_t esize = 2;  // bf16
  const int64_t in_bytes = k * esize;
  const int64_t out_bytes = out_cols * esize;
  // Groups of one algo are laid out back to back: when the segments are not already in that
  // order, one kernel launch permutes the rows in and one puts the results back.
  bool identity = true;
  for (size_t j = 0; j < n; ++j) identity = identity && P.order[j] == static_cast<int64_t>(j);
  P.pos.resize(n);  // first row of each segment in the working layout
  const char* in_p = static_cast<const char*>(in);
  char* out_p = static_cast<char*>(out);
  int64_t total_rows = 0;
  for (size_t j = 0; j < n; ++j) total_rows += counts[j];
  P.src_row.clear();
  P.dst_row.clear();
  P.seg_rows.clear();
  if (identity) {
    for (size_t j = 0; j < n; ++j) P.pos[j] = offset[j];
  } else {
    int64_t at = 0;
    for (int64_t i : P.order) {
      P.pos[i] = at;
      P.src_row.push_back(offset[i]);
      P.dst_row.push_back(at);
      P.seg_rows.push_back(counts[i]);
      at += counts[i];
    }
    char* gin = static_cast<char*>(context.scratch(kGatherIn, total_rows * in_bytes, like));
    copy_segments(in, gin, P.src_row, P.dst_row, P.seg_rows, in_bytes);
    in_p = gin;
    out_p = static_cast<char*>(context.scratch(kGatherOut, total_rows * out_bytes, like));
  }
  auto in_at = [&](int64_t i) { return in_p + P.pos[i] * in_bytes; };
  auto out_at = [&](int64_t i) { return out_p + P.pos[i] * out_bytes; };
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  for (size_t g = 0; g < groups; ++g) {
    const int64_t* segs = P.order.data() + P.gstart[g];
    const size_t count = static_cast<size_t>(P.gstart[g + 1] - P.gstart[g]);
    int64_t rows = 0;
    for (size_t j = 0; j < count; ++j) rows += counts[segs[j]];
    const auto refusal = std::make_tuple(out_cols, k, transposed, P.entry[segs[0]]->id);
    const auto refused = context.refused.find(refusal);
    if (count > 1 && (refused == context.refused.end() || rows < refused->second)) {
      TORCH_CHECK(aligned_ptr(in_at(segs[0])) && aligned_ptr(out_at(segs[0])),
                  "unaligned segment rows (hidden sizes must be multiples of 128)");
      if (lt_raw(context, in_at(segs[0]), rows, k, w, transposed, P.entry[segs[0]]->algo,
                 out_at(segs[0]), like, stream)) {
        continue;
      }
      context.refused[refusal] = rows;
    }
    for (size_t j = 0; j < count; ++j) {  // one call per segment with its own algo
      const int64_t i = segs[j];
      TORCH_CHECK(aligned_ptr(in_at(i)) && aligned_ptr(out_at(i)),
                  "unaligned segment rows (hidden sizes must be multiples of 128)");
      TORCH_CHECK(lt_raw(context, in_at(i), counts[i], k, w, transposed, P.entry[i]->algo,
                         out_at(i), like, stream),
                  "cuBLASLt refused the native-matching algorithm of ", counts[i], " rows");
    }
  }
  if (!identity) copy_segments(out_p, out, P.dst_row, P.src_row, P.seg_rows, out_bytes);
}

// ATen-tensor form (fallback path and the old ops chain).
at::Tensor seg_matmul(ExpertContext& context, const at::Tensor& x, const at::Tensor& w,
                      bool transposed,
                      const std::vector<int64_t>& counts, const std::vector<int64_t>& offset) {
  TORCH_CHECK(x.is_contiguous(), "segment input must be contiguous");
  const int64_t out_cols = transposed ? w.size(0) : w.size(1);
  at::Tensor out = at::empty({x.size(0), out_cols}, x.options());
  seg_matmul_raw(context, x.data_ptr(), w, transposed, counts, offset, out.data_ptr(), x);
  return out;
}

std::vector<int64_t> offsets_of(const std::vector<int64_t>& counts, int64_t rows) {
  std::vector<int64_t> offset(counts.size() + 1, 0);
  TORCH_CHECK(rows > 0 && rows <= kMaxVisitRows && !counts.empty(),
              "expert visit must contain 1 to 128 rows");
  for (size_t i = 0; i < counts.size(); ++i) {
    TORCH_CHECK(counts[i] > 0 && counts[i] <= rows, "invalid segment row count");
    offset[i + 1] = offset[i] + counts[i];
  }
  TORCH_CHECK(offset.back() == rows, "counts must cover the rows");
  return offset;
}

void check_expert(const at::Tensor& hidden, const at::Tensor& gate_up, const at::Tensor& down) {
  TORCH_CHECK(hidden.is_cuda() && hidden.scalar_type() == at::kBFloat16 && hidden.dim() == 2,
              "hidden must be 2-D bf16 CUDA");
  TORCH_CHECK(gate_up.device() == hidden.device() && down.device() == hidden.device(),
              "expert weights must be on the same CUDA device");
  TORCH_CHECK(gate_up.dim() == 2 && down.dim() == 2 &&
              hidden.size(1) == gate_up.size(1) && hidden.size(1) == down.size(0) &&
              gate_up.size(0) == 2 * down.size(1), "invalid expert projection shapes");
  TORCH_CHECK(hidden.size(1) % kRowAlignment == 0 && down.size(1) % kRowAlignment == 0,
              "expert projection widths must be multiples of 128");
  TORCH_CHECK(gate_up.is_contiguous() && down.is_contiguous(), "expert weights must be contiguous");
  TORCH_CHECK(gate_up.scalar_type() == at::kBFloat16 && down.scalar_type() == at::kBFloat16,
              "expert weights must be bf16");
}

#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
bool weights_ok(const at::Tensor& weights, int64_t rows) {
  return weights.scalar_type() == at::kFloat && weights.dim() == 2 && weights.size(0) == rows &&
         weights.size(1) == 1 && weights.stride(0) >= 1;
}

at::Tensor expert_forward_kernels(
    ExpertContext& context, const at::Tensor& x, const at::Tensor& weights,
    const at::Tensor& gate_up, const at::Tensor& down,
    const std::vector<int64_t>& counts, const std::vector<int64_t>& offset) {
  const int64_t rows = x.size(0);
  const int64_t hid = x.size(1);
  const int64_t inter = down.size(1);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  void* h = context.scratch(kH, rows * 2 * inter * 2, x);
  seg_matmul_raw(context, x.data_ptr(), gate_up, true, counts, offset, h, x);
  void* a = context.scratch(kA, rows * inter * 2, x);
  launch_swiglu_fwd(h, a, rows, inter, stream);
  void* y = context.scratch(kY, rows * hid * 2, x);
  seg_matmul_raw(context, a, down, true, counts, offset, y, x);
  at::Tensor out = at::empty({rows, hid}, weights.options());
  launch_scale_fwd(y, weights.data_ptr<float>(), weights.stride(0), out.data_ptr<float>(), rows,
                   hid, stream);
  return out;
}

std::tuple<at::Tensor, at::Tensor> expert_backward_kernels(
    ExpertContext& context, const at::Tensor& x, const at::Tensor& weights,
    const at::Tensor& gate_up,
    const at::Tensor& down, const at::Tensor& grad_out, const std::vector<int64_t>& counts,
    const std::vector<int64_t>& offset, bool need_hidden, bool need_weights) {
  const int64_t rows = x.size(0);
  const int64_t hid = x.size(1);
  const int64_t inter = down.size(1);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  void* h = context.scratch(kH, rows * 2 * inter * 2, x);
  seg_matmul_raw(context, x.data_ptr(), gate_up, true, counts, offset, h, x);
  void* y = nullptr;
  if (need_weights) {
    void* a = context.scratch(kA, rows * inter * 2, x);
    launch_swiglu_fwd(h, a, rows, inter, stream);
    y = context.scratch(kY, rows * hid * 2, x);
    seg_matmul_raw(context, a, down, true, counts, offset, y, x);
  }
  const bool g_bf16 = grad_out.scalar_type() == at::kBFloat16;
  void* grad_y = need_hidden ? context.scratch(kGradY, rows * hid * 2, x) : nullptr;
  float* prod = need_weights ? static_cast<float*>(context.scratch(kProd, rows * hid * 4, x))
                             : nullptr;
  launch_grad_scale(grad_out.data_ptr(), g_bf16, y, weights.data_ptr<float>(), weights.stride(0),
                    grad_y, prod, rows, hid, stream);
  at::Tensor grad_weights;
  if (need_weights) {
    grad_weights = at::empty({rows, 1}, weights.options());
    // one launch with ATen's own reduction tree per segment; ATen itself when that is not mirrored
    if (!launch_segment_row_sum(prod, grad_weights.data_ptr<float>(), counts.data(),
                                static_cast<int>(counts.size()), hid, stream)) {
      const auto f32 = weights.options();
      for (size_t i = 0; i < counts.size(); ++i) {
        at::Tensor dst =
            at::from_blob(grad_weights.data_ptr<float>() + offset[i], {counts[i], 1}, f32);
        at::Tensor src = at::from_blob(prod + offset[i] * hid, {counts[i], hid}, f32);
        at::sum_out(dst, src, {1}, true);
      }
    }
  }
  at::Tensor grad_hidden;
  if (need_hidden) {
    void* grad_a = context.scratch(kGradA, rows * inter * 2, x);
    seg_matmul_raw(context, grad_y, down, false, counts, offset, grad_a, x);
    void* grad_h = context.scratch(kGradH, rows * 2 * inter * 2, x);
    launch_swiglu_bwd(h, grad_a, grad_h, rows, inter, stream);
    grad_hidden = at::empty({rows, hid}, x.options());
    seg_matmul_raw(context, grad_h, gate_up, false, counts, offset, grad_hidden.data_ptr(), x);
  }
  return std::make_tuple(grad_hidden, grad_weights);
}
#endif  // SOUP_EXPERT_GEMM_CUDA_KERNELS

// The pooled expert forward is the SwiGLU projection times its routing weights.
at::Tensor expert_forward(ExpertContext& context,
                          const at::Tensor& hidden, const at::Tensor& weights,
                          const at::Tensor& gate_up, const at::Tensor& down,
                          const std::vector<int64_t>& counts) {
  check_expert(hidden, gate_up, down);
  TORCH_CHECK(weights.device() == hidden.device() && weights.dim() == 2 &&
              weights.size(0) == hidden.size(0) && weights.size(1) == 1,
              "invalid expert routing weights");
  c10::cuda::CUDAGuard guard(hidden.device());
  at::AutoDispatchBelowAutograd no_autograd;  // skip the VariableType layer: same kernels, less CPU
  const at::Tensor x = hidden.contiguous();
  const auto offset = offsets_of(counts, x.size(0));
  context.prepare_arena(x, x.size(1), down.size(1));
#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
  if (weights_ok(weights, x.size(0))) {
    return expert_forward_kernels(context, x, weights, gate_up, down, counts, offset);
  }
#endif
  const at::Tensor h = seg_matmul(context, x, gate_up, true, counts, offset);
  const auto halves = h.chunk(2, -1);
  const at::Tensor a = at::mul(at::silu(halves[0]), halves[1]);
  const at::Tensor y = seg_matmul(context, a, down, true, counts, offset);
  return at::mul(y, weights);
}

// The direct backward uses the operations in direct_expert_backward.expert_vjp.
// The routing-weight reduction is evaluated per segment.
std::tuple<at::Tensor, at::Tensor> expert_backward(
    ExpertContext& context, const at::Tensor& hidden, const at::Tensor& weights,
    const at::Tensor& gate_up,
    const at::Tensor& down, const at::Tensor& grad_out, const std::vector<int64_t>& counts,
    bool need_hidden, bool need_weights) {
  check_expert(hidden, gate_up, down);
  TORCH_CHECK(weights.device() == hidden.device() && weights.dim() == 2 &&
              weights.size(0) == hidden.size(0) && weights.size(1) == 1,
              "invalid expert routing weights");
  TORCH_CHECK(grad_out.device() == hidden.device() &&
              grad_out.sizes() == hidden.sizes(),
              "invalid expert output gradient");
  c10::cuda::CUDAGuard guard(hidden.device());
  at::AutoDispatchBelowAutograd no_autograd;  // skip the VariableType layer: same kernels, less CPU
  const at::Tensor x = hidden.contiguous();
  const auto offset = offsets_of(counts, x.size(0));
  context.prepare_arena(x, x.size(1), down.size(1));
#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
  const bool g_ok = grad_out.is_contiguous() && (grad_out.scalar_type() == at::kBFloat16 ||
                                                 grad_out.scalar_type() == at::kFloat);
  if (weights_ok(weights, x.size(0)) && g_ok) {
    return expert_backward_kernels(context, x, weights, gate_up, down, grad_out, counts, offset,
                                   need_hidden, need_weights);
  }
#endif
  const at::Tensor h = seg_matmul(context, x, gate_up, true, counts, offset);
  const auto halves = h.chunk(2, -1);
  const at::Tensor& gate = halves[0];
  const at::Tensor& up = halves[1];
  const at::Tensor s = at::silu(gate);
  const at::Tensor a = at::mul(s, up);
  at::Tensor y;
  if (need_weights) y = seg_matmul(context, a, down, true, counts, offset);
  const auto out_dtype = need_weights ? y.scalar_type() : a.scalar_type();
  const at::Tensor g = grad_out.to(at::promote_types(out_dtype, weights.scalar_type()));
  at::Tensor grad_weights;
  if (need_weights) {
    const at::Tensor prod = at::mul(g, y).to(weights.scalar_type());
    grad_weights = at::empty({x.size(0), 1}, weights.options());
    for (size_t i = 0; i < counts.size(); ++i) {
      at::Tensor dst = grad_weights.narrow(0, offset[i], counts[i]);
      at::sum_out(dst, prod.narrow(0, offset[i], counts[i]), {1}, true);
    }
  }
  at::Tensor grad_hidden;
  if (need_hidden) {
    const at::Tensor grad_y = at::mul(g, weights).to(out_dtype).contiguous();
    const at::Tensor grad_a = seg_matmul(context, grad_y, down, false, counts, offset);
    const at::Tensor grad_gate = at::silu_backward(at::mul(grad_a, up), gate);
    const at::Tensor grad_h = at::cat({grad_gate, at::mul(grad_a, s)}, -1);
    grad_hidden = seg_matmul(context, grad_h, gate_up, false, counts, offset);
  }
  return std::make_tuple(grad_hidden, grad_weights);
}

}  // namespace


PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("heuristics", &heuristics);
  module.def("matmul", &matmul);
  pybind11::class_<ExpertContext>(module, "ExpertContext", pybind11::module_local())
      .def(pybind11::init<>())
      .def("register_algo", &ExpertContext::register_algo)
      .def("expert_forward", &expert_forward)
      .def("expert_backward", &expert_backward)
      .def("scratch_stats", &ExpertContext::scratch_stats);
#ifdef SOUP_EXPERT_GEMM_CUDA_KERNELS
  module.attr("has_kernels") = true;
#else
  module.attr("has_kernels") = false;
#endif
}
