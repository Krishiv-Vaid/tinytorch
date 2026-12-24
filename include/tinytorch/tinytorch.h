#pragma once
// TinyTorch: a deep learning framework from scratch in C++20.
// Include this header for the whole public API.

#include "tinytorch/allocator.h"
#include "tinytorch/autograd.h"
#include "tinytorch/compile.h"
#include "tinytorch/distributed.h"
#include "tinytorch/dtype.h"
#include "tinytorch/engine.h"
#include "tinytorch/error.h"
#include "tinytorch/gemm.h"
#include "tinytorch/gradcheck.h"
#include "tinytorch/nn.h"
#include "tinytorch/ops.h"
#include "tinytorch/optim.h"
#include "tinytorch/parallel.h"
#include "tinytorch/quant.h"
#include "tinytorch/random.h"
#include "tinytorch/safetensors.h"
#include "tinytorch/shape.h"
#include "tinytorch/storage.h"
#include "tinytorch/tensor.h"
#include "tinytorch/tokenizer.h"
#include "tinytorch/transformer.h"

#define TINYTORCH_VERSION "1.2.0"
