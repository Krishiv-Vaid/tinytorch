// A tour of the API: tensors, views, broadcasting, autograd, a module, an optimizer.

#include <cstdio>
#include <iostream>

#include "tinytorch/tinytorch.h"

using namespace tt;

int main() {
    manual_seed(0);

    // Tensors and zero-copy views.
    Tensor x = Tensor::arange(0, 6).reshape({2, 3});
    Tensor xt = x.t();  // a view: same storage, swapped strides
    std::cout << "x =\n" << x << "\nx.t() =\n" << xt << '\n';
    std::cout << "x.t() shares storage with x: " << std::boolalpha << xt.shares_storage(x)
              << ", contiguous: " << xt.is_contiguous() << "\n\n";

    // Broadcasting: [2, 3] + [3] and [2, 1].
    std::cout << "x + [10, 20, 30] =\n" << x + Tensor::from({10, 20, 30}, {3}) << "\n\n";

    // Autograd.
    Tensor w = Tensor::randn({3, 2}, /*requires_grad=*/true);
    Tensor b = Tensor::zeros({2}, true);
    Tensor loss = (matmul(x, w) + b).relu().pow(2).mean();
    loss.backward();
    std::cout << "loss = " << loss.item() << "\ndloss/dw =\n" << w.grad() << "\ndloss/db = " << b.grad() << "\n\n";

    // Check that gradient against finite differences, in double precision.
    auto check = gradcheck([](const std::vector<TensorD>& in) { return (matmul(in[0], in[1]) + in[2]).tanh().sum(); },
                           {TensorD::randn({2, 3}), TensorD::randn({3, 2}, true), TensorD::randn({2}, true)});
    std::cout << "gradcheck: " << (check.ok ? "passed" : "FAILED") << ", " << check.checked
              << " partial derivatives, max abs error " << check.max_abs_error << "\n\n";

    // A module and an optimizer: fit y = 3x - 1.
    nn::Linear lin(1, 1);
    optim::SGD opt(lin.parameters(), {.lr = 0.1, .momentum = 0.9});
    Tensor inputs = Tensor::linspace(-1, 1, 32).reshape({32, 1});
    Tensor targets = inputs * 3 - 1;
    for (int step = 0; step < 100; ++step) {
        opt.zero_grad();
        mse_loss(lin(inputs), targets).backward();
        opt.step();
    }
    std::printf("fitted y = %.3f x %+.3f\n", lin.weight.item(), lin.bias.item());
    std::cout << "GEMM kernel: " << gemm_kernel_name() << ", threads: " << num_threads() << '\n';
}
