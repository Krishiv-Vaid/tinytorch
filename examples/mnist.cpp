// MNIST with an MLP or a small CNN.
//
//   python3 tools/download_mnist.py data/mnist
//   ./build/examples/mnist --data data/mnist --model cnn --epochs 3
//
// Options: --model mlp|cnn  --epochs N  --batch N  --lr X  --threads N
//          --limit N (use only the first N training images)  --save FILE

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

#include "tinytorch/tinytorch.h"

using namespace tt;

namespace {

uint32_t read_be32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return uint32_t(b[0]) << 24 | uint32_t(b[1]) << 16 | uint32_t(b[2]) << 8 | uint32_t(b[3]);
}

// IDX image file -> [N, 1, 28, 28] normalised floats.
Tensor load_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    TT_CHECK(f.good(), "cannot open ", path, " (run tools/download_mnist.py first)");
    TT_CHECK(read_be32(f) == 2051, path, " is not an IDX image file");
    const int64_t n = read_be32(f), rows = read_be32(f), cols = read_be32(f);
    std::vector<unsigned char> raw(size_t(n * rows * cols));
    f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
    TT_CHECK(f.good(), path, " is truncated");
    std::vector<float> v(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) v[i] = (float(raw[i]) / 255.0f - 0.1307f) / 0.3081f;
    return Tensor::from(v, {n, 1, rows, cols});
}

std::vector<int64_t> load_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    TT_CHECK(f.good(), "cannot open ", path);
    TT_CHECK(read_be32(f) == 2049, path, " is not an IDX label file");
    const uint32_t n = read_be32(f);
    std::vector<unsigned char> raw(n);
    f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(n));
    TT_CHECK(f.good(), path, " is truncated");
    return std::vector<int64_t>(raw.begin(), raw.end());
}

std::shared_ptr<nn::Sequential> make_model(const std::string& kind) {
    using namespace nn;
    if (kind == "mlp")
        return std::make_shared<Sequential>(std::make_shared<Flatten>(), std::make_shared<Linear>(784, 512),
                                            std::make_shared<ReLU>(), std::make_shared<Dropout>(0.1f),
                                            std::make_shared<Linear>(512, 256), std::make_shared<ReLU>(),
                                            std::make_shared<Linear>(256, 10));
    TT_CHECK(kind == "cnn", "unknown model '", kind, "' (mlp or cnn)");
    return std::make_shared<Sequential>(
        std::make_shared<Conv2d>(1, 16, 5, 1, 2), std::make_shared<ReLU>(), std::make_shared<MaxPool2d>(2),
        std::make_shared<Conv2d>(16, 32, 5, 1, 2), std::make_shared<ReLU>(), std::make_shared<MaxPool2d>(2),
        std::make_shared<Flatten>(), std::make_shared<Linear>(32 * 7 * 7, 128), std::make_shared<ReLU>(),
        std::make_shared<Dropout>(0.1f), std::make_shared<Linear>(128, 10));
}

// Copies the rows `idx[begin:end]` of x into a contiguous batch.
Tensor gather_rows(const Tensor& x, const std::vector<int64_t>& idx, size_t begin, size_t end) {
    Shape s = x.shape();
    s[0] = int64_t(end - begin);
    Tensor out = Tensor::empty(s);
    const int64_t row = x.numel() / x.size(0);
    for (size_t i = begin; i < end; ++i)
        std::copy(x.data() + idx[i] * row, x.data() + (idx[i] + 1) * row, out.data() + int64_t(i - begin) * row);
    return out;
}

double accuracy(nn::Module& model, const Tensor& x, const std::vector<int64_t>& y) {
    NoGradGuard ng;
    model.eval();
    int64_t correct = 0;
    for (int64_t b = 0; b < x.size(0); b += 1000) {
        ArenaScope scope;
        const int64_t e = std::min<int64_t>(b + 1000, x.size(0));
        const auto pred = model(x.narrow(0, b, e - b)).argmax(1).to_vector();
        for (int64_t i = b; i < e; ++i) correct += int64_t(pred[size_t(i - b)]) == y[size_t(i)];
    }
    return double(correct) / double(x.size(0));
}

}  // namespace

int main(int argc, char** argv) {
    std::string data = "data/mnist", kind = "cnn", save;
    int epochs = 3;
    int64_t batch = 64, limit = 0;
    double lr = 2e-3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--data") data = v;
        else if (a == "--model") kind = v;
        else if (a == "--epochs") epochs = std::stoi(v);
        else if (a == "--batch") batch = std::stoll(v);
        else if (a == "--lr") lr = std::stod(v);
        else if (a == "--threads") set_num_threads(std::stoi(v));
        else if (a == "--limit") limit = std::stoll(v);
        else if (a == "--save") save = v;
        else {
            std::cerr << "unknown option " << a << '\n';
            return 1;
        }
    }

    try {
        Tensor x_train = load_images(data + "/train-images-idx3-ubyte");
        auto y_train = load_labels(data + "/train-labels-idx1-ubyte");
        const Tensor x_test = load_images(data + "/t10k-images-idx3-ubyte");
        const auto y_test = load_labels(data + "/t10k-labels-idx1-ubyte");
        if (limit > 0 && limit < x_train.size(0)) {
            x_train = x_train.narrow(0, 0, limit).contiguous();
            y_train.resize(size_t(limit));
        }
        std::printf("train %lld, test %lld images; %s; GEMM %s, %d threads\n", (long long)x_train.size(0),
                    (long long)x_test.size(0), kind.c_str(), gemm_kernel_name(), num_threads());

        manual_seed(0);
        auto model = make_model(kind);
        std::cout << *model;
        const int64_t steps_per_epoch = (x_train.size(0) + batch - 1) / batch;
        optim::AdamW opt(model->parameters(), {.lr = lr, .weight_decay = 1e-4});
        optim::CosineLR sched(opt, epochs * steps_per_epoch, lr * 0.01, steps_per_epoch / 4);

        std::vector<int64_t> order(size_t(x_train.size(0)));
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(1);
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            std::shuffle(order.begin(), order.end(), gen);
            model->train();
            const auto t0 = std::chrono::steady_clock::now();
            double loss_sum = 0;
            for (size_t b = 0; b < order.size(); b += size_t(batch)) {
                ArenaScope scope;
                const size_t e = std::min(order.size(), b + size_t(batch));
                const Tensor xb = gather_rows(x_train, order, b, e);
                std::vector<int64_t> yb(e - b);
                for (size_t i = b; i < e; ++i) yb[i - b] = y_train[size_t(order[i])];
                opt.zero_grad();
                Tensor loss = cross_entropy((*model)(xb), yb);
                loss.backward();
                opt.step();
                sched.step();
                loss_sum += loss.item() * double(e - b);
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double acc = accuracy(*model, x_test, y_test);
            std::printf("epoch %d  train loss %.4f  test accuracy %.2f%%  %.1f s (%.0f images/s)\n", epoch,
                        loss_sum / double(order.size()), 100 * acc, secs, double(order.size()) / secs);
            std::fflush(stdout);
        }
        if (!save.empty()) {
            model->save(save);
            std::printf("saved %s\n", save.c_str());
        }
    } catch (const tt::Error& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
