// Three interleaved spirals, classified by an MLP. Runs in about a second and
// shows the training-loop idioms: ArenaScope per step, AdamW, cosine schedule
// with warmup, gradient clipping, train/eval mode and saving the weights.

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>

#include "tinytorch/tinytorch.h"

using namespace tt;

int main() {
    manual_seed(42);
    const int64_t per_class = 300, classes = 3, n = per_class * classes;
    std::vector<float> pts;
    std::vector<int64_t> labels;
    std::mt19937 gen(7);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    for (int64_t c = 0; c < classes; ++c)
        for (int64_t i = 0; i < per_class; ++i) {
            const float r = float(i) / float(per_class);
            const float t = float(c) * 4.0f + 4.0f * r + noise(gen);
            pts.push_back(r * std::sin(t));
            pts.push_back(r * std::cos(t));
            labels.push_back(c);
        }
    const Tensor x = Tensor::from(pts, {n, 2});

    auto model = std::make_shared<nn::Sequential>(
        std::make_shared<nn::Linear>(2, 128), std::make_shared<nn::GELU>(), std::make_shared<nn::Linear>(128, 128),
        std::make_shared<nn::GELU>(), std::make_shared<nn::Dropout>(0.05f), std::make_shared<nn::Linear>(128, classes));
    std::cout << *model << '\n';

    const int epochs = 300;
    optim::AdamW opt(model->parameters(), {.lr = 1e-2, .weight_decay = 1e-4});
    optim::CosineLR sched(opt, epochs, 1e-4, 10);

    const auto t0 = std::chrono::steady_clock::now();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        ArenaScope step_memory;  // every intermediate of this step lives in one recycled arena
        model->train();
        opt.zero_grad();
        Tensor loss = cross_entropy((*model)(x), labels, 0.05f);
        loss.backward();
        optim::clip_grad_norm(opt.params(), 5.0);
        opt.step();
        sched.step();
        if (epoch % 50 == 0 || epoch == epochs - 1) {
            NoGradGuard ng;
            model->eval();
            const auto pred = (*model)(x).argmax(1).to_vector();
            int64_t correct = 0;
            for (int64_t i = 0; i < n; ++i) correct += int64_t(pred[size_t(i)]) == labels[size_t(i)];
            std::cout << "epoch " << std::setw(3) << epoch << "  loss " << std::fixed << std::setprecision(4)
                      << loss.item() << "  accuracy " << std::setprecision(1) << 100.0 * double(correct) / double(n)
                      << "%  lr " << std::setprecision(5) << opt.lr() << '\n';
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "trained in " << std::setprecision(2) << secs << " s\n";
    model->save("spiral.ttsd");
    std::cout << "weights saved to spiral.ttsd\n";
}
