#include <algorithm>
#include <unordered_map>
#include <random>
#include <iostream>
#include "core/core.h"
#include "env/env.h"


struct graph {
    Tensor x;
    Tensor z1;
    Tensor a1;
    Tensor z2;
    Tensor a2;


    graph(Tensor x,
    Tensor z1,
    Tensor a1,
    Tensor z2,
    Tensor a2)
        : x(std::move(x)), z1(std::move(z1)), a1(std::move(a1)), z2(std::move(z2)), a2(std::move(a2)) {}
};
struct nn {
    Tensor w1 = Tensor::randn({64, 2});
    Tensor b1 = Tensor::zeros({64, 1});
    Tensor w2 = Tensor::randn({32, 64}) * 0.1767766953; // sqrt((2 / 64))
    Tensor b2 = Tensor::zeros({32, 1});
    Tensor w3 = Tensor::randn({1, 32}) * 0.25; // sqrt((2 / 32))
    Tensor b3 = Tensor::zeros({1, 1});

    std::unordered_map<std::string, Tensor> m = {
        {"w1", Tensor::zeros(w1.shape)},   {"b1", Tensor::zeros(b1.shape)},
        {"w2", Tensor::zeros(w2.shape)},   {"b2", Tensor::zeros(b2.shape)},
        {"w3", Tensor::zeros(w3.shape)},  {"b3", Tensor::zeros(b3.shape)}
    };
    std::unordered_map<std::string, Tensor> v = {
        {"w1", Tensor::zeros(w1.shape)},   {"b1", Tensor::zeros(b1.shape)},
        {"w2", Tensor::zeros(w2.shape)},   {"b2", Tensor::zeros(b2.shape)},
        {"w3", Tensor::zeros(w3.shape)},  {"b3", Tensor::zeros(b3.shape)}
    };

    float lr = 1e-3;
    float beta1 = 0.9;
    float beta2 = 0.999;
    float epsilon = 1e-8;
    int t = 0;

    std::pair<Tensor, graph> forward(Tensor& x) {
        Tensor z1 = matmul_without_c(w1, x, 1) + b1;
        Tensor a1 = ReLU(z1);

        Tensor z2 = matmul_without_c(w2, a1, 1) +b2;
        Tensor a2 = ReLU(z2);

        Tensor y = matmul_without_c(w3, a2, 1) + b3;
        return {y, graph{x, z1, a1, z2, a2}};
    }

    void backprop(float prediction, float target, graph g) {
        float dy = 2*(prediction - target);
        Tensor dw3 = g.a2.transpose() * dy;

        Tensor db3 = Tensor::tensor(std::vector<float>(1, dy), {1}, GPU);


        Tensor da2 = w3.transpose() * dy;

        Tensor z2RB = ReLU_backward(g.z2);
        Tensor dz2 = da2 * z2RB;

        Tensor a1T = g.a1.transpose();
        Tensor dw2 = matmul_without_c(dz2, a1T, 1);

        Tensor db2 = dz2.view(dz2.shape, dz2.strides);

        Tensor w2T = w2.transpose();
        Tensor da1 = matmul_without_c(w2T, dz2, 1);

        Tensor z1RB = ReLU_backward(g.z1);
        Tensor dz1 = da1 * z1RB;

        Tensor xT = g.x.transpose();
        Tensor dw1 = matmul_without_c(dz1, xT, 1);

        Tensor db1 = dz1.view(dz1.shape, dz1.strides);

        dw1 *= lr;
        db1 *= lr;
        dw2 *= lr;
        db2 *= lr;
        dw3 *= lr;
        db3 *= lr;

        w1 -= dw1;
        b1 -= db1;
        w2 -= dw2;
        b2 -= db2;
        w3 -= dw3;
        b3 -= db3;



        // t++;
        // std::vector<std::string> params = {"w1", "b1", "w2", "b2", "w3", "b3"};
        // std::vector<Tensor> grads = {dw1, db1, dw2, db2, dw3, db3};
        //
        // for (int i = 0; i < params.size(); i++) {
        //
        //     Tensor grad = grads[i];
        //
        //     const std::string& param = params[i];
        //
        //     // m = βm + (1 - β)g
        //     // v = βv + (1 - β)g^2
        //     Tensor m_second_addend = grad * (1 - beta1);
        //     m[param] = m[param] * beta1 + m_second_addend;
        //     Tensor v_second_addend = pow(grad, 2) * (1 - beta2);
        //     v[param] = v[param] * beta2 + v_second_addend;
        //
        //     Tensor m_hat = m[param] / (1 - pow(beta1, t));
        //     Tensor v_hat = v[param] / (1 - pow(beta2, t));
        //
        //     Tensor update_sqrt_part = (sqrt(v_hat) + epsilon);
        //     Tensor update = (m_hat / update_sqrt_part) * lr;
        //     current_param -= update;
        // }
    }
};


int main() {
    nn net;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-9, 9);

    for (int iter = 0; iter < 30000; iter++) {
        int in1 = dist(rng);
        int in2 = dist(rng);

        Tensor x = Tensor::tensor(std::vector<float>{in1 / 10.0f, in2 / 10.0f}, {2, 1}, GPU);
        float target = in1 * in2 / 100.0f;

        auto [y, g] = net.forward(x);
        float pred = y.item();
        net.backprop(pred, target, g);

        if (iter % 1000 == 0) {
            float loss = (target - pred) * (target - pred);
            std::cout << "iter " << iter << ", loss " << loss << "\n";
        }
    }

    for (int i = 0; i < 10; i++) {
        int num1, num2;
        std::cout << "num1: "; std::cin >> num1;
        std::cout << "num2: "; std::cin >> num2;

        Tensor x = Tensor::tensor(std::vector<float>{num1 / 10.0f, num2 / 10.0f}, {2, 1}, GPU);
        auto [y, g] = net.forward(x);
        std::cout << y * 100.0f << "\n";
    }
    return 0;
}