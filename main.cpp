#include <algorithm>
#include <unordered_map>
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

    Tensor forward(Tensor& x) {
        Tensor z1 = w1 * x + b1;
        Tensor a1 = ReLU(z1);

        Tensor z2 = w2 * a1 +b2;
        Tensor a2 = ReLU(z2);

        Tensor y = w3 * a2 + b3;
        return y; //(x, z1, a1, z2, a2)
    }

    void backprop(float prediction, float target, graph g) {
        float dy = 2*(prediction - target);
        Tensor dw3 = g.a2.transpose() * dy;

        Tensor db3 = Tensor::tensor(std::vector<float>(1, dy), {1}, GPU);


        Tensor da2 = w3.transpose() * dy;

        Tensor z2RB = ReLU_backward(g.z2);
        Tensor dz2 = da2 * z2RB;

        Tensor a1T = g.a1.transpose();
        Tensor dw2 = dz2 * a1T;

        Tensor db2 = dz2.view(dz2.shape, dz2.strides);


        Tensor da1 = w2.transpose() * dz2;

        Tensor z1RB = ReLU_backward(g.z1);
        Tensor dz1 = da1 * z1RB;

        Tensor xT = g.x.transpose();
        Tensor dw1 = dz1 * xT;

        Tensor db1 = dz1.view(dz1.shape, dz1.strides);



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
    Tensor A = Tensor::randint(1, 9, {32, 32});
    std::cout<<A<<"\n\n\n\n\n\n";
    Tensor B = Tensor::randint(1, 9, {32, 32});
    Tensor C = A * B;
    std::cout<<C;
    // Tensor y = x.permute({1,0,2});
    //
    // // std::cout<<"mem: ";
    // // for (int el = 0; el < x.numel; el++) {
    // //     std::cout<<x.data()[el]<<", ";
    // // }
    // std::cout<<"\n"<<y<<"\n\n\n";
    // // std::cout<<"y strides: ";
    // // for (int dim = 0; dim < y.ndim; dim++) {
    // //     std::cout<<y.strides[dim]<<", ";
    // // }
    //
    // Tensor z = y[1][1];
    // std::cout<<z<<"       "<<z.is_contiguous();

    return 0;
}