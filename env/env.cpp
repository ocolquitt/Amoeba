//
// Created by sc on 3/21/26.
//
#include "../core/core.h"

class Box {

    Tensor position = Tensor::tensor({0,0}, {2});
    std::vector<float> box_values = {2,3,4,1,2,3,0,1,2};
    Tensor box = Tensor::tensor(box_values, {3,3});
    float reward = 0;

public:


     void move_x(int l_or_r) {
        if (l_or_r == -1) {
             if (position[0].item() != 0) {
                  position[0] -= 1;
             } else {
                  reward -= 1;
             }
         }
        if (l_or_r == 1) {
             if (position[0].item() != 2) {
                  position[0] += 1;
             } else {
                  reward -= 1;
             }
        }
    }

    void move_y(int u_or_d) {
        if (u_or_d == -1) {
             if (position[1].item() != 0) {
                  position[1] -= 1;
             } else {
                  reward -= 1;
             }
        }
        if (u_or_d == 1) {
             if (position[1].item() != 2) {
                  position[1] += 1;
             } else {
                  reward -= 1;
             }
        }
    }


};