//
// Created by sc on 4/25/26.
//

#include <utility>

#include "../core.h"


Node::Node(Op operation_, Tensor& value_, int grad_fn_, std::vector<std::shared_ptr<Node>> parents_) :
    operation(operation_),
    value(value_.view(value_.shape, value_.strides)),
    grad_fn(grad_fn_),
    parents(std::move(parents_)),
    grad(Tensor::null_tensor()) {}


void Node::backward() {

}
