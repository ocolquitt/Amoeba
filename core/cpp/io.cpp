//
// Created by sc on 4/25/26.
//

#include "../core.h"

// https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_tensor_str.py
std::string tensor2str(std::vector<size_t>& coords, int dim, int indent, const Tensor& self) {
    // if at the last dim (float layer) then calculate idx and return element
    if (dim == self.shape.size()) {
        size_t idx = 0;
        for (int i = self.shape.size() - 1; i >=0; i--) {
            idx += coords[i] * self.strides[i];
        }

        std::ostringstream oss;
        oss << std::setprecision(4) << std::defaultfloat << self.data()[idx];
        return oss.str();
    }

    // slice for each sub array
    std::vector<std::string> slices = {};
    for(size_t j = 0; j < self.shape[dim]; j++)
    {
        coords[dim] = j;
        slices.push_back(tensor2str(coords, dim+1, indent+1, self));
    }

    int newline_count = std::max(0, (int)(self.shape.size() - dim ) - 1);
    int space_count   = std::max(0, indent + 1);

    std::string seperator = std::string(",") + (dim != self.shape.size() - 1 ? std::string(newline_count, '\n') : "") + std::string(space_count, ' ');

    std::string tensor_str;
    for (int k = 0; k < slices.size(); k++) {
        tensor_str += slices[k];
        if (k != slices.size() - 1) {
            tensor_str += seperator;
        }
    }
    return "[" + tensor_str + "]";
}
