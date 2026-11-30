Structure: 
- Most code exists under "core/"
- "core/cuda/" contains all CUDA kernels
- "core/cpp/" contains C++ helper functions
- "core/graph/" is a work-in-progress
- "core/core.h" is the main header file
- "core/tensor.cpp" contains the definition of Tensor and its related methods
- "env/" is a work-in-progress
- "main.cpp" currently contains a simple neural network which learns to multiply two one digit integers (although you may also pass floats)

TODO:
- I will work on adding more operations, adding a computation graph (tape based), and adding auto-differentiation.
- I will also work on a simple environment to test reinforcement learning models.
