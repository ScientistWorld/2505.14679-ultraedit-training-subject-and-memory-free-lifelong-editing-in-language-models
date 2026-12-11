# Paper's Method

## Key Contribution

UltraEdit is a training-free, subject-free, and memory-free lifelong model editing method for language models. It computes direct parameter shifts from hidden states and answer-loss gradients, then stabilizes repeated edits with online feature normalization.

## Approach

For each edit instance, the method runs a forward pass through selected editable feed-forward modules to capture the hidden state at every answer-token position. It then runs a backward pass on the supervised answer loss to capture the gradient of the module output at the same positions. The hidden state and gradient are concatenated into an editing feature.

Across lifelong editing turns, running mean and variance statistics are maintained for these concatenated features. Each turn normalizes the current features, splits them back into hidden and gradient components, scales the gradient direction by the squared normalized hidden-state norm, and solves a closed-form ridge least-squares system:

`Delta theta = (H^T H + I)^-1 H^T V`.

The resulting matrix is applied directly to the selected module weights. No auxiliary network, subject localization, external memory, or iterative optimization is used.

## Main Claims

The primary claim is that this one-step closed-form editor can produce high efficacy and generalization while preserving specificity in lifelong editing. Secondary claims are that online normalization is essential for stability and that the method scales to many edits with lower memory and faster editing than prior approaches.
