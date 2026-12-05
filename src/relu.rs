use crate::tensor::Tensor;

pub struct ReLU {
    mask: Tensor,
}

impl ReLU {
    pub fn new() -> Self {
        Self {
            mask: Tensor::zero(vec![1]),
        }
    }

    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        self.mask.data = x
            .data
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
            .collect();
        self.mask.shape = x.shape.clone();
        Tensor {
            data: x.data.iter().map(|x| x.max(0.0)).collect(),
            shape: x.shape.clone(),
        }
    }

    pub fn backword(&self, grad: &Tensor) -> Tensor {
        Tensor::hadamard_prod(grad, &self.mask)
    }
}
