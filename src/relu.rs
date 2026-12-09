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
        let mask = x
            .data()
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
            .collect();
        self.mask = Tensor::new(mask, x.shape().to_vec());

        let data = x.data().iter().map(|v| v.max(0.0)).collect();
        Tensor::new(data, x.shape().to_vec())
    }

    pub fn backward(&self, grad: &Tensor) -> Tensor {
        Tensor::hadamard_prod(grad, &self.mask)
    }
}
