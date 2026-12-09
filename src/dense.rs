use crate::tensor::Tensor;

#[derive(Clone, PartialEq)]
pub struct Linear {
    input_size: usize,
    output_size: usize,
    w: Tensor,
    b: Tensor,

    input: Tensor,
    dw: Tensor,
    db: Tensor,
}

impl Linear {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        assert!(input_size > 0);
        assert!(output_size > 0);
        Self {
            input_size,
            output_size,
            // He uniform: U(-1, 1) has variance 1/3, so sqrt(6 / n) gives Var(w) = 2 / n
            w: f32::sqrt(6.0 / input_size as f32) * &Tensor::rand(vec![input_size, output_size]),
            b: Tensor::zero(vec![output_size]),
            dw: Tensor::zero(vec![input_size, output_size]),
            db: Tensor::zero(vec![output_size]),
            input: Tensor::zero(vec![input_size]),
        }
    }

    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        self.input = x.clone();
        &Tensor::mat_mul(x, &self.w) + &Tensor::from_tensor(&self.b, self.input.shape()[0])
    }

    pub fn backward(&mut self, e: &Tensor) -> Tensor {
        // cal dw
        assert_eq!(e.shape(), [self.input.shape()[0], self.output_size]);
        self.dw = Tensor::mat_mul(&self.input.transpose(), &e);
        self.db = Tensor::zero(vec![self.output_size]);
        for row in 0..e.shape()[0] {
            for col in 0..e.shape()[1] {
                self.db.data_mut()[col] += e.data()[row * e.shape()[1] + col];
            }
        }

        // EW^T
        Tensor::mat_mul(e, &self.w.transpose())
    }

    pub fn update_weights(&mut self, lr: f32) {
        self.w.add(&(-lr * &self.dw));
        self.b.add(&(-lr * &self.db));
    }
}
