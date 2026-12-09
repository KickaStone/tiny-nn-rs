#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl std::ops::Add for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: Self) -> Tensor {
        assert!(self.is_same_shape(rhs), "shape must be the same");
        let data = self
            .data
            .iter()
            .zip(&rhs.data)
            .map(|(a, b)| a + b)
            .collect();
        let shape = self.shape.clone();
        Tensor { data, shape }
    }
}

impl std::ops::Sub for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: Self) -> Self::Output {
        assert_eq!(self.shape, rhs.shape, "shape must be the same");
        let data = self
            .data
            .iter()
            .zip(&rhs.data)
            .map(|(a, b)| a - b)
            .collect();
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
}

impl std::ops::Mul<&Tensor> for f32 {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        let data = rhs.data.iter().map(|a| self * a).collect();
        let shape = rhs.shape.clone();
        Tensor { data, shape }
    }
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected = shape.iter().product::<usize>();
        assert!(expected > 0);
        assert_eq!(expected, data.len(), "data length is not match with shape");
        Self { data, shape }
    }

    /// Elements in row-major order.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mutable elements in row-major order; the length cannot be changed.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn is_same_shape(&self, rhs: &Self) -> bool {
        self.shape == rhs.shape
    }

    pub fn from_tensor(t: &Tensor, dim: usize) -> Tensor {
        // [t, t, ... , t] dim x t
        let mut shape = t.shape.clone();
        shape.insert(0, dim);
        let mut data = t.data.clone();
        for _ in 1..dim {
            data.append(&mut t.data.clone());
        }
        Tensor::new(data, shape)
    }

    pub fn add(&mut self, rhs: &Self) {
        assert!(self.is_same_shape(rhs), "shape must be the same");
        self.data
            .iter_mut()
            .zip(rhs.data.iter())
            .for_each(|(s, r)| *s += r);
    }

    pub fn zero(shape: Vec<usize>) -> Self {
        let expected = shape.iter().product::<usize>();
        assert!(expected > 0);
        Self {
            data: vec![0.0; expected],
            shape,
        }
    }

    pub fn rand(shape: Vec<usize>) -> Self {
        let expected = shape.iter().product::<usize>();
        assert!(expected > 0);
        Self {
            data: (0..expected)
                .map(|_| rand::random_range(-1.0..1.0))
                .collect(),
            shape,
        }
    }

    pub fn transpose(&self) -> Self {
        assert_eq!(self.shape.len(), 2, "matrix must be two-dimensional");
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut result = Self::zero(vec![cols, rows]);
        for col in 0..cols {
            for row in 0..rows {
                result.data[col * rows + row] = self.data[row * cols + col];
            }
        }
        result
    }

    pub fn mul_mat(&self, right: &Self) -> Self {
        let left = self;
        assert_eq!(left.shape.len(), 2, "left matrix must be two-dimensional");
        assert_eq!(right.shape.len(), 2, "right matrix must be two-dimensional");

        let (left_rows, left_cols) = (left.shape[0], left.shape[1]);
        let (right_rows, right_cols) = (right.shape[0], right.shape[1]);
        assert_eq!(left_cols, right_rows, "left columns must equal right rows");

        let mut result = Self::zero(vec![left_rows, right_cols]);
        for row in 0..left_rows {
            for col in 0..right_cols {
                for inner in 0..left_cols {
                    result.data[row * right_cols + col] +=
                        left.data[row * left_cols + inner] * right.data[inner * right_cols + col];
                }
            }
        }
        result
    }

    pub fn mat_mul(left: &Self, right: &Self) -> Self {
        left.mul_mat(right)
    }

    pub fn hadamard_prod(left: &Self, right: &Self) -> Self {
        assert_eq!(left.shape, right.shape, "shapes must be equal");
        let mut result = Self::zero(left.shape.clone());
        for i in 0..left.data.len() {
            result.data[i] = left.data[i] * right.data[i];
        }
        result
    }
}

impl std::fmt::Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor(shape={:?}, data={:?})", self.shape, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::Tensor;

    #[test]
    fn test_create() {
        let shape = vec![1, 1, 1, 3];
        let t = Tensor::new(vec![1.0, 1.0, 1.0], shape);
        assert_eq!(t.data, [1.0; 3]);
    }

    #[test]
    fn test_scale_mul() {
        let s: f32 = 2.0;
        let shape = vec![1, 1, 2, 2];
        let data = vec![1.0, 2.0, 2.0, 3.0];
        let t = Tensor::new(data.clone(), shape.clone());
        let expected_data = data.iter().map(|x| s * x).collect();
        let expected = Tensor::new(expected_data, shape);
        let got = s * &t;
        assert_eq!(got, expected);
    }

    #[test]
    fn test_add() {
        let shape = vec![1, 1, 2, 2];
        let data = vec![1.0, 2.0, 2.0, 3.0];
        let t1 = Tensor::new(data.clone(), shape.clone());
        let t2 = Tensor::new(data.clone(), shape.clone());
        let t3 = &t1 + &t2;
        let data_expected = data.iter().map(|x| 2.0 * x).collect();
        assert_eq!(t3, Tensor::new(data_expected, shape.clone()));
    }

    #[test]
    fn transpose_rectangular() {
        let matrix = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
        let expected = Tensor::new(vec![1., 4., 2., 5., 3., 6.], vec![3, 2]);
        assert_eq!(matrix.transpose(), expected);
    }

    #[test]
    fn mat_mul_rectangular() {
        let left = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
        let right = Tensor::new(
            vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            vec![3, 4],
        );
        let expected = Tensor::new(vec![38., 44., 50., 56., 83., 98., 113., 128.], vec![2, 4]);
        assert_eq!(left.mul_mat(&right), expected);
    }

    #[test]
    fn mat_mul_matches_naive_for_various_row_counts() {
        // Cover row counts below, at, and above multiples of 4 (block + remainder paths).
        // Small integers keep the f32 results exact.
        let (inner, cols) = (3, 5);
        let right_data = (0..inner * cols).map(|i| (i * 5 % 13) as f32 - 6.0);
        let right = Tensor::new(right_data.collect(), vec![inner, cols]);

        for rows in 1..=9 {
            let left_data = (0..rows * inner).map(|i| (i * 7 % 29) as f32 - 14.0);
            let left = Tensor::new(left_data.collect(), vec![rows, inner]);

            let mut expected = Tensor::zero(vec![rows, cols]);
            for r in 0..rows {
                for c in 0..cols {
                    expected.data[r * cols + c] = (0..inner)
                        .map(|k| left.data[r * inner + k] * right.data[k * cols + c])
                        .sum();
                }
            }
            assert_eq!(left.mul_mat(&right), expected, "rows = {rows}");
        }
    }

    #[test]
    #[should_panic(expected = "left columns must equal right rows")]
    fn mat_mul_rejects_incompatible_shapes() {
        Tensor::zero(vec![2, 3]).mul_mat(&Tensor::zero(vec![2, 4]));
    }

    #[test]
    #[should_panic(expected = "left matrix must be two-dimensional")]
    fn mat_mul_rejects_left_vector() {
        Tensor::zero(vec![3]).mul_mat(&Tensor::zero(vec![3, 2]));
    }

    #[test]
    #[should_panic(expected = "right matrix must be two-dimensional")]
    fn mat_mul_rejects_right_vector() {
        Tensor::zero(vec![2, 3]).mul_mat(&Tensor::zero(vec![3]));
    }

    #[test]
    fn test_hadamard_prod() {
        let a = Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]);
        let b = Tensor::new(vec![5., 6., 7., 8.], vec![2, 2]);
        let expected = Tensor::new(vec![5., 12., 21., 32.], vec![2, 2]);
        assert_eq!(Tensor::hadamard_prod(&a, &b), expected);
    }
}
