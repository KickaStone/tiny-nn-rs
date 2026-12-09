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

        // Process 4 rows of `left` at a time to reuse each `right_row` in L1/SIMD registers
        let left_chunks = left.data.chunks_exact(4 * left_cols);
        let out_chunks = result.data.chunks_exact_mut(4 * right_cols);
        let rem_left = left_chunks.remainder();

        for (l_block, o_block) in left_chunks.zip(out_chunks) {
            let (l0, rest) = l_block.split_at(left_cols);
            let (l1, rest) = rest.split_at(left_cols);
            let (l2, l3) = rest.split_at(left_cols);

            let (o0, rest) = o_block.split_at_mut(right_cols);
            let (o1, rest) = rest.split_at_mut(right_cols);
            let (o2, o3) = rest.split_at_mut(right_cols);

            for (k, right_row) in right.data.chunks_exact(right_cols).enumerate() {
                let (a0, a1, a2, a3) = (l0[k], l1[k], l2[k], l3[k]);
                for c in 0..right_cols {
                    let b = right_row[c];
                    o0[c] += a0 * b;
                    o1[c] += a1 * b;
                    o2[c] += a2 * b;
                    o3[c] += a3 * b;
                }
            }
        }

        // Handle remaining 0..3 rows with contiguous `i-k-j` loop
        let processed_rows = (left_rows / 4) * 4;
        let rem_out = &mut result.data[processed_rows * right_cols..];
        for (left_row, out_row) in rem_left
            .chunks_exact(left_cols)
            .zip(rem_out.chunks_exact_mut(right_cols))
        {
            for (&a, right_row) in left_row.iter().zip(right.data.chunks_exact(right_cols)) {
                for (out, &b) in out_row.iter_mut().zip(right_row.iter()) {
                    *out += a * b;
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

    pub fn flatten(&self, start: usize, end: usize) -> Tensor {
        assert!(
            start <= end && end < self.shape.len(),
            "flatten dims out of bounds"
        );

        let mut shape = Vec::with_capacity(self.shape.len() - (end - start));
        shape.extend_from_slice(&self.shape[..start]);
        let mid: usize = self.shape[start..=end].iter().product();
        shape.push(mid);
        shape.extend_from_slice(&self.shape[end + 1..]);

        Tensor {
            data: self.data.clone(),
            shape,
        }
    }

    pub fn reshape(&self, shape: Vec<usize>) -> Self {
        assert!(!shape.is_empty());
        assert_eq!(self.data.len(), shape.iter().product::<usize>());
        Self {
            data: self.data.clone(),
            shape,
        }
    }

    pub fn transpose_axes(&self, ax1: usize, ax2: usize) -> Self {
        let n = self.shape.len();
        assert!(ax1 < n && ax2 < n, "transpose axes out of bounds");
        if ax1 == ax2 {
            return self.clone();
        }

        let mut new_shape = self.shape.clone();
        new_shape.swap(ax1, ax2);

        let mut old_stride = vec![1; n];
        let mut new_stride = vec![1; n];
        for i in 1..n {
            old_stride[n - i - 1] = old_stride[n - i] * self.shape[n - i];
            new_stride[n - i - 1] = new_stride[n - i] * new_shape[n - i];
        }

        let mut new_data = vec![0.0; self.data.len()];
        let mut new_index = vec![0; n];
        for i in 0..self.data.len() {
            let mut remain = i;
            for j in 0..n {
                new_index[j] = remain / new_stride[j];
                remain %= new_stride[j];
            }
            new_index.swap(ax1, ax2);
            let old_i: usize = new_index
                .iter()
                .zip(&old_stride)
                .map(|(&a, &b)| a * b)
                .sum();
            new_data[i] = self.data[old_i];
        }

        Self {
            data: new_data,
            shape: new_shape,
        }
    }

    pub fn into_reshape(mut self, shape: Vec<usize>) -> Self {
        assert!(!shape.is_empty());
        assert_eq!(self.data.len(), shape.iter().product::<usize>());
        self.shape = shape;
        self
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

    #[test]
    fn test_flatten() {
        let t = Tensor::zero(vec![2, 3, 4, 5]);
        assert_eq!(t.flatten(0, 1).shape, vec![6, 4, 5]);
        assert_eq!(t.flatten(1, 2).shape, vec![2, 12, 5]);
        assert_eq!(t.flatten(2, 3).shape, vec![2, 3, 20]);
        assert_eq!(t.flatten(0, 3).shape, vec![120]);
        assert_eq!(t.flatten(1, 1).shape, vec![2, 3, 4, 5]);
    }

    #[test]
    #[should_panic(expected = "flatten dims out of bounds")]
    fn flatten_rejects_invalid_dims() {
        Tensor::zero(vec![2, 3, 4]).flatten(1, 3);
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::new((1..=12).map(|x| x as f32).collect(), vec![3, 4]);
        let r1 = t.reshape(vec![2, 2, 3]);
        assert_eq!(r1.shape, vec![2, 2, 3]);
        assert_eq!(r1.data, t.data);

        let r2 = r1.into_reshape(vec![3, 4]);
        assert_eq!(r2, t);
    }

    #[test]
    fn test_transpose_axes_2d_and_square() {
        // Rectangular 2x3: must match 2D transpose()
        let rect = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
        assert_eq!(rect.transpose_axes(0, 1), rect.transpose());

        // Square 2x2: shape[0] == shape[1], elements must still be transposed
        let sq = Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]);
        let sq_expected = Tensor::new(vec![1., 3., 2., 4.], vec![2, 2]);
        assert_eq!(sq.transpose_axes(0, 1), sq_expected);

        // Same axis swap is a no-op
        assert_eq!(sq.transpose_axes(1, 1), sq);
    }

    #[test]
    fn test_transpose_axes_4d_attention() {
        // Simulate [B=1, T=3, H=2, D=2]
        let x = Tensor::new((1..=12).map(|v| v as f32).collect(), vec![1, 3, 2, 2]);

        // Swap (1, 2): [B, T, H, D] -> [B, H, T, D] ([1, 2, 3, 2])
        let bhtd = x.transpose_axes(1, 2);
        let expected_bhtd = Tensor::new(
            vec![
                1., 2., 5., 6., 9., 10., // head 0: tokens 0, 1, 2
                3., 4., 7., 8., 11., 12., // head 1: tokens 0, 1, 2
            ],
            vec![1, 2, 3, 2],
        );
        assert_eq!(bhtd, expected_bhtd);

        // Swap (2, 3): [B, H, T, D] -> [B, H, D, T] ([1, 2, 2, 3], like K^T)
        let bhdt = bhtd.transpose_axes(2, 3);
        let expected_bhdt = Tensor::new(
            vec![
                1., 5., 9., 2., 6., 10., // head 0 transposed
                3., 7., 11., 4., 8., 12., // head 1 transposed
            ],
            vec![1, 2, 2, 3],
        );
        assert_eq!(bhdt, expected_bhdt);

        // Non-adjacent axes swap (0, 3) twice returns original tensor
        assert_eq!(x.transpose_axes(0, 3).transpose_axes(0, 3), x);
    }

    #[test]
    #[should_panic(expected = "transpose axes out of bounds")]
    fn transpose_axes_rejects_invalid_dims() {
        Tensor::zero(vec![2, 3, 4]).transpose_axes(0, 3);
    }
}
