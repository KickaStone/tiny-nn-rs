#[derive(Clone, Copy)]
pub struct Mat3x3I32 {
    pub data: [i32; 9],
}

impl std::fmt::Display for Mat3x3I32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{:?},\n{:?},\n{:?}]\n",
            &self.data[0..3],
            &self.data[3..6],
            &self.data[6..9]
        )
    }
}

impl std::ops::Add for Mat3x3I32 {
    type Output = Mat3x3I32;

    fn add(self, rhs: Self) -> Self::Output {
        let mut data = [0; 9];
        for i in 0..9 {
            data[i] = rhs.data[i] + self.data[i];
        }
        Mat3x3I32::new(data)
    }
}

impl Mat3x3I32 {
    pub fn new(v: [i32; 9]) -> Self {
        Self { data: v }
    }
}

impl std::ops::Mul<Mat3x3I32> for i32 {
    type Output = Mat3x3I32;

    fn mul(self, rhs: Mat3x3I32) -> Self::Output {
        let mut data = [0; 9];
        for i in 0..9 {
            data[i] = self * rhs.data[i];
        }
        Mat3x3I32::new(data)
    }
}

#[cfg(test)]
mod tests {

    use super::Mat3x3I32 as Mat;

    #[test]
    fn test_value() {
        let mat = Mat { data: [0; 9] };
        println!("{}", mat);
        assert_eq!(mat.data, [0; 9]);
    }

    #[test]
    fn test_add() {
        let mat1 = Mat { data: [1; 9] };
        let mat2 = Mat { data: [2; 9] };

        let mat3 = mat1 + mat2;
        assert_eq!(mat3.data, [3; 9]);
    }

    #[test]
    fn addition_matches_entries_by_position() {
        let a = Mat::new([0, 2, -3, 5, -1, 8, 4, -6, 9]);
        let b = Mat::new([4, -3, 3, 1, 0, -5, 6, 2, -1]);
        assert_eq!((a + b).data, [4, -1, 0, 6, -1, 3, 10, -4, 8]);
    }

    #[test]
    fn negative_scalar_multiplies_each_entry() {
        let mat = Mat::new([-4, -3, -2, -1, 0, 1, 2, 3, 4]);
        assert_eq!((-2 * mat).data, [8, 6, 4, 2, 0, -2, -4, -6, -8]);
    }

    #[test]
    fn display_groups_entries_into_rows() {
        let mat = Mat::new([1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(mat.to_string(), "[[1, 2, 3],\n[4, 5, 6],\n[7, 8, 9]]\n");
    }
}
