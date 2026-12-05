pub struct Vector {
    data: Vec<f32>,
}

impl std::fmt::Display for Vector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.data)
    }
}

impl std::ops::Add for Vector {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        assert_eq!(self.size(), rhs.size());
        let data = self
            .data
            .iter()
            .zip(&rhs.data)
            .map(|(a, b)| a + b)
            .collect();
        Self { data }
    }
}

impl From<Vec<f32>> for Vector {
    fn from(data: Vec<f32>) -> Self {
        Self { data }
    }
}

impl Vector {
    pub fn new(x: f32, n: usize) -> Self {
        Self { data: vec![x; n] }
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }
}

#[cfg(test)]
mod tests {
    use super::Vector;

    #[test]
    fn test_add() {
        let a = Vector::new(1.1, 3);
        let b = Vector::new(2.1, 3);
        assert_eq!((a + b).data, [1.1 + 2.1; 3]);
    }
}
